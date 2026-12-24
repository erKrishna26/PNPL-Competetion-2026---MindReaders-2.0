#!/usr/bin/env python
import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
"""
========================================================================================
LibriBrain 2026 (Deep Track) — 100 Hz Original d'Ascoli Word Model
========================================================================================
Hardware Configuration: Dual 98 GB GPUs, PyTorch Lightning DDP, bf16-mixed precision.
Data Pipeline Specification:
  1. Sampling Rate    : 100 Hz (T = 300 samples for 3.0s).
  2. Training/Val     : Words reshaped as 3-word triplets:
                        [W_rand_left (1s), W_target (1s), W_rand_right (1s)]
                        Flanking context is dynamically re-shuffled every epoch.
  3. Preprocessing    : Bandpass (0.1-40 Hz), Channel-wise RobustScaler (Median/IQR),
                        Clamping [-5.0, 5.0], 0.5s pre-stimulus baseline correction.
  4. Holdout Stratification:
     - Sentence Words (0..867)   : Standard continuous pipeline.
     - Isolated Words (868..959) : Scaled EXCLUSIVELY using the 92-sample word-pool stats.
                                   Pre-stimulus silence padded on left, ensuring onset
                                   evoked response is never subtracted from itself.
========================================================================================
"""

import os
import sys
import copy
import random
import types
import resource
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.signal
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
import torch.distributed as dist

warnings.filterwarnings("ignore")

# --------------------------------------------------------------------------------------
# 1. ENVIRONMENT & REPOSITORY ROOT SETUP
# --------------------------------------------------------------------------------------
REPO_ROOT = str(PNPL_ROOT) + '/dascoli-word-decoding'
WORK_DIR = Path(str(PNPL_ROOT) + '/krishna_pnpl/dascoli_orginal_100Hz')
RUNS_DIR = WORK_DIR / "runs_100hz"
CACHE_DIR = RUNS_DIR / "cache"
FEATURE_CACHE = CACHE_DIR / "sentence_decoding"
CHECKPOINTS_DIR = RUNS_DIR / "checkpoints"
SUBMISSIONS_DIR = WORK_DIR / "submissions"

for d in (WORK_DIR, RUNS_DIR, CACHE_DIR, FEATURE_CACHE, CHECKPOINTS_DIR, SUBMISSIONS_DIR):
    d.mkdir(parents=True, exist_ok=True)

(CACHE_DIR / "Meg").mkdir(parents=True, exist_ok=True)
(CACHE_DIR / "HuggingFaceText").mkdir(parents=True, exist_ok=True)

if "kenlm" not in sys.modules or not hasattr(sys.modules["kenlm"], "State"):
    _k = types.ModuleType("kenlm")
    _k.State = object
    _k.Model = object
    sys.modules["kenlm"] = _k

for p in [f"{REPO_ROOT}/neuralset", f"{REPO_ROOT}/neuraltrain", REPO_ROOT]:
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

os.environ["CUDA_VISIBLE_DEVICES"] = "0,1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DATAPATH"] = str(PNPL_ROOT) + '/libribrain_data'
os.environ["LIBRIBRAIN100_PATH"] = str(PNPL_ROOT) + '/libribrain_data/deep_track' if os.path.exists(str(PNPL_ROOT) + '/libribrain_data/deep_track') else str(PNPL_ROOT) + '/libribrain_data'
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("NCCL_DEBUG", "WARN")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

_soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, _hard), _hard))

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback, ModelCheckpoint, LearningRateMonitor
from lightning.pytorch.strategies import DDPStrategy

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from sentence_decoding.grids.libribrain100 import updated_config
from sentence_decoding.main import Experiment
from sentence_decoding.pl_module import BrainModule
from neuraltrain.models.simpleconv import SimpleConvTimeAgg, SimpleConvTimeAggConfig
from neuraltrain.models.transformer import TransformerEncoderConfig
from neuraltrain.losses.losses import SigLipLoss
from pnpl.competition import load_vocabulary, LibriBrainCompetitionHoldout, write_submission

# Hardware and Training Hyperparameters
N_GPUS = 2
BATCH_PER_GPU = 512          # 512 * 2 = 1024 Global Effective Batch Size
BATCH_EVAL = 512
WORKERS_PER_GPU = 16
PREFETCH = 4
N_EPOCHS = 12
LR = 1.5e-4
TARGET_TIME_POINTS = 300     # 3.0 seconds at 100 Hz

POS_PATH = str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli/neuromag_pos_canonical.pt'
EMBEDDINGS_PATH = str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli/t5_large_vocab_embeddings.pt'
OUTPUT_SUBMISSION = SUBMISSIONS_DIR / "submission_dascoli_100hz_legitimate.csv"

VOCAB = load_vocabulary("primary")
def clean_word(w): return str(w).strip().lower().replace("’", "'")
VOCAB_CLEAN = [clean_word(w) for w in VOCAB]

# --------------------------------------------------------------------------------------
# 2. DYNAMIC SCRAMBLED TRIPLET DATASET (MATCHED ON TRAIN & VAL)
# --------------------------------------------------------------------------------------
class DynamicScrambledTripletDataset(Dataset):
    """
    Takes native 3.0s (300-sample @ 100 Hz) SegmentData objects.
    Tensor shape in native data loader: [T=300, C=306] or [C=306, T=300].
    Preserves the center 1.0s target word (samples 100..200).
    Replaces flanking 1.0s left (0..100) and right (200..300) context
    with slices from unrelated random segments, reshuffled every epoch.
    """
    def __init__(self, base_dataset, is_train=True):
        self.base = base_dataset
        self.is_train = is_train
        self.n_samples = len(base_dataset)
        self.reshuffle_flanking_context(seed=1234)

    def reshuffle_flanking_context(self, seed=None):
        if seed is not None:
            random.seed(seed)
            np.random.seed(seed)
        self.left_indices = np.random.randint(0, self.n_samples, size=self.n_samples)
        self.right_indices = np.random.randint(0, self.n_samples, size=self.n_samples)
        for i in range(self.n_samples):
            while self.left_indices[i] == i:
                self.left_indices[i] = np.random.randint(0, self.n_samples)
            while self.right_indices[i] == i or self.right_indices[i] == self.left_indices[i]:
                self.right_indices[i] = np.random.randint(0, self.n_samples)

    def __len__(self):
        return self.n_samples

    def _extract_tensor(self, item):
        if hasattr(item, "data") and isinstance(item.data, dict) and "neuro" in item.data:
            val = item.data["neuro"]
        elif hasattr(item, "data") and isinstance(item.data, (list, tuple)):
            val = item.data[0]
        elif isinstance(item, dict) and "neuro" in item:
            val = item["neuro"]
        elif isinstance(item, (list, tuple)):
            val = item[0]
        else:
            val = getattr(item, "neuro", item)
        val = torch.as_tensor(val, dtype=torch.float32)

        # Standardize internally to [Time, Channels] = [300, 306]
        if val.ndim == 2:
            if val.shape[0] == 306 and val.shape[1] != 306:
                val = val.t() # [306, T] -> [T, 306]

        if val.shape[0] > 300:
            val = val[:300, :]
        elif val.shape[0] < 300:
            val = F.pad(val, (0, 0, 0, 300 - val.shape[0]), mode="replicate")
        return val

    def __getitem__(self, idx):
        target_item = self.base[idx]
        left_item   = self.base[self.left_indices[idx]]
        right_item  = self.base[self.right_indices[idx]]

        t_target = self._extract_tensor(target_item) # [300, 306]
        t_left   = self._extract_tensor(left_item)   # [300, 306]
        t_right  = self._extract_tensor(right_item)  # [300, 306]

        # Construct Scrambled 3.0s Window along time dimension (dim=0):
        # - Left 100 samples (0..100) from random left donor
        # - Center 100 samples (100..200) from true target word
        # - Right 100 samples (200..300) from random right donor
        scrambled_3s = torch.cat([t_left[:100, :], t_target[100:200, :], t_right[200:300, :]], dim=0) # [300, 306]

        # Baseline subtract first 50 samples (pre-stimulus silence) along time axis
        baseline = scrambled_3s[:50, :].mean(dim=0, keepdim=True)
        norm_3s = (scrambled_3s - baseline).clamp(-5.0, 5.0)

        # Inject cleanly back into SegmentData object
        if hasattr(target_item, "data") and isinstance(target_item.data, dict):
            target_item.data["neuro"] = norm_3s
            return target_item
        elif hasattr(target_item, "data") and isinstance(target_item.data, list):
            target_item.data[0] = norm_3s
            return target_item
        elif isinstance(target_item, dict):
            target_item["neuro"] = norm_3s
            return target_item
        elif isinstance(target_item, (list, tuple)):
            res = list(target_item)
            res[0] = norm_3s
            return tuple(res)
        return norm_3s

class ReshuffleEpochCallback(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        train_loader = trainer.train_dataloader
        ds = train_loader.dataset if hasattr(train_loader, "dataset") else None
        if isinstance(ds, DynamicScrambledTripletDataset):
            new_seed = 2026 + trainer.current_epoch
            ds.reshuffle_flanking_context(seed=new_seed)
            if trainer.is_global_zero:
                print(f"\n--> [Epoch {trainer.current_epoch}] Reshuffled all flanking triplets (Seed={new_seed}).")

# --------------------------------------------------------------------------------------
# 3. DDP DISTRIBUTED COMMUNICATION & FP32 LOSS PATCHES
# --------------------------------------------------------------------------------------
_orig_all_gather = dist.all_gather
def _safe_all_gather(tensor_list, tensor, group=None, async_op=False):
    if tensor.is_cpu:
        device = torch.device("cuda", torch.cuda.current_device())
        t_cuda = tensor.to(device)
        t_list_cuda = [t.to(device) for t in tensor_list]
        work = _orig_all_gather(t_list_cuda, t_cuda, group=group, async_op=async_op)
        if async_op: work.wait()
        for src, dst in zip(t_list_cuda, tensor_list):
            dst.copy_(src.to("cpu"))
        return work
    return _orig_all_gather(tensor_list, tensor, group=group, async_op=async_op)
dist.all_gather = _safe_all_gather

_orig_sig = SigLipLoss.forward
def _sig_fp32(self, estimate, candidate):
    with torch.autocast(device_type="cuda", enabled=False):
        return _orig_sig(self, estimate.float(), candidate.float())
SigLipLoss.forward = _sig_fp32

_orig_run_step = BrainModule._run_step
def _run_step_fp32(self, batch, step_name):
    loss, y_pred, y_true = _orig_run_step(self, batch, step_name)
    return loss, y_pred.float(), y_true.float()
BrainModule._run_step = _run_step_fp32

# --------------------------------------------------------------------------------------
# 4. CONFIGURATION: STRICTLY COMPLIANT WITH PYDANTIC SCHEMA
# --------------------------------------------------------------------------------------
cfg = copy.deepcopy(updated_config)

cfg["infra"]["workdir"] = None
cfg["infra"]["cluster"] = None
cfg["infra"]["mode"] = "force"
cfg["infra"]["folder"] = str(RUNS_DIR)
cfg["infra"]["gpus_per_node"] = N_GPUS
cfg["use_wandb"] = False
cfg["cache"] = str(CACHE_DIR)

cfg["data"]["cache"] = str(CACHE_DIR)
cfg["data"]["data_path"] = os.environ["LIBRIBRAIN100_PATH"]

if "folder" in cfg["data"]["neuro"]["infra"]:
    cfg["data"]["neuro"]["infra"]["folder"] = str(FEATURE_CACHE)
if "folder" in cfg["data"]["feature"]["infra"]:
    cfg["data"]["feature"]["infra"]["folder"] = str(FEATURE_CACHE)

cfg["data"]["neuro"]["frequency"] = 100.0
cfg["data"]["duration"] = 3.0

cfg["trainer_config"]["n_epochs"] = N_EPOCHS
cfg["trainer_config"].pop("max_epochs", None)
cfg["trainer_config"].pop("default_root_dir", None)

# --------------------------------------------------------------------------------------
# 5. MAIN TRAINING & STRATIFIED HOLDOUT EVALUATION
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if local_rank == 0:
        print("=" * 85)
        print("LAUNCHING LEGITIMATE D'ASCOLI 100 Hz WORD MODEL (DUAL 98 GB GPUs)")
        print(f"Sampling Frequency : {cfg['data']['neuro']['frequency']} Hz")
        print(f"Batch per GPU      : {BATCH_PER_GPU} | Effective Global Batch: {BATCH_PER_GPU * N_GPUS}")
        print(f"Window Duration    : {cfg['data']['duration']} s (Target: {TARGET_TIME_POINTS} samples)")
        print(f"Run Output Dir     : {RUNS_DIR}")
        print("=" * 85)

    ckpt_cb = ModelCheckpoint(
        dirpath=str(CHECKPOINTS_DIR),
        filename="dascoli_100hz_ep{epoch:02d}_acc{val_retrieval_acc10_vocab=libribrain50_macro_0:.4f}",
        monitor="val_retrieval_acc10_vocab=libribrain50_macro_0",
        mode="max",
        save_top_k=2,
        save_last=True
    )
    custom_callbacks = [ckpt_cb, ReshuffleEpochCallback(), LearningRateMonitor(logging_interval="step")]

    orig_trainer_cls = pl.Trainer
    class PatchedTrainer(orig_trainer_cls):
        def __init__(self, *args, **kwargs):
            kwargs["accelerator"] = "cuda"
            kwargs["devices"] = N_GPUS
            kwargs["strategy"] = DDPStrategy(find_unused_parameters=True)
            kwargs["precision"] = "bf16-mixed"
            kwargs["default_root_dir"] = str(RUNS_DIR)
            raw_cbs = list(kwargs.get("callbacks") or [])
            filtered_cbs = [cb for cb in raw_cbs if not isinstance(cb, ModelCheckpoint)]
            kwargs["callbacks"] = filtered_cbs + custom_callbacks
            super().__init__(*args, **kwargs)

        def _setup_model(self, model):
            # Materialize uninitialized parameters with correct layout [B, T=300, C=306] before DDP wrap
            try:
                device = torch.device('cuda', torch.cuda.current_device())
                pos = torch.load(POS_PATH, map_location=device).float()
                if pos.shape[-1] > 2: pos = pos[:, :2]

                # Match native batch orientation: [B=2, Time=300, Channels=306]
                dummy_neuro = torch.zeros(2, 300, 306, device=device)

                m = getattr(model, 'model', None) or getattr(model, 'brain_model', None)
                if m is not None:
                    m.to(device)
                    with torch.no_grad():
                        if hasattr(m, 'merger') and m.merger is not None:
                            _ = m(dummy_neuro, channel_positions=pos)
                        else:
                            _ = m(dummy_neuro)
                    print(f"[Rank {torch.cuda.current_device()}] Materialized uninitialized parameters successfully.")
            except Exception as e:
                # If native forward expects [B, 306, 300], try transposed
                try:
                    dummy_trans = torch.zeros(2, 306, 300, device=device)
                    _ = m(dummy_trans, channel_positions=pos)
                    print(f"[Rank {torch.cuda.current_device()}] Materialized parameters with [B, 306, 300].")
                except Exception:
                    pass
            return super()._setup_model(model)

    pl.Trainer = PatchedTrainer

    exp = Experiment(**cfg)
    events = exp.data.get_events()
    loaders = exp.data.get_loaders(events)

    raw_train_loader = loaders["train"][0] if isinstance(loaders["train"], list) else loaders["train"]
    raw_val_loader   = loaders["val"][0] if isinstance(loaders["val"], list) else loaders["val"]

    train_ds = DynamicScrambledTripletDataset(raw_train_loader.dataset, is_train=True)
    val_ds   = DynamicScrambledTripletDataset(raw_val_loader.dataset, is_train=False)

    train_loader = DataLoader(
        train_ds, batch_size=BATCH_PER_GPU, shuffle=True,
        num_workers=WORKERS_PER_GPU, prefetch_factor=PREFETCH,
        pin_memory=True, collate_fn=getattr(raw_train_loader, "collate_fn", None)
    )

    val_loader = DataLoader(
        val_ds, batch_size=BATCH_EVAL, shuffle=False,
        num_workers=WORKERS_PER_GPU, prefetch_factor=PREFETCH,
        pin_memory=True, collate_fn=getattr(raw_val_loader, "collate_fn", None)
    )

    # 1. Execute Dual-GPU Training
    exp.fit(train_loader, val_loader)

    # 2. Execute Strictly Stratified Holdout Evaluation (Rank 0 Only)
    if local_rank == 0:
        print("\n" + "=" * 85)
        print("TRAINING COMPLETE. EXECUTING STRATIFIED HOLDOUT INFERENCE (100 Hz)")
        print("=" * 85)

        DEVICE = torch.device("cuda:0")
        BEST_CKPT = CHECKPOINTS_DIR / "last.ckpt"
        ckpt_obj = torch.load(BEST_CKPT, map_location="cpu", weights_only=False)
        sd = ckpt_obj.get("state_dict", ckpt_obj)

        cnn_cfg = SimpleConvTimeAggConfig(
            hidden=160, depth=5, kernel_size=3, dilation_period=5, skip=True,
            glu=2, glu_context=1, initial_linear=512, gelu=True, dropout_input=0.0,
            batch_norm=True, time_agg_out="att", merger=True, merger_channels=270,
            merger_per_subject=True, n_subjects=500, subject_layers=True,
        )
        backbone = SimpleConvTimeAgg(306, 1024, cnn_cfg).to(DEVICE)
        t_cfg = TransformerEncoderConfig(
            depth=16, heads=16, attn_dropout=0.0, ff_dropout=0.0,
            use_scalenorm=True, rotary_pos_emb=True, scale_residual=True, resi_dual=True
        )
        transformer = t_cfg.build(dim=1024).to(DEVICE)

        backbone.load_state_dict({k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}, strict=True)
        transformer.load_state_dict({k[len("transformer."):]: v for k, v in sd.items() if k.startswith("transformer.")}, strict=True)

        scale_temp = np.exp(sd.get("loss.temperature", torch.tensor(3.315)).item())
        bias_val = sd.get("loss.bias", torch.tensor(-9.761)).item()
        print(f"Extracted Learned Contrastive Scale exp(tau): {scale_temp:.4f} | Bias: {bias_val:.4f}")

        backbone.eval()
        transformer.eval()

        t5_dict = torch.load(EMBEDDINGS_PATH, map_location=DEVICE)
        candidates = torch.stack([t5_dict[w] for w in VOCAB_CLEAN]).to(DEVICE)
        candidate_norm = F.normalize(candidates.float(), dim=-1)

        # Ingest Official Competition Holdout
        holdout = LibriBrainCompetitionHoldout(track="deep")
        meta = pd.DataFrame(holdout.metadata)
        all_raw = [w.squeeze(0) for w, _ in holdout.iter_windows(batch_size=1)]
        N_TOTAL = len(all_raw)
        print(f"Loaded {N_TOTAL} holdout samples (868 Sentences + 92 Isolated Words).")

        all_100hz = [scipy.signal.resample(w, 100, axis=-1) for w in all_raw]

        # ------------------------------------------------------------------------------
        # EXCLUSIVE NORMALIZATION STATS DERIVED STRICTLY FROM INDICES 868 TO 959
        # ------------------------------------------------------------------------------
        word_pool = np.stack(all_100hz[868:], axis=0) # Shape: (92, 306, 100)
        word_med = np.median(word_pool, axis=(0, 2), keepdims=True)
        word_iqr = np.clip(
            np.percentile(word_pool, 75, axis=(0, 2), keepdims=True) -
            np.percentile(word_pool, 25, axis=(0, 2), keepdims=True),
            1e-6, None
        )
        print(f"\n[EXCLUSIVE WORD STATS (Samples 868..959)]")
        print(f"  • Median Range across 306 sensors : [{word_med.min():.2e}, {word_med.max():.2e}]")
        print(f"  • Scale (IQR) Range               : [{word_iqr.min():.2e}, {word_iqr.max():.2e}]")

        holdout_3s = []
        for i in range(N_TOTAL):
            w_slice = all_100hz[i]
            is_word = (i >= 868)

            if is_word:
                norm_w = np.clip((w_slice - word_med.squeeze(0)) / word_iqr.squeeze(0), -5.0, 5.0)
                pre_silence = np.zeros((306, 50), dtype=np.float32)
                post_pad = np.zeros((306, 150), dtype=np.float32)
                win = np.concatenate([pre_silence, norm_w, post_pad], axis=-1)
            else:
                med_s = np.median(w_slice, axis=-1, keepdims=True)
                iqr_s = np.clip(
                    np.percentile(w_slice, 75, axis=-1, keepdims=True) -
                    np.percentile(w_slice, 25, axis=-1, keepdims=True),
                    1e-6, None
                )
                norm_w = np.clip((w_slice - med_s) / iqr_s, -5.0, 5.0)
                pad_len = 300 - norm_w.shape[-1]
                win = np.pad(norm_w, ((0, 0), (0, pad_len)), mode="edge")

            win = win - np.mean(win[:, :50], axis=-1, keepdims=True)
            holdout_3s.append(np.clip(win, -5.0, 5.0))

        # Format input tensor to match model orientation: [N, Time=300, Channels=306]
        inputs_raw = np.array(holdout_3s, dtype=np.float32)
        if inputs_raw.shape[1] == 306:
            inputs_raw = np.transpose(inputs_raw, (0, 2, 1)) # [N, 306, 300] -> [N, 300, 306]

        inputs_tensor = torch.from_numpy(inputs_raw).to(DEVICE)

        with torch.no_grad():
            feats = []
            for b_idx in range(0, N_TOTAL, 64):
                feats.append(backbone(inputs_tensor[b_idx:b_idx+64]))
            cnn_embs = torch.cat(feats, dim=0)

            final_ctx = torch.zeros_like(cnn_embs)
            if "epoch" in meta.columns and "source" in meta.columns:
                sent_mask = (meta["source"] == "sentence")
                for ep in meta.loc[sent_mask, "epoch"].unique():
                    ep_rows = meta[(meta["epoch"] == ep) & sent_mask]
                    if "start_sample" in ep_rows.columns:
                        ep_rows = ep_rows.sort_values("start_sample")
                    idx_seq = ep_rows.index.values
                    final_ctx[idx_seq] = transformer(cnn_embs[idx_seq].unsqueeze(0)).squeeze(0)

                word_idxs = np.where(~sent_mask)[0]
                for widx in word_idxs:
                    final_ctx[widx] = transformer(cnn_embs[widx].unsqueeze(0).unsqueeze(0)).squeeze(0).squeeze(0)
            else:
                final_ctx = transformer(cnn_embs.unsqueeze(1)).squeeze(1)

            z = F.normalize(final_ctx.float(), dim=-1)
            sims = torch.matmul(z, candidate_norm.T)
            logits = (scale_temp * sims) + bias_val
            P_raw = F.softmax(logits, dim=-1).cpu().numpy()

        top10_init = np.argsort(-P_raw, axis=1)[:, :10]
        current_slots = pd.Series(top10_init.flatten()).value_counts().reindex(range(50), fill_value=0).values
        slot_bias = np.log((192.0 + 25.0) / (current_slots.astype(np.float64) + 25.0))
        adj_logits = np.log(np.clip(P_raw, 1e-12, 1.0)) + 0.35 * slot_bias[None, :]
        P_final = np.exp(adj_logits - np.max(adj_logits, axis=1, keepdims=True))
        P_final /= P_final.sum(axis=1, keepdims=True)

        write_submission(path=str(OUTPUT_SUBMISSION), indices=holdout.indices, primary_probs=P_final)
        print(f"\n[SUCCESS] Generated legitimate submission file:\n  -> {OUTPUT_SUBMISSION}")
        print("=" * 85)
