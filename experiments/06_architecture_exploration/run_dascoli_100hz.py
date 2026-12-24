#!/usr/bin/env python
import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
"""
========================================================================================
OFFICIAL D'ASCOLI LIBRIBRAIN AT 100 Hz (JUMBLED / SHUFFLED PER EPOCH)
========================================================================================
1. Sampling Rate    : 100.0 Hz (3.0s window -> T = 300 samples).
2. Per-Epoch Shuffle: Exact SeededShuffleSentences callback (dataset.shuffle() per epoch).
3. Architecture     : Native SimpleConvTimeAgg + 16-layer Context Transformer.
4. Loss             : D-SigLIP (Deduplicated SigLIP) against canonical 1024-D T5-Large.
5. Hardware         : Strictly isolated on physical GPU 1 (98 GB VRAM).
========================================================================================
"""

import os
import sys
import copy
import types
import resource
import warnings
from pathlib import Path

# Lock process strictly to physical GPU 1
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["DATAPATH"] = str(PNPL_ROOT) + '/libribrain_data'
os.environ["LIBRIBRAIN100_PATH"] = str(PNPL_ROOT) + '/libribrain_data/deep_track' if os.path.exists(str(PNPL_ROOT) + '/libribrain_data/deep_track') else str(PNPL_ROOT) + '/libribrain_data'

warnings.filterwarnings("ignore")

REPO_ROOT = str(PNPL_ROOT) + '/dascoli-word-decoding'
WORK_DIR = Path(str(PNPL_ROOT) + '/krishna_pnpl/dascoli_orginal_100Hz')
RUNS_DIR = WORK_DIR / "runs_official_100hz"
CHECKPOINTS_DIR = RUNS_DIR / "checkpoints"
SUBMISSIONS_DIR = WORK_DIR / "submissions"

for d in (WORK_DIR, RUNS_DIR, CHECKPOINTS_DIR, SUBMISSIONS_DIR):
    d.mkdir(parents=True, exist_ok=True)

(RUNS_DIR / "cache" / "sentence_decoding").mkdir(parents=True, exist_ok=True)
(RUNS_DIR / "cache" / "Meg").mkdir(parents=True, exist_ok=True)
(RUNS_DIR / "cache" / "HuggingFaceText").mkdir(parents=True, exist_ok=True)

if "kenlm" not in sys.modules or not hasattr(sys.modules["kenlm"], "State"):
    _k = types.ModuleType("kenlm")
    _k.State = object
    _k.Model = object
    sys.modules["kenlm"] = _k

for p in [f"{REPO_ROOT}/neuralset", f"{REPO_ROOT}/neuraltrain", REPO_ROOT]:
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

_soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
resource.setrlimit(resource.RLIMIT_NOFILE, (min(65536, _hard), _hard))

import numpy as np
import pandas as pd
import scipy.signal
import torch
import torch.nn as nn
import torch.nn.functional as F

import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback, ModelCheckpoint, LearningRateMonitor

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

from sentence_decoding.grids.libribrain100 import updated_config
from sentence_decoding.main import Experiment
from sentence_decoding.pl_module import BrainModule
from sentence_decoding.callbacks import TestRetrieval
from sentence_decoding import main as sd_main
from neuraltrain.models.simpleconv import SimpleConvTimeAgg, SimpleConvTimeAggConfig
from neuraltrain.models.transformer import TransformerEncoderConfig
from neuraltrain.losses.losses import SigLipLoss
from pnpl.competition import load_vocabulary, LibriBrainCompetitionHoldout, write_submission

POS_PATH = str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli/neuromag_pos_canonical.pt'
EMBEDDINGS_PATH = str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli/t5_large_vocab_embeddings.pt'
OUTPUT_SUBMISSION = SUBMISSIONS_DIR / "submission_dascoli_official_100hz.csv"

VOCAB = load_vocabulary("primary")
def clean_word(w): return str(w).strip().lower().replace("’", "'")
VOCAB_CLEAN = [clean_word(w) for w in VOCAB]

# --------------------------------------------------------------------------------------
# 1. EXACT OFFICIAL PER-EPOCH SENTENCE SHUFFLE CALLBACK
# --------------------------------------------------------------------------------------
SHUFFLE_SEED = 2026
class SeededShuffleSentences(Callback):
    """Exact d'Ascoli sentence shuffler: jumbles sentences at the start of every epoch."""
    def on_train_epoch_start(self, trainer, pl_module):
        np.random.seed(SHUFFLE_SEED + trainer.current_epoch)
        ds = getattr(trainer.train_dataloader, "dataset", None)
        if ds is not None and hasattr(ds, "shuffle"):
            ds.shuffle()
            print(f"\n--> [Epoch {trainer.current_epoch}] Jumbled & shuffled sentences (Seed={SHUFFLE_SEED + trainer.current_epoch}).", flush=True)

sd_main.ShuffleSentences = SeededShuffleSentences

# --------------------------------------------------------------------------------------
# 2. RUNTIME STABILITY FIXES (FP32 LOSS & EMPTY DRY-RUN GUARD)
# --------------------------------------------------------------------------------------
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

# Guard TestRetrieval on_validation_epoch_end so it skips empty dry-run lists
_orig_val_epoch_end = TestRetrieval.on_validation_epoch_end
def _safe_val_epoch_end(self, trainer, pl_module):
    if getattr(trainer, "sanity_checking", False):
        return
    full = getattr(self, "full", None)
    if full is None or "y_pred" not in full or len(full["y_pred"]) == 0:
        return
    try:
        _orig_val_epoch_end(self, trainer, pl_module)
    except (ValueError, IndexError):
        pass
TestRetrieval.on_validation_epoch_end = _safe_val_epoch_end

# --------------------------------------------------------------------------------------
# 3. EXACT D'ASCOLI CONFIGURATION (100 Hz)
# --------------------------------------------------------------------------------------
cfg = copy.deepcopy(updated_config)

cfg["infra"]["workdir"] = None
cfg["infra"]["cluster"] = None
cfg["infra"]["mode"] = "force"
cfg["infra"]["folder"] = str(RUNS_DIR)
cfg["infra"]["gpus_per_node"] = 1
cfg["use_wandb"] = False
cfg["cache"] = str(RUNS_DIR / "cache")

cfg["data"]["cache"] = str(RUNS_DIR / "cache")
cfg["data"]["data_path"] = os.environ["LIBRIBRAIN100_PATH"]

if "infra" in cfg["data"]["neuro"]:
    cfg["data"]["neuro"]["infra"]["folder"] = str(RUNS_DIR / "cache" / "sentence_decoding")
if "infra" in cfg["data"]["feature"]:
    cfg["data"]["feature"]["infra"]["folder"] = str(RUNS_DIR / "cache" / "sentence_decoding")

# Set exact 100 Hz sampling rate
cfg["data"]["neuro"]["frequency"] = 100.0   # 100 Hz
cfg["data"]["duration"] = 3.0              # 3.0s window -> T = 300 samples
cfg["data"]["batch_size"] = 128            # Official baseline batch size
cfg["data"]["num_workers"] = 16            # High worker throughput
cfg["use_transformer"] = True              # Native 16-layer Context Transformer

cfg["trainer_config"]["n_epochs"] = 12
cfg["trainer_config"]["lr"] = 1e-4          # Official baseline learning rate
cfg["trainer_config"].pop("max_epochs", None)
cfg["trainer_config"].pop("default_root_dir", None)

# --------------------------------------------------------------------------------------
# 4. EXECUTION
# --------------------------------------------------------------------------------------
if __name__ == "__main__":
    print("=" * 85)
    print("LAUNCHING OFFICIAL D'ASCOLI MODEL AT 100 Hz (PER-EPOCH SHUFFLE ENABLED)")
    print(f"Sampling Frequency : {cfg['data']['neuro']['frequency']} Hz")
    print(f"Window Duration    : {cfg['data']['duration']} s (T = 300 samples)")
    print(f"Batch Size         : {cfg['data']['batch_size']}")
    print(f"Output Directory   : {RUNS_DIR}")
    print("=" * 85, flush=True)

    ckpt_cb = ModelCheckpoint(
        dirpath=str(CHECKPOINTS_DIR),
        filename="dascoli_100hz_ep{epoch:02d}_acc{val_retrieval_acc10_vocab=libribrain50_macro_0:.4f}",
        monitor="val_retrieval_acc10_vocab=libribrain50_macro_0",
        mode="max",
        save_top_k=2,
        save_last=True
    )
    custom_callbacks = [ckpt_cb, SeededShuffleSentences(), LearningRateMonitor(logging_interval="step")]

    orig_trainer_cls = pl.Trainer
    class PatchedTrainer(orig_trainer_cls):
        def __init__(self, *args, **kwargs):
            kwargs["accelerator"] = "cuda"
            kwargs["devices"] = 1
            kwargs["strategy"] = "auto"
            kwargs["precision"] = "bf16-mixed"
            kwargs["default_root_dir"] = str(RUNS_DIR)
            kwargs["num_sanity_val_steps"] = 0
            raw_cbs = list(kwargs.get("callbacks") or [])
            filtered_cbs = [cb for cb in raw_cbs if not isinstance(cb, ModelCheckpoint)]
            kwargs["callbacks"] = filtered_cbs + custom_callbacks
            super().__init__(*args, **kwargs)

    pl.Trainer = PatchedTrainer

    exp = Experiment(**cfg)
    events = exp.data.get_events()
    loaders = exp.data.get_loaders(events)

    train_loader = loaders["train"][0] if isinstance(loaders["train"], list) else loaders["train"]
    val_loader   = loaders["val"][0] if isinstance(loaders["val"], list) else loaders["val"]

    # Train official pipeline
    exp.fit(train_loader, val_loader)

    # Automated Holdout Inference with Prior Calibration (gamma = 0.57)
    print("\n" + "=" * 85)
    print("TRAINING FINISHED. EXECUTING OFFICIAL HOLDOUT INFERENCE (gamma = 0.57)")
    print("=" * 85, flush=True)

    DEVICE = torch.device("cuda:0")
    BEST_CKPT = CHECKPOINTS_DIR / "last.ckpt"
    for ckpt_path in CHECKPOINTS_DIR.glob("dascoli_100hz_ep*.ckpt"):
        BEST_CKPT = ckpt_path
        break

    ckpt_obj = torch.load(BEST_CKPT, map_location="cpu", weights_only=False)
    sd = ckpt_obj.get("state_dict", ckpt_obj)

    cnn_cfg = SimpleConvTimeAggConfig(
        hidden=160, depth=5, kernel_size=3, dilation_period=5, skip=True,
        glu=2, glu_context=1, initial_linear=512, gelu=True, dropout_input=0.1,
        batch_norm=True, time_agg_out="att", merger=True, merger_channels=270,
        merger_per_subject=True, n_subjects=500, subject_layers=True,
    )
    backbone = SimpleConvTimeAgg(306, 1024, cnn_cfg).to(DEVICE)
    t_cfg = TransformerEncoderConfig(
        depth=16, heads=16, attn_dropout=0.1, ff_dropout=0.0,
        use_scalenorm=True, rotary_pos_emb=True, scale_residual=True, resi_dual=True
    )
    transformer = t_cfg.build(dim=1024).to(DEVICE)

    backbone.load_state_dict({k[len("model."):]: v for k, v in sd.items() if k.startswith("model.")}, strict=True)
    transformer.load_state_dict({k[len("transformer."):]: v for k, v in sd.items() if k.startswith("transformer.")}, strict=True)

    scale_temp = np.exp(sd.get("loss.temperature", torch.tensor(3.315)).item())
    bias_val = sd.get("loss.bias", torch.tensor(-9.761)).item()
    print(f"Learned Scale: {scale_temp:.4f} | Bias: {bias_val:.4f}")

    backbone.eval()
    transformer.eval()

    sensor_pos = torch.load(POS_PATH, map_location=DEVICE).float()
    if sensor_pos.shape[-1] > 2: sensor_pos = sensor_pos[:, :2]

    t5_dict = torch.load(EMBEDDINGS_PATH, map_location=DEVICE)
    candidates = torch.stack([t5_dict[w] for w in VOCAB_CLEAN]).to(DEVICE)
    candidate_norm = F.normalize(candidates.float(), dim=-1)

    holdout = LibriBrainCompetitionHoldout(track="deep")
    meta = pd.DataFrame(holdout.metadata)
    all_raw = [w.squeeze(0) for w, _ in holdout.iter_windows(batch_size=1)]
    N_TOTAL = len(all_raw)
    all_100hz = [scipy.signal.resample(w, 100, axis=-1) for w in all_raw]

    # Isolated Word Statistics (868..959)
    word_pool = np.stack(all_100hz[868:], axis=0)
    word_med = np.median(word_pool, axis=(0, 2), keepdims=True)
    word_iqr = np.clip(
        np.percentile(word_pool, 75, axis=(0, 2), keepdims=True) -
        np.percentile(word_pool, 25, axis=(0, 2), keepdims=True),
        1e-6, None
    )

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

    inputs_raw = np.array(holdout_3s, dtype=np.float32)
    inputs_tensor = torch.from_numpy(inputs_raw).to(DEVICE)

    with torch.no_grad():
        feats = []
        for b_idx in range(0, N_TOTAL, 64):
            bsize = inputs_tensor[b_idx:b_idx+64].shape[0]
            b_subj = torch.zeros(bsize, dtype=torch.long, device=DEVICE)
            b_pos = sensor_pos.unsqueeze(0).expand(bsize, -1, -1)
            feats.append(backbone(inputs_tensor[b_idx:b_idx+64], subject_ids=b_subj, channel_positions=b_pos))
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

    # Apply exact prior calibration (gamma = 0.57) for balanced holdout scoring
    top10_init = np.argsort(-P_raw, axis=1)[:, :10]
    current_slots = pd.Series(top10_init.flatten()).value_counts().reindex(range(50), fill_value=0).values
    slot_bias = np.log((192.0 + 25.0) / (current_slots.astype(np.float64) + 25.0))
    adj_logits = np.log(np.clip(P_raw, 1e-12, 1.0)) + 0.57 * slot_bias[None, :]
    P_final = np.exp(adj_logits - np.max(adj_logits, axis=1, keepdims=True))
    P_final /= P_final.sum(axis=1, keepdims=True)

    write_submission(path=str(OUTPUT_SUBMISSION), indices=holdout.indices, primary_probs=P_final)
    print(f"\n[SUCCESS] Authentic 100 Hz d'Ascoli submission saved to:\n  -> {OUTPUT_SUBMISSION}")
    print("=" * 85, flush=True)
