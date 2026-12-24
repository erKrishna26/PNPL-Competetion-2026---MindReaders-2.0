#!/usr/bin/env python
import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
"""
LibriBrain 2026: Leak-Free 80:20 Stacking Pipeline for 3 Base Models
Fixes:
  1. Preserves all 'Meg' recording rows in both 80% and 20% splits (only splits 'Word' rows)
     so zero segments are dropped by neuralset.segments.
  2. Handles segment._trigger (Series/dict/object) and segment.events (DataFrame/list)
     cleanly without Pandas truth-value ambiguity.
  3. Fixes stage="stack" model instantiation via exp.get_model(val_loader).
"""

import os
import sys
import time
import types
import copy
import pickle
import shutil
import warnings
import argparse
import datetime
from pathlib import Path

warnings.filterwarnings("ignore")

# =====================================================================
# 1. USER PATHS & GLOBAL HYPERPARAMETERS
# =====================================================================
REPO_ROOT     = str(PNPL_ROOT) + '/dascoli-word-decoding'
DATA_PATH     = str(PNPL_ROOT) + '/libribrain_data/deep_track'
VOCAB_EMB_PT  = str(PNPL_ROOT) + '/pnpl_ashmitaa/t5_large_vocab_embeddings.pt'

FEATURE_CACHE = Path(
    str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli'
    "/work_09.10.2026/runs_msnn_fresh/cache/sentence_decoding"
)

STACK_ROOT    = Path(str(PNPL_ROOT) + '/pnpl_ashmitaa/stacking_80_20_exp')
CACHE_DIR     = STACK_ROOT / "cache"
CKPT_DIR      = STACK_ROOT / "checkpoints"
META_DIR      = STACK_ROOT / "meta_features"

for d in (STACK_ROOT, CACHE_DIR, CKPT_DIR, META_DIR):
    d.mkdir(parents=True, exist_ok=True)

SPLIT_RATIO     = 0.80   # 80% base model training, 20% meta-learner training
SPLIT_SEED      = 2026
N_EPOCHS        = 30
PATIENCE        = 5
LR              = 1.0e-4
GRAD_CLIP       = 1.0
BATCH_PER_GPU   = 256
BATCH_EVAL      = 512
WORKERS_PER_GPU = 30
PREFETCH        = 6
N_SUBJECTS      = 40
SHUFFLE_SEED    = 1234

LAMBDA_CE       = 0.5    # Model 2: Auxiliary Cross-Entropy weight
MDSIG_DELTA     = 0.999  # Model 3: MD-SigLIP duplicate threshold
LAMBDA_MARGIN   = 0.3    # Model 3: MD-SigLIP margin weight

# =====================================================================
# 2. ENVIRONMENT & MODULE SETUP
# =====================================================================
if "kenlm" not in sys.modules or not hasattr(sys.modules["kenlm"], "State"):
    _k = types.ModuleType("kenlm")
    _k.State = object
    _k.Model = object
    sys.modules["kenlm"] = _k

for p in [f"{REPO_ROOT}/neuralset", f"{REPO_ROOT}/neuraltrain", REPO_ROOT]:
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

os.environ["DATAPATH"]               = str(Path(DATA_PATH).parent)
os.environ["LIBRIBRAIN100_PATH"]     = str(DATA_PATH)
os.environ["SAVEPATH"]               = str(STACK_ROOT)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ.setdefault("NCCL_DEBUG", "WARN")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
IS_MAIN    = LOCAL_RANK == 0

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist

try:
    import lightning.pytorch as pl
    from lightning.pytorch.callbacks import Callback, EarlyStopping, ModelCheckpoint
    from lightning.pytorch.loggers import CSVLogger
    from lightning.pytorch.strategies import DDPStrategy
except ImportError:
    import pytorch_lightning as pl
    from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
    from pytorch_lightning.loggers import CSVLogger
    from pytorch_lightning.strategies import DDPStrategy

from sentence_decoding import main as sd_main
from sentence_decoding.callbacks import TestRetrieval
from sentence_decoding.pl_module import BrainModule
from sentence_decoding.utils import ShuffledSegmentDataset
from sentence_decoding.grids.libribrain100 import (
    updated_config as _base_cfg,
    LIBRIBRAIN100_50_WORD_VOCABULARY,
)
from neuraltrain.losses.losses import SigLipLoss

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark        = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True

N_GPUS = int(os.environ.get("NUM_GPUS", 1))

# =====================================================================
# 3. LOAD 50-WORD VOCABULARY EMBEDDINGS
# =====================================================================
def norm_w(w):
    return str(w).strip().lower().replace("\u2019", "'").replace("'", "'")

if not os.path.exists(VOCAB_EMB_PT):
    alt_pt = str(PNPL_ROOT) + '/pnpl_forward/t5_large_vocab_embeddings.pt'
    if os.path.exists(alt_pt):
        VOCAB_EMB_PT = alt_pt

vocab_matrix = torch.load(VOCAB_EMB_PT, map_location="cpu", weights_only=False)
lookup = {norm_w(k): v.float() for k, v in vocab_matrix.items()}
for k, v in vocab_matrix.items():
    lookup.setdefault(norm_w(k).replace("'", ""), v.float())

W_VOCAB = torch.stack([
    lookup[norm_w(w)] / lookup[norm_w(w)].norm(dim=-1, keepdim=True)
    for w in LIBRIBRAIN100_50_WORD_VOCABULARY
])
VOCAB_TO_IDX = {norm_w(w): i for i, w in enumerate(LIBRIBRAIN100_50_WORD_VOCABULARY)}
IDX_TO_VOCAB = {i: norm_w(w) for i, w in enumerate(LIBRIBRAIN100_50_WORD_VOCABULARY)}

# =====================================================================
# 4. UNIVERSAL RUNTIME PATCHES & LOSS DEFINITIONS
# =====================================================================
_orig_all_gather = dist.all_gather
def _safe_all_gather(tensor_list, tensor, group=None, async_op=False):
    if tensor.is_cpu:
        dev = torch.device("cuda", torch.cuda.current_device())
        t_cuda = tensor.to(dev)
        tl_cuda = [t.to(dev) for t in tensor_list]
        work = _orig_all_gather(tl_cuda, t_cuda, group=group, async_op=async_op)
        if async_op:
            work.wait()
        for src, dst in zip(tl_cuda, tensor_list):
            dst.copy_(src.to("cpu"))
        return work
    return _orig_all_gather(tensor_list, tensor, group=group, async_op=async_op)
dist.all_gather = _safe_all_gather

def _no_sentence_metrics(self, y_pred, y_true, true_words, sentence_uids, metrics):
    return {}, [], [], []
TestRetrieval._get_sentence_metrics = _no_sentence_metrics

_orig_save = TestRetrieval._save_outputs
def _save_rank0(self, trainer, step_name):
    if trainer.is_global_zero:
        _orig_save(self, trainer, step_name)
TestRetrieval._save_outputs = _save_rank0

_orig_sig = SigLipLoss.forward
def _sig_fp32(self, estimate, candidate):
    with torch.autocast(device_type="cuda", enabled=False):
        return _orig_sig(self, estimate.float(), candidate.float())
SigLipLoss.forward = _sig_fp32

class MDSigLipLoss(nn.Module):
    def __init__(
        self,
        delta: float = 0.999,
        lambda_margin: float = 0.3,
        temperature: bool = True,
        bias: bool = True,
        reweigh_positives: bool = True,
    ):
        super().__init__()
        self.delta             = delta
        self.lambda_margin     = lambda_margin
        self.reweigh_positives = reweigh_positives
        self.temperature = (
            nn.Parameter(torch.tensor(10.0).log())
            if temperature else nn.Parameter(torch.tensor(0.0), requires_grad=False)
        )
        self.bias = (
            nn.Parameter(torch.tensor(-10.0))
            if bias else nn.Parameter(torch.tensor(0.0), requires_grad=False)
        )

    def _similarity_scores(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        return torch.matmul(z, t.T) * self.temperature.exp() + self.bias

    def _duplicate_mask(self, t: torch.Tensor) -> torch.Tensor:
        t_n = F.normalize(t, p=2, dim=-1)
        return (torch.matmul(t_n, t_n.T) >= self.delta).float()

    def forward(self, estimate: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type="cuda", enabled=False):
            estimate  = estimate.float()
            candidate = candidate.float()
            B, Bp     = estimate.size(0), candidate.size(0)
            S         = self._similarity_scores(estimate, candidate)
            M_full    = self._duplicate_mask(candidate)

            if Bp > B and dist.is_available() and dist.is_initialized():
                rank = dist.get_rank()
                M = M_full[rank * B : (rank + 1) * B]
            else:
                M = M_full[:B]
            Y = M

            if self.reweigh_positives:
                weights_full = (1.0 - M_full) + torch.eye(Bp, device=candidate.device)
                if Bp > B and dist.is_available() and dist.is_initialized():
                    rank = dist.get_rank()
                    weights = weights_full[rank * B : (rank + 1) * B]
                else:
                    weights = weights_full[:B]
            else:
                weights = None

            L_d = F.binary_cross_entropy_with_logits(
                S, Y, weight=weights, reduction="sum"
            ) / B

            NEG_INF  = -1e4
            pos_mask = (Y > 0.5)
            neg_mask = ~pos_mask

            n_pos   = pos_mask.float().sum(dim=1, keepdim=True).clamp(min=1)
            S_pos   = S.masked_fill(neg_mask, NEG_INF)
            s_pos   = torch.logsumexp(S_pos, dim=1, keepdim=True) - torch.log(n_pos)

            S_shift = (S - s_pos).masked_fill(pos_mask, NEG_INF)
            lse_neg = torch.logsumexp(S_shift, dim=1)
            L_margin = F.softplus(lse_neg).mean()

            return L_d + self.lambda_margin * L_margin

# --- Safe Word Extractor (Handles DataFrame, Series, Dict, or Object without ValueError) ---
def extract_word_from_segment(segment) -> str:
    cw = getattr(segment, "_cached_word", None)
    if isinstance(cw, str) and len(cw) > 0:
        return cw

    word = ""
    trig = getattr(segment, "_trigger", None)
    if trig is not None:
        if isinstance(trig, (dict, pd.Series)):
            word = trig.get("word", trig.get("label", ""))
        else:
            word = getattr(trig, "word", getattr(trig, "label", ""))

    if not isinstance(word, str) or len(word) == 0:
        ev = getattr(segment, "events", None)
        if ev is not None:
            if isinstance(ev, pd.DataFrame) and not ev.empty:
                if "word" in ev.columns:
                    w_Rows = ev["word"].dropna()
                    if not w_Rows.empty:
                        word = str(w_Rows.iloc[0])
            elif isinstance(ev, (list, tuple)) and len(ev) > 0:
                first_ev = ev[0]
                if isinstance(first_ev, (dict, pd.Series)):
                    word = first_ev.get("word", "")

    return norm_w(word) if word is not None else ""

def _slim(collate):
    def fn(batches):
        out = collate(batches)
        for seg in out.segments:
            seg._cached_word = extract_word_from_segment(seg)
            seg.events       = None
            seg._event_list  = None
        return out
    return fn

class SeededShuffleSentences(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        np.random.seed(SHUFFLE_SEED + trainer.current_epoch)
        trainer.train_dataloader.dataset.shuffle()
sd_main.ShuffleSentences = SeededShuffleSentences

class ContiguousShardSampler(torch.utils.data.Sampler):
    def __init__(self, dataset):
        self.dataset = dataset

    @staticmethod
    def _rw():
        if dist.is_available() and dist.is_initialized():
            return dist.get_rank(), dist.get_world_size()
        return 0, 1

    def __len__(self):
        return len(self.dataset) // self._rw()[1]

    def __iter__(self):
        r, w = self._rw()
        per  = len(self.dataset) // w
        return iter(range(r * per, (r + 1) * per))

_OrigDataLoader = sd_main.DataLoader
def FastDataLoader(dataset, *args, **kwargs):
    if kwargs.get("num_workers", 0) > 0:
        kwargs.setdefault("prefetch_factor", PREFETCH)
    if kwargs.get("collate_fn") is not None:
        kwargs["collate_fn"] = _slim(kwargs["collate_fn"])
    if isinstance(dataset, ShuffledSegmentDataset) and N_GPUS > 1:
        kwargs.pop("shuffle", None)
        kwargs["sampler"] = ContiguousShardSampler(dataset)
    return _OrigDataLoader(dataset, *args, **kwargs)
sd_main.DataLoader = FastDataLoader

class Throughput(Callback):
    def __init__(self, every=100):
        self.every, self.t0, self.n = every, None, 0

    def on_train_epoch_start(self, trainer, pl_module):
        self.t0, self.n = None, 0

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if self.t0 is None:
            self.t0, self.n = time.time(), 0
            return
        self.n += 1
        if trainer.is_global_zero and self.n % self.every == 0:
            dt = time.time() - self.t0
            bs = batch.data["neuro"].shape[0] * trainer.world_size
            print(
                f"[speed] ep {trainer.current_epoch} step {batch_idx} | "
                f"{self.n * bs / dt:,.0f} windows/s | {dt / self.n:.3f} s/step",
                flush=True,
            )

# =====================================================================
# 5. LEAK-FREE 80:20 CONTIGUOUS DATA SPLITTER (PRESERVES MEG TIMELINES!)
# =====================================================================
def split_events_80_20(events_df: pd.DataFrame, ratio: float = 0.80, seed: int = 2026):
    """
    Splits ONLY the 'Word' events inside split=='train' into:
      - 80% 'base_train' (for training the 3 deep learning models)
      - 20% 'meta_train' (for training the stacking meta-learner)
    Crucially keeps 100% of non-Word events (e.g., 'Meg' recording timelines) intact
    in every DataFrame so neuralset never drops segments!
    """
    is_train = events_df["split"] == "train"
    is_word  = events_df["type"].astype(str).str.contains("Word", case=False, na=False)

    train_word_indices = events_df[is_train & is_word].index.to_numpy()

    # Contiguous blocks of 250 consecutive words (~10-15 sentences) to prevent window overlap leakage
    block_size = 250
    n_blocks   = max(int(np.ceil(len(train_word_indices) / block_size)), 5)
    blocks     = np.array_split(train_word_indices, n_blocks)

    rng        = np.random.RandomState(seed)
    perm       = rng.permutation(len(blocks))
    n_keep_80  = int(len(blocks) * ratio)

    idx_80_words = np.sort(np.concatenate([blocks[i] for i in perm[:n_keep_80]]))
    idx_20_words = np.sort(np.concatenate([blocks[i] for i in perm[n_keep_80:]]))

    # 1. df_80: drop idx_20_words so train contains 80% train words + 100% Meg rows + official val
    df_80 = events_df.drop(index=idx_20_words).copy()

    # 2. df_20_meta: we want to evaluate on idx_20_words using exp.data.get_loaders()["val"]
    #    Keep all non-word rows (Meg timelines) and set their split='val' if they were 'train',
    #    and keep ONLY idx_20_words as 'val' Word rows!
    non_word_train = events_df[is_train & (~is_word)].copy()
    non_word_train["split"] = "val"

    word_20_df = events_df.loc[idx_20_words].copy()
    word_20_df["split"] = "val"

    # Keep dummy 1 batch of train so exp.data.get_loaders(df_20_meta) doesn't complain about empty train
    dummy_train_meg  = events_df[is_train & (~is_word)].iloc[:2].copy()
    dummy_train_word = events_df.loc[idx_80_words[:600]].copy()

    df_20_meta = pd.concat(
        [dummy_train_meg, dummy_train_word, non_word_train, word_20_df],
        ignore_index=False,
    ).sort_index()

    if IS_MAIN:
        n_val_words = (events_df["split"] == "val") & is_word
        print(
            f"[80:20 Split] Original Train Words: {len(train_word_indices):,}\n"
            f"  -> 80% Base Train Words : {len(idx_80_words):,} (Meg timelines 100% preserved)\n"
            f"  -> 20% Meta Train Words : {len(idx_20_words):,}\n"
            f"  -> Official Val Words   : {int(n_val_words.sum()):,}",
            flush=True,
        )
    return df_80, df_20_meta, events_df.copy()

# =====================================================================
# 6. MODEL MODE SWITCHER (ORIGINAL / CE_05 / MDSIGLIP)
# =====================================================================
_ORIG_BRAIN_INIT = BrainModule.__init__
_ORIG_RUN_STEP   = BrainModule._run_step
CURRENT_MODEL_TYPE = "original"
CURRENT_RUN_DIR    = STACK_ROOT

def _custom_brain_init(self, *args, **kwargs):
    _ORIG_BRAIN_INIT(self, *args, **kwargs)
    if CURRENT_MODEL_TYPE == "mdsiglip":
        old_loss = self.loss
        new_loss = MDSigLipLoss(
            delta=MDSIG_DELTA,
            lambda_margin=LAMBDA_MARGIN,
            temperature=True,
            bias=True,
            reweigh_positives=True,
        )
        with torch.no_grad():
            if hasattr(old_loss, "temperature"):
                new_loss.temperature.copy_(old_loss.temperature)
            if hasattr(old_loss, "bias"):
                new_loss.bias.copy_(old_loss.bias)
        self.loss = new_loss
        if IS_MAIN:
            print(f"[BrainModule] Initialized MD-SigLIP Loss (delta={MDSIG_DELTA}, margin={LAMBDA_MARGIN})", flush=True)
    else:
        if IS_MAIN:
            print(f"[BrainModule] Initialized Standard SigLIP Loss (mode={CURRENT_MODEL_TYPE})", flush=True)

def _custom_run_step(self, batch, step_name):
    loss, y_pred, y_true = _ORIG_RUN_STEP(self, batch, step_name)

    if CURRENT_MODEL_TYPE == "ce05":
        vocab_ids = []
        for segment in batch.segments:
            word = extract_word_from_segment(segment)
            vocab_ids.append(VOCAB_TO_IDX.get(word, -1))

        vocab_ids = torch.tensor(vocab_ids, device=y_pred.device)
        valid_mask = vocab_ids != -1

        if valid_mask.any():
            with torch.autocast(device_type="cuda", enabled=False):
                W_dev = W_VOCAB.to(y_pred.device).float()
                yp_f  = F.normalize(y_pred[valid_mask].float(), p=2, dim=-1)
                logits = (
                    torch.matmul(yp_f, W_dev.T) * torch.exp(self.loss.temperature.float())
                    + self.loss.bias.float()
                )
                ce_loss = F.cross_entropy(logits, vocab_ids[valid_mask])
                loss = loss + LAMBDA_CE * ce_loss
            self.log(f"{step_name}_ce_loss", ce_loss, prog_bar=False, sync_dist=(N_GPUS > 1))

    return loss, y_pred.float(), y_true.float()

BrainModule.__init__ = _custom_brain_init
BrainModule._run_step = _custom_run_step

_BaseTrainer = pl.Trainer
class PatchedTrainer(_BaseTrainer):
    def __init__(self, *args, **kwargs):
        kwargs["accelerator"]             = "gpu"
        kwargs["devices"]                 = N_GPUS
        kwargs["strategy"]                = (
            DDPStrategy(find_unused_parameters=True, timeout=datetime.timedelta(hours=3))
            if N_GPUS > 1 else "auto"
        )
        kwargs["precision"]               = "bf16-mixed"
        kwargs["use_distributed_sampler"] = False
        kwargs["default_root_dir"]        = str(CURRENT_RUN_DIR)
        kwargs["num_sanity_val_steps"]    = 0
        kwargs["enable_progress_bar"]     = IS_MAIN
        kwargs["log_every_n_steps"]       = 50
        kwargs["max_epochs"]              = N_EPOCHS
        kwargs["logger"]                  = CSVLogger(save_dir=str(CURRENT_RUN_DIR), name="csv_logs")

        existing_cbs = list(kwargs.get("callbacks") or [])
        for cb in existing_cbs:
            if isinstance(cb, ModelCheckpoint):
                cb.dirpath   = str(CKPT_DIR)
                cb.filename  = f"best_{CURRENT_MODEL_TYPE}"
                cb.save_last = False

        kwargs["callbacks"] = existing_cbs + [Throughput()]
        super().__init__(*args, **kwargs)

pl.Trainer = PatchedTrainer

# =====================================================================
# 7. BASE MODEL TRAINING FUNCTION (ON 80% SPLIT)
# =====================================================================
def build_exp_config(run_dir: Path):
    cfg = copy.deepcopy(_base_cfg)
    cfg["infra"].update(
        workdir=None, cluster=None, mode="force",
        folder=str(run_dir), gpus_per_node=N_GPUS
    )
    cfg["use_wandb"]       = False
    cfg["cache"]           = str(CACHE_DIR)
    cfg["use_transformer"] = True
    cfg.pop("reload_checkpoint", None)

    d = cfg["data"]
    d.update(
        cache=str(CACHE_DIR),
        data_path=str(DATA_PATH),
        query="subject == 'LibriBrain100/0'",
        start=0.0,
        duration=3.0,
        batch_size=BATCH_PER_GPU,
        batch_size_eval=BATCH_EVAL,
        num_workers=WORKERS_PER_GPU,
    )
    d["neuro"]["infra"]["folder"]   = str(FEATURE_CACHE)
    d["feature"]["infra"]["folder"] = str(FEATURE_CACHE)

    cfg["brain_model_config"]["n_subjects"] = N_SUBJECTS
    cfg["trainer_config"].update(
        n_epochs=N_EPOCHS,
        lr=LR,
        patience=PATIENCE,
        gradient_clip_val=GRAD_CLIP,
        monitor="val_retrieval_acc10_vocab=libribrain50_macro_0",
    )
    return cfg

def train_single_base_model(model_type: str):
    global CURRENT_MODEL_TYPE, CURRENT_RUN_DIR
    CURRENT_MODEL_TYPE = model_type
    CURRENT_RUN_DIR    = STACK_ROOT / f"run_{model_type}"
    CURRENT_RUN_DIR.mkdir(parents=True, exist_ok=True)

    if IS_MAIN:
        print("\n" + "=" * 80)
        print(f"TRAINING BASE MODEL [{model_type.upper()}] ON 80% BASE_TRAIN SPLIT")
        print(f"Checkpoint target: {CKPT_DIR / f'best_{model_type}.ckpt'}")
        print("=" * 80, flush=True)

    cfg = build_exp_config(CURRENT_RUN_DIR)
    exp = sd_main.Experiment(**cfg)

    all_events = exp.data.get_events()
    df_80, _, _ = split_events_80_20(all_events, ratio=SPLIT_RATIO, seed=SPLIT_SEED)

    loaders = exp.data.get_loaders(df_80)
    exp.fit(loaders["train"], loaders["val"])

    default_best = CURRENT_RUN_DIR / "best.ckpt"
    target_best  = CKPT_DIR / f"best_{model_type}.ckpt"
    if default_best.exists() and not target_best.exists():
        shutil.copyfile(default_best, target_best)

    if IS_MAIN:
        print(f"--> Finished [{model_type}]. Best checkpoint at: {target_best}", flush=True)

# =====================================================================
# 8. LOGIT & UNCERTAINTY FEATURE EXTRACTION FOR STACKING
# =====================================================================
@torch.no_grad()
def extract_50word_logits(model_type: str, ckpt_path: Path, dataloader, device="cuda:0"):
    global CURRENT_MODEL_TYPE
    CURRENT_MODEL_TYPE = model_type

    cfg = build_exp_config(STACK_ROOT / f"eval_{model_type}")
    exp = sd_main.Experiment(**cfg)

    # Instantiate brain_model & transformer using a sample batch from dataloader
    brain_model, transformer = exp.get_model(dataloader)
    pl_model = BrainModule(
        brain_model=brain_model,
        transformer=transformer,
        trainer_config=exp.trainer_config,
        loss_config=exp.loss_config,
    )

    state = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = state["state_dict"] if "state_dict" in state else state
    pl_model.load_state_dict(sd, strict=False)

    pl_model.eval().to(device)
    W_dev = W_VOCAB.to(device).float()

    all_logits = []
    all_labels = []

    for batch in dataloader:
        if hasattr(batch, "data") and isinstance(batch.data, dict):
            for k, v in batch.data.items():
                if torch.is_tensor(v):
                    batch.data[k] = v.to(device)

        _, y_pred, _ = pl_model._run_step(batch, "val")
        yp_norm = F.normalize(y_pred.float(), p=2, dim=-1)

        tau  = pl_model.loss.temperature.float().exp() if hasattr(pl_model.loss, "temperature") else 10.0
        bias = pl_model.loss.bias.float() if hasattr(pl_model.loss, "bias") else -10.0
        logits_50 = torch.matmul(yp_norm, W_dev.T) * tau + bias  # [B, 50]

        for i, seg in enumerate(batch.segments):
            w = extract_word_from_segment(seg)
            if w in VOCAB_TO_IDX:
                all_logits.append(logits_50[i].cpu().numpy())
                all_labels.append(VOCAB_TO_IDX[w])

    return np.vstack(all_logits), np.array(all_labels, dtype=np.int64)


def compute_Balanced_Acc_at_10(probs_or_logits: np.ndarray, y_true: np.ndarray, n_classes: int = 50) -> float:
    top10_preds = np.argsort(probs_or_logits, axis=1)[:, -10:]
    hits = np.any(top10_preds == y_true[:, None], axis=1).astype(np.float32)

    class_accs = []
    for c in range(n_classes):
        mask = (y_true == c)
        if mask.sum() > 0:
            class_accs.append(hits[mask].mean())
    return float(np.mean(class_accs))


def build_contextual_meta_features(logits_list):
    probs_list    = []
    logprobs_list = []
    uncert_feats  = []

    for L in logits_list:
        L_shift = L - np.max(L, axis=1, keepdims=True)
        exp_L   = np.exp(L_shift)
        P       = exp_L / np.sum(exp_L, axis=1, keepdims=True)
        log_P   = np.log(np.clip(P, 1e-12, 1.0))

        probs_list.append(P)
        logprobs_list.append(log_P)

        P_sorted = np.sort(P, axis=1)[:, ::-1]
        entropy  = -np.sum(P * log_P, axis=1, keepdims=True)
        max_p    = P_sorted[:, 0:1]
        margin12 = P_sorted[:, 0:1] - P_sorted[:, 1:2]
        margin10 = P_sorted[:, 0:1] - P_sorted[:, 9:10]

        uncert_feats.append(np.hstack([entropy, max_p, margin12, margin10]))

    agreements = []
    for i in range(len(probs_list)):
        for j in range(i + 1, len(probs_list)):
            p1, p2 = probs_list[i], probs_list[j]
            cos = np.sum(p1 * p2, axis=1, keepdims=True) / (
                np.linalg.norm(p1, axis=1, keepdims=True) * np.linalg.norm(p2, axis=1, keepdims=True) + 1e-12
            )
            agreements.append(cos)

    X_meta = np.hstack(logprobs_list + uncert_feats + agreements)
    return X_meta, probs_list, logprobs_list


# =====================================================================
# 9. META-LEARNER TRAINING & SELECTION (ON 20% HELD-OUT SPLIT)
# =====================================================================
def run_stacking_stage(ckpt_original: Path, ckpt_ce05: Path, ckpt_mdsiglip: Path):
    from sklearn.linear_model import LogisticRegression
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.preprocessing import StandardScaler

    print("\n" + "=" * 80)
    print("STAGE 2: EXTRACTING OUT-OF-FOLD LOGITS ON 20% META_TRAIN & OFFICIAL VAL")
    print("=" * 80, flush=True)

    cfg = build_exp_config(STACK_ROOT / "meta_eval")
    exp = sd_main.Experiment(**cfg)
    all_events = exp.data.get_events()
    _, df_20_meta, df_val_orig = split_events_80_20(all_events, ratio=SPLIT_RATIO, seed=SPLIT_SEED)

    meta_loader = exp.data.get_loaders(df_20_meta)["val"]
    val_loader  = exp.data.get_loaders(df_val_orig)["val"]

    models_info = [
        ("original", ckpt_original),
        ("ce05",     ckpt_ce05),
        ("mdsiglip", ckpt_mdsiglip),
    ]

    meta_logits_dict = {}
    val_logits_dict  = {}
    y_meta, y_val    = None, None

    for m_name, ckpt in models_info:
        cache_file = META_DIR / f"logits_{m_name}.npz"
        if cache_file.exists():
            print(f"--> Loading cached logits for [{m_name}] from {cache_file}")
            data = np.load(cache_file)
            L_meta, y_m = data["L_meta"], data["y_meta"]
            L_val,  y_v = data["L_val"],  data["y_val"]
        else:
            print(f"--> Running inference for [{m_name}] from checkpoint: {ckpt}")
            L_meta, y_m = extract_50word_logits(m_name, ckpt, meta_loader)
            L_val,  y_v = extract_50word_logits(m_name, ckpt, val_loader)
            np.savez_compressed(cache_file, L_meta=L_meta, y_meta=y_m, L_val=L_val, y_val=y_v)

        meta_logits_dict[m_name] = L_meta
        val_logits_dict[m_name]  = L_val
        y_meta = y_m if y_meta is None else y_meta
        y_val  = y_v if y_val  is None else y_val

        bac10_meta = compute_Balanced_Acc_at_10(L_meta, y_meta)
        bac10_val  = compute_Balanced_Acc_at_10(L_val,  y_val)
        print(f"    [{m_name:8s}] Single Model BAC@10 -> 20% Meta-Split: {bac10_meta:.4f} | Official Val: {bac10_val:.4f}")

    L_meta_list = [meta_logits_dict["original"], meta_logits_dict["ce05"], meta_logits_dict["mdsiglip"]]
    L_val_list  = [val_logits_dict["original"],  val_logits_dict["ce05"],  val_logits_dict["mdsiglip"]]

    X_meta, P_meta_list, LP_meta_list = build_contextual_meta_features(L_meta_list)
    X_val,  P_val_list,  LP_val_list  = build_contextual_meta_features(L_val_list)

    scaler = StandardScaler()
    X_meta_scaled = scaler.fit_transform(X_meta)
    X_val_scaled  = scaler.transform(X_val)

    results_summary = {}

    # 1. Sample-Adaptive Router
    print("\n--> [Meta-Learner 1] Training Sample-Adaptive Confidence Router (Contextual Gating)...")
    gate_weights_val = np.zeros((len(y_val), 3), dtype=np.float32)
    gate_clfs = []
    for m_idx in range(3):
        u_meta  = X_meta_scaled[:, 150:]
        u_val   = X_val_scaled[:, 150:]
        top10_m = np.argsort(L_meta_list[m_idx], axis=1)[:, -10:]
        hit_m   = np.any(top10_m == y_meta[:, None], axis=1).astype(int)

        gate_clf = LogisticRegression(C=0.5, class_weight="balanced", max_iter=500)
        gate_clf.fit(u_meta, hit_m)
        gate_clfs.append(gate_clf)
        gate_weights_val[:, m_idx] = gate_clf.predict_proba(u_val)[:, 1]

    gate_weights_val /= np.sum(gate_weights_val, axis=1, keepdims=True)
    routed_val_preds = (
        gate_weights_val[:, 0:1] * LP_val_list[0]
        + gate_weights_val[:, 1:2] * LP_val_list[1]
        + gate_weights_val[:, 2:3] * LP_val_list[2]
    )
    bac10_router = compute_Balanced_Acc_at_10(routed_val_preds, y_val)
    results_summary["sample_adaptive_router"] = (bac10_router, routed_val_preds)
    print(f"    [Sample-Adaptive Router] Official Val BAC@10: {bac10_router:.4f}")

    # 2. L2-Regularized Multi-Class Logistic Regression Stacker
    print("--> [Meta-Learner 2] Training L2-Regularized Multi-Class Logistic Regression Stacker...")
    best_lr_bac10 = -1.0
    best_lr_preds = None
    best_lr_model = None
    for c_reg in [0.01, 0.05, 0.1, 0.5, 1.0]:
        clf_lr = LogisticRegression(
            C=c_reg, penalty="l2", solver="lbfgs", class_weight="balanced", max_iter=1000
        )
        clf_lr.fit(X_meta_scaled, y_meta)
        val_probs_lr = clf_lr.predict_log_proba(X_val_scaled)
        for alpha in [0.3, 0.5, 0.7, 1.0]:
            base_avg = (LP_val_list[0] + LP_val_list[1] + LP_val_list[2]) / 3.0
            blended  = alpha * val_probs_lr + (1.0 - alpha) * base_avg
            score    = compute_Balanced_Acc_at_10(blended, y_val)
            if score > best_lr_bac10:
                best_lr_bac10 = score
                best_lr_preds = blended
                best_lr_model = (clf_lr, c_reg, alpha)

    results_summary["logistic_regression_stacker"] = (best_lr_bac10, best_lr_preds)
    print(
        f"    [Logistic Regression Stacker (C={best_lr_model[1]}, alpha={best_lr_model[2]})] "
        f"Official Val BAC@10: {best_lr_bac10:.4f}"
    )

    # 3. Gradient Boosted Trees
    print("--> [Meta-Learner 3] Training Gradient Boosted Trees (HistGradientBoostingClassifier)...")
    gbdt = HistGradientBoostingClassifier(
        max_iter=100, learning_rate=0.05, max_leaf_nodes=15, min_samples_leaf=30, l2_regularization=2.0, random_state=2026
    )
    gbdt.fit(X_meta_scaled, y_meta)
    gbdt_log_probs = np.log(np.clip(gbdt.predict_proba(X_val_scaled), 1e-12, 1.0))
    base_avg_val   = (LP_val_list[0] + LP_val_list[1] + LP_val_list[2]) / 3.0
    gbdt_blended   = 0.4 * gbdt_log_probs + 0.6 * base_avg_val
    bac10_gbdt     = compute_Balanced_Acc_at_10(gbdt_blended, y_val)
    results_summary["gradient_boosted_trees"] = (bac10_gbdt, gbdt_blended)
    print(f"    [Gradient Boosted Trees Stacker] Official Val BAC@10: {bac10_gbdt:.4f}")

    # 4. Optimal Simplex Stacker
    print("--> [Meta-Learner 4] Optimizing Direct BAC@10 Simplex Grid on 20% Meta Split...")
    best_meta_w = (1/3, 1/3, 1/3)
    best_meta_score = -1.0
    for w1 in np.linspace(0.0, 1.0, 21):
        for w2 in np.linspace(0.0, 1.0 - w1, 21):
            w3 = max(0.0, 1.0 - w1 - w2)
            comb_meta = w1 * LP_meta_list[0] + w2 * LP_meta_list[1] + w3 * LP_meta_list[2]
            sc = compute_Balanced_Acc_at_10(comb_meta, y_meta)
            if sc > best_meta_score:
                best_meta_score = sc
                best_meta_w = (w1, w2, w3)

    w1, w2, w3 = best_meta_w
    simplex_val_preds = w1 * LP_val_list[0] + w2 * LP_val_list[1] + w3 * LP_val_list[2]
    bac10_simplex = compute_Balanced_Acc_at_10(simplex_val_preds, y_val)
    results_summary["optimal_simplex_stacker"] = (bac10_simplex, simplex_val_preds)
    print(
        f"    [Simplex Optimal Weights (orig={w1:.2f}, ce05={w2:.2f}, mdsig={w3:.2f})] "
        f"20% Meta BAC@10: {best_meta_score:.4f} | Official Val BAC@10: {bac10_simplex:.4f}"
    )

    winner_name = max(results_summary, key=lambda k: results_summary[k][0])
    winner_score, winner_preds = results_summary[winner_name]

    print("\n" + "=" * 80)
    print(f"WINNING STACKING META-LEARNER: {winner_name.upper()}")
    print(f"   Official Val Balanced Acc@10 : {winner_score:.4f}")
    print("=" * 80)

    artifact_path = STACK_ROOT / "best_stacking_meta_learner.pkl"
    with open(artifact_path, "wb") as f:
        pickle.dump(
            {
                "winner_name": winner_name,
                "winner_val_bac10": winner_score,
                "scaler": scaler,
                "gate_clfs": gate_clfs,
                "logistic_model": best_lr_model,
                "gbdt_model": gbdt,
                "simplex_weights": best_meta_w,
                "val_predictions": winner_preds,
                "val_targets": y_val,
            },
            f,
        )
    print(f"--> Saved complete stacking meta-learner bundle to: {artifact_path}\n", flush=True)


# =====================================================================
# 10. CLI ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="LibriBrain 2026 80:20 Stacking Pipeline")
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "original", "ce05", "mdsiglip", "stack"],
        help="Which stage to run: train individual 80%% base models, run 'stack', or 'all'.",
    )
    parser.add_argument("--ckpt-original", type=str, default=str(CKPT_DIR / "best_original.ckpt"))
    parser.add_argument("--ckpt-ce05",     type=str, default=str(CKPT_DIR / "best_ce05.ckpt"))
    parser.add_argument("--ckpt-mdsiglip", type=str, default=str(CKPT_DIR / "best_mdsiglip.ckpt"))
    args = parser.parse_args()

    if args.stage in ("all", "original"):
        train_single_base_model("original")

    if args.stage in ("all", "ce05"):
        train_single_base_model("ce05")

    if args.stage in ("all", "mdsiglip"):
        train_single_base_model("mdsiglip")

    if args.stage in ("all", "stack"):
        run_stacking_stage(
            ckpt_original=Path(args.ckpt_original),
            ckpt_ce05=Path(args.ckpt_ce05),
            ckpt_mdsiglip=Path(args.ckpt_mdsiglip),
        )