#!/usr/bin/env python
import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
WORKSPACE_ROOT = os.environ.get("WORKSPACE_ROOT", str(Path(PNPL_ROOT).parent))
"""
LibriBrain100: Pristine d'Ascoli Architecture with Auxiliary Cross-Entropy Loss
Settings:
- Auxiliary Cross-Entropy Loss weight: lambda = 0.01
- Total Epochs: 20 (No early stopping)
- Saves best checkpoint as: best_ce_001.ckpt
- Saves last checkpoint as: last_ce_001.ckpt
- Hardware: Blackwell RTX PRO 6000 GPU 0, bf16-mixed
- Results Path: /path/to/pnpl/pnpl_forward/dascoli_ce_001_results/
"""
import os
import sys
import time
import types
import datetime
import warnings
import copy
import shutil
from pathlib import Path

warnings.filterwarnings("ignore")

# =====================================================================
# 1. USER SETTINGS & ENVIRONMENT PATHS
# =====================================================================
REPO_ROOT = str(PNPL_ROOT) + '/dascoli-word-decoding'
DATA_PATH = str(PNPL_ROOT) + '/libribrain_data/deep_track'
WORK_DIR = Path(str(PNPL_ROOT) + '/pnpl_forward')
RUN_NAME = "dascoli_ce_001_ep20"

N_EPOCHS = 20
LR = 1.0e-4
GRAD_CLIP = 1.0
PATIENCE = 999  # Effectively infinite
LAMBDA_CE = 0.01  # Auxiliary loss weight requested by user
BATCH_PER_GPU = 256
BATCH_EVAL = 512
WORKERS_PER_GPU = 30
PREFETCH = 6
N_SUBJECTS = 40
SHUFFLE_SEED = 1234
FINAL_GELU = False

CACHE_DIR = Path(str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli/work_09.10.2026/runs_dascoli_fresh/cache')
FEATURE_CACHE = Path(str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli/work_09.10.2026/runs_msnn_fresh/cache/sentence_decoding')
RUN_DIR = WORK_DIR / "dascoli_ce_001_results"

for d in (WORK_DIR, CACHE_DIR, FEATURE_CACHE, RUN_DIR):
    d.mkdir(parents=True, exist_ok=True)

if "kenlm" not in sys.modules or not hasattr(sys.modules["kenlm"], "State"):
    _k = types.ModuleType("kenlm")
    _k.State = object
    _k.Model = object
    sys.modules["kenlm"] = _k

for p in [f"{REPO_ROOT}/neuralset", f"{REPO_ROOT}/neuraltrain", REPO_ROOT]:
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

os.environ["DATAPATH"] = str(Path(DATA_PATH).parent)
os.environ["LIBRIBRAIN100_PATH"] = str(DATA_PATH)
os.environ["SAVEPATH"] = str(RUN_DIR)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"

import torch
import torch.nn.functional as F
import torch.distributed as dist
import numpy as np
import pytorch_lightning as pl
from pytorch_lightning.callbacks import Callback, EarlyStopping, ModelCheckpoint
from pytorch_lightning.strategies import DDPStrategy
from pytorch_lightning.loggers import CSVLogger

from sentence_decoding import main as sd_main
from sentence_decoding.callbacks import TestRetrieval
from sentence_decoding.pl_module import BrainModule
from sentence_decoding.utils import ShuffledSegmentDataset
from neuraltrain.losses.losses import SigLipLoss

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

N_GPUS = 1
IS_MAIN = True

# --- 1. Universal NCCL CPU all_gather Fix ---
_orig_all_gather = dist.all_gather
def _safe_all_gather(tensor_list, tensor, group=None, async_op=False):
    if tensor.is_cpu:
        device = torch.device("cuda", torch.cuda.current_device())
        t_cuda = tensor.to(device)
        t_list_cuda = [t.to(device) for t in tensor_list]
        work = _orig_all_gather(t_list_cuda, t_cuda, group=group, async_op=async_op)
        if async_op:
            work.wait()
        for src, dst in zip(t_list_cuda, tensor_list):
            dst.copy_(src.to("cpu"))
        return work
    return _orig_all_gather(tensor_list, tensor, group=group, async_op=async_op)
dist.all_gather = _safe_all_gather

# --- 2. Bypass Sentence BLEU Evaluation Crash ---
def _no_sentence_metrics(self, y_pred, y_true, true_words, sentence_uids, metrics):
    return {}, [], [], []
TestRetrieval._get_sentence_metrics = _no_sentence_metrics

_orig_save = TestRetrieval._save_outputs
def _save_rank0(self, trainer, step_name):
    if trainer.is_global_zero:
        _orig_save(self, trainer, step_name)
TestRetrieval._save_outputs = _save_rank0

# --- 3. Autocast-safe Contrastive Loss ---
_orig_sig = SigLipLoss.forward
def _sig_fp32(self, estimate, candidate):
    with torch.autocast(device_type="cuda", enabled=False):
        return _orig_sig(self, estimate.float(), candidate.float())
SigLipLoss.forward = _sig_fp32

# --- 4. CE Auxiliary Loss (_run_step_ce with lambda=0.01) ---
_orig_run_step = BrainModule._run_step
def _run_step_ce(self, batch, step_name):
    loss, y_pred, y_true = _orig_run_step(self, batch, step_name)
    vocab_ids = []
    for segment in batch.segments:
        if isinstance(segment._trigger, dict):
            word = segment._trigger.get("word", segment._trigger.get("label", ""))
        else:
            word = getattr(segment._trigger, "word", getattr(segment._trigger, "label", str(segment._trigger)))
            if hasattr(segment, 'events') and segment.events:
                word = segment.events[0].get('word', word)

        word = norm_w(word)
        if word in VOCAB_TO_IDX:
            vocab_ids.append(VOCAB_TO_IDX[word])
        else:
            vocab_ids.append(-1)
    vocab_ids = torch.tensor(vocab_ids, device=y_pred.device)
    valid_mask = vocab_ids != -1

    if valid_mask.any():
        W_dev = W.to(y_pred.device)
        logits = torch.matmul(y_pred[valid_mask], W_dev.T) * torch.exp(self.loss.temperature) + self.loss.bias
        ce_loss = F.cross_entropy(logits, vocab_ids[valid_mask])
        total_loss = loss + LAMBDA_CE * ce_loss
        self.log(f"{step_name}_ce_loss", ce_loss)
    else:
        total_loss = loss

    return total_loss, y_pred.float(), y_true.float()
BrainModule._run_step = _run_step_ce

# --- 5. Shuffling & Fast DataLoader ---
class SeededShuffleSentences(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        np.random.seed(SHUFFLE_SEED + trainer.current_epoch)
        trainer.train_dataloader.dataset.shuffle()
sd_main.ShuffleSentences = SeededShuffleSentences

def _slim(collate):
    def fn(batches):
        out = collate(batches)
        for seg in out.segments:
            seg.events = None
            seg._event_list = None
        return out
    return fn

_OrigDataLoader = sd_main.DataLoader
def FastDataLoader(dataset, *args, **kwargs):
    if kwargs.get("num_workers", 0) > 0:
        kwargs.setdefault("prefetch_factor", PREFETCH)
    if kwargs.get("collate_fn") is not None:
        kwargs["collate_fn"] = _slim(kwargs["collate_fn"])
    return _OrigDataLoader(dataset, *args, **kwargs)
sd_main.DataLoader = FastDataLoader

# --- 6. Checkpoint Renaming & Management Callback ---
class CheckpointManagerCallback(Callback):
    def on_train_epoch_end(self, trainer, pl_module):
        best_path = RUN_DIR / "best_ce_001.ckpt"
        last_path = RUN_DIR / "last_ce_001.ckpt"
        orig_best = RUN_DIR / "best.ckpt"
        orig_last = RUN_DIR / "last.ckpt"
        if orig_best.exists():
            shutil.copyfile(orig_best, best_path)
        if orig_last.exists():
            shutil.copyfile(orig_last, last_path)

    def on_train_end(self, trainer, pl_module):
        best_path = RUN_DIR / "best_ce_001.ckpt"
        last_path = RUN_DIR / "last_ce_001.ckpt"
        orig_best = RUN_DIR / "best.ckpt"
        orig_last = RUN_DIR / "last.ckpt"
        if orig_best.exists() and not best_path.exists():
            shutil.copyfile(orig_best, best_path)
        if orig_last.exists():
            shutil.copyfile(orig_last, last_path)
        print(f"\n[CheckpointManager] Saved checkpoints:\n  -> {best_path}\n  -> {last_path}\n", flush=True)

# --- 7. Throughput Monitor ---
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
            print(f"[speed] ep {trainer.current_epoch} step {batch_idx} | "
                  f"{self.n * bs / dt:,.0f} windows/s | {dt / self.n:.3f} s/step", flush=True)

# --- 8. Patch Lightning Trainer (Disables EarlyStopping, configures custom names) ---
_BaseTrainer = pl.Trainer
class PatchedTrainer(_BaseTrainer):
    def __init__(self, *args, **kwargs):
        kwargs["accelerator"] = "gpu"
        kwargs["devices"] = 1
        kwargs["strategy"] = "auto"
        kwargs["precision"] = "bf16-mixed"
        kwargs["use_distributed_sampler"] = False
        kwargs["default_root_dir"] = str(RUN_DIR)
        kwargs["num_sanity_val_steps"] = 0
        kwargs["enable_progress_bar"] = IS_MAIN
        kwargs["log_every_n_steps"] = 50
        kwargs["max_epochs"] = N_EPOCHS

        if not kwargs.get("logger"):
            kwargs["logger"] = CSVLogger(save_dir=str(RUN_DIR), name="csv_logs")

        existing_callbacks = kwargs.get("callbacks") or []
        filtered_callbacks = [
            cb for cb in existing_callbacks
            if not isinstance(cb, EarlyStopping)
        ]

        for cb in filtered_callbacks:
            if isinstance(cb, ModelCheckpoint):
                cb.filename = "best_ce_001"
                cb.save_last = True

        kwargs["callbacks"] = filtered_callbacks + [Throughput(), CheckpointManagerCallback()]
        super().__init__(*args, **kwargs)
pl.Trainer = PatchedTrainer

# =====================================================================
# 9. CONFIGURATION & VOCABULARY
# =====================================================================
from sentence_decoding.grids.libribrain100 import LIBRIBRAIN100_50_WORD_VOCABULARY
vocab_matrix = torch.load(str(PNPL_ROOT) + '/pnpl_forward/t5_large_vocab_embeddings.pt', map_location='cpu', weights_only=False)
def norm_w(w): return str(w).strip().lower().replace("\u2019", "'").replace("'", "'")
lookup = {norm_w(k): v.float() for k, v in vocab_matrix.items()}
for k, v in vocab_matrix.items(): lookup.setdefault(norm_w(k).replace("'", ""), v.float())
W = torch.stack([lookup[norm_w(w)]/lookup[norm_w(w)].norm(dim=-1,keepdim=True) for w in LIBRIBRAIN100_50_WORD_VOCABULARY])
VOCAB_TO_IDX = {norm_w(w): i for i, w in enumerate(LIBRIBRAIN100_50_WORD_VOCABULARY)}

from sentence_decoding.grids.libribrain100 import updated_config as _base_cfg
cfg = copy.deepcopy(_base_cfg)
cfg["infra"].update(workdir=None, cluster=None, mode="force",
                    folder=str(RUN_DIR), gpus_per_node=1)
cfg["use_wandb"] = False
cfg["cache"] = str(CACHE_DIR)
cfg["use_transformer"] = True
cfg.pop("reload_checkpoint", None)

d = cfg["data"]
d.update(cache=str(CACHE_DIR), data_path=str(DATA_PATH),
         query="subject == 'LibriBrain100/0'", start=0.0, duration=3.0,
         batch_size=BATCH_PER_GPU, batch_size_eval=BATCH_EVAL,
         num_workers=WORKERS_PER_GPU)
d["neuro"]["infra"]["folder"] = str(FEATURE_CACHE)
d["feature"]["infra"]["folder"] = str(FEATURE_CACHE)

cfg["brain_model_config"]["n_subjects"] = N_SUBJECTS
cfg["trainer_config"].update(
    n_epochs=N_EPOCHS, lr=LR, patience=PATIENCE, gradient_clip_val=GRAD_CLIP,
    monitor="val_retrieval_acc10_vocab=libribrain50_macro_0",
)

# =====================================================================
# 10. ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    print("=" * 80)
    print(f"Original d'Ascoli + Auxiliary CE (lambda={LAMBDA_CE}) | GPU=0 | bf16")
    print(f"Batch={BATCH_PER_GPU} | Epochs={N_EPOCHS} (NO EARLY STOPPING) | lr={LR}")
    print(f"Checkpoints will be saved as:")
    print(f"  -> Best: {RUN_DIR / 'best_ce_001.ckpt'}")
    print(f"  -> Last: {RUN_DIR / 'last_ce_001.ckpt'}")
    print(f"Reading from cache: {FEATURE_CACHE}")
    print(f"Run directory: {RUN_DIR}")
    print("=" * 80, flush=True)

    exp = sd_main.Experiment(**cfg)

    print("--> Loading preprocessed event manifest...", flush=True)
    events = exp.data.get_events()
    print(f"--> Found {len(events):,} events across Subject 0.", flush=True)

    loaders = exp.data.get_loaders(events)
    print("--> Starting fit on Blackwell GPU 0...", flush=True)

    exp.fit(loaders["train"], loaders["val"])

    print(f"--> Training completed cleanly! Checkpoints saved to: {RUN_DIR}", flush=True)
