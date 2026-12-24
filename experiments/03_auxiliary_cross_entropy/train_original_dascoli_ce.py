#!/usr/bin/env python
import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
"""
LibriBrain100: d'Ascoli word decoding + surgical Multi-Scale CNN (MSNN) encoder
Hardware: Dual Blackwell RTX PRO 6000 GPUs, PyTorch Lightning DDP, bf16-mixed.
"""
import os
import sys
import time
import types
import datetime
import warnings
# import resource
import copy
from pathlib import Path

warnings.filterwarnings("ignore")

# =====================================================================
# 1. USER SETTINGS & ENVIRONMENT PATHS
# =====================================================================
REPO_ROOT = str(PNPL_ROOT) + '/dascoli-word-decoding'
DATA_PATH = str(PNPL_ROOT) + '/libribrain_data/deep_track'
WORK_DIR = Path(str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli/work_09.10.2026')
RUN_NAME = os.environ.get("RUN_NAME", "dascoli_ce_ddp_v1")

N_EPOCHS = 50
LR = 1.0e-4
GRAD_CLIP = 1.0
PATIENCE = 5
BATCH_PER_GPU = 256
BATCH_EVAL = 512
WORKERS_PER_GPU = 30
PREFETCH = 6
N_SUBJECTS = 40
SHUFFLE_SEED = 1234
FINAL_GELU = False

RUNS_DIR = WORK_DIR / "runs_dascoli_fresh"
CACHE_DIR = RUNS_DIR / "cache"
FEATURE_CACHE = Path(str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli/work_09.10.2026/runs_msnn_fresh/cache/sentence_decoding')
RUN_DIR = RUNS_DIR / "results" / RUN_NAME

for d in (WORK_DIR, RUNS_DIR, CACHE_DIR, FEATURE_CACHE, RUN_DIR):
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
os.environ["SAVEPATH"] = str(RUNS_DIR)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ.setdefault("NCCL_DEBUG", "WARN")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

# _soft, _hard = resource.getrlimit(resource.RLIMIT_NOFILE)
#

LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
IS_MAIN = LOCAL_RANK == 0

import numpy as np
import torch
import torch.nn as nn
import torch.distributed as dist
import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import DDPStrategy

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True

N_GPUS = int(os.environ.get("NUM_GPUS", torch.cuda.device_count()))

# =====================================================================
# 3. CRITICAL RUNTIME PATCHES
# =====================================================================
from sentence_decoding import main as sd_main
from sentence_decoding.callbacks import TestRetrieval
from sentence_decoding.pl_module import BrainModule
from sentence_decoding.utils import ShuffledSegmentDataset
from neuraltrain.losses.losses import SigLipLoss

# --- 1. Universal NCCL CPU all_gather Fix (Fixes "No backend type associated with device type cpu") ---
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
        total_loss = loss + 0.1 * ce_loss
        self.log(f"{step_name}_ce_loss", ce_loss)
    else:
        total_loss = loss

    return total_loss, y_pred.float(), y_true.float()
BrainModule._run_step = _run_step_ce


# --- 4. Shuffling & Contiguous Distributed Sampler ---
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
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            return torch.distributed.get_rank(), torch.distributed.get_world_size()
        return 0, 1

    def __len__(self):
        return len(self.dataset) // self._rw()[1]

    def __iter__(self):
        r, w = self._rw()
        per = len(self.dataset) // w
        return iter(range(r * per, (r + 1) * per))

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
            print(f"[speed] ep {trainer.current_epoch} step {batch_idx} | "
                  f"{self.n * bs / dt:,.0f} windows/s | {dt / self.n:.3f} s/step", flush=True)

# --- 5. Patch Lightning Trainer directly (Bypasses Pydantic ValidationError) ---
_BaseTrainer = pl.Trainer
class PatchedTrainer(_BaseTrainer):
    def __init__(self, *args, **kwargs):
        kwargs["accelerator"] = "gpu"
        kwargs["devices"] = N_GPUS
        kwargs["strategy"] = (
            DDPStrategy(find_unused_parameters=True, timeout=datetime.timedelta(hours=3))
            if N_GPUS > 1 else "auto"
        )
        kwargs["precision"] = "bf16-mixed"
        kwargs["use_distributed_sampler"] = False
        kwargs["default_root_dir"] = str(RUN_DIR)
        kwargs["num_sanity_val_steps"] = 0
        kwargs["enable_progress_bar"] = IS_MAIN
        kwargs["log_every_n_steps"] = 50
        if not kwargs.get("logger"):
            kwargs["logger"] = CSVLogger(save_dir=str(RUN_DIR), name="csv_logs")
        kwargs["callbacks"] = list(kwargs.get("callbacks") or []) + [Throughput()]
        super().__init__(*args, **kwargs)
pl.Trainer = PatchedTrainer

# =====================================================================
# 4. CONFIGURATION
# =====================================================================

import torch.nn.functional as F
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
                    folder=str(RUN_DIR), gpus_per_node=N_GPUS)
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
# 5. ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    if IS_MAIN:
        print("=" * 80)
        print(f"Original d'Ascoli + CrossEntropy | GPUs={N_GPUS} | bf16 | batch {BATCH_PER_GPU}/GPU "
              f"(global {BATCH_PER_GPU * N_GPUS}) | epochs={N_EPOCHS} | lr={LR}")
        print(f"Reading directly from preprocessed cache: {CACHE_DIR}")
        print(f"Run directory: {RUN_DIR}")
        print("=" * 80, flush=True)

    exp = sd_main.Experiment(**cfg)

    if IS_MAIN:
        print("--> Loading preprocessed event manifest...", flush=True)
    events = exp.data.get_events()
    if IS_MAIN:
        print(f"--> Found {len(events):,} events across Subject 0.", flush=True)

    loaders = exp.data.get_loaders(events)
    if IS_MAIN:
        print("--> Starting fit (Rank 1 launched automatically by Lightning DDP)...", flush=True)

    exp.fit(loaders["train"], loaders["val"])

    if IS_MAIN:
        print(f"--> Training completed cleanly. Checkpoints saved to: {RUN_DIR}", flush=True)