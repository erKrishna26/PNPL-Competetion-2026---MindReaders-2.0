#!/usr/bin/env python
import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
WORKSPACE_ROOT = os.environ.get("WORKSPACE_ROOT", str(Path(PNPL_ROOT).parent))
"""
LibriBrain100: d'Ascoli word decoding + MD-SigLIP (Margin-Regularized Duplicate-aware SigLIP)
Paper: arXiv:2608.16975 (Wang et al., 2026)

Loss = D-SigLIP (multi-positive BCE with duplicate masking)
     + lambda_margin * L_margin (listwise: penalise negatives ranking above positive cluster)

Equations:
  s_ij   = tau * <z_i, t_j> + b                                   (eq. 1)
  M_jk   = 1(cosine(t_j, t_k) >= delta)                           (eq. 3)
  Y_ij   = M_ij                                                    positive targets
  L_D    = (1/B) sum_i sum_j BCE(s_ij, Y_ij)                      (eq. 5)
  s^pos_i = log( (1/|P_i|) * sum_{j in P_i} exp(s_ij) )          log-mean-exp
  L_margin = (1/B) sum_i softplus( log sum_{j in N_i} exp(s_ij - s^pos_i) )  (eq. 7)
  L_MD-SigLIP = L_D + lambda_margin * L_margin                    (eq. 8)

Architecture: original d'Ascoli SimpleConvTimeAgg + TransformerEncoder (no MSNN, no CE head).
Run directory: /path/to/pnpl/pnpl_ashmitaa/runs_mdsigliip/results/dascoli_mdsigliip_v1/
Hardware: Dual Blackwell RTX PRO 6000 GPUs, PyTorch Lightning DDP, bf16-mixed.
"""
import os
import sys
import time
import types
import datetime
import warnings
import copy
from pathlib import Path

warnings.filterwarnings("ignore")

# =====================================================================
# 1. USER SETTINGS & PATHS
# =====================================================================
REPO_ROOT  = str(PNPL_ROOT) + '/dascoli-word-decoding'   # original d'Ascoli repo only
DATA_PATH  = str(PNPL_ROOT) + '/libribrain_data/deep_track'

# ── Ashmitaa's folder ──────────────────────────────────────────────
ASHMITAA_ROOT = Path(str(PNPL_ROOT) + '/pnpl_ashmitaa')
RUNS_DIR      = ASHMITAA_ROOT / "runs_mdsigliip"
RUN_NAME      = os.environ.get("RUN_NAME", "dascoli_mdsigliip_v1")
RUN_DIR       = RUNS_DIR / "results" / RUN_NAME
CACHE_DIR     = RUNS_DIR / "cache"

# Feature cache: reuse preprocessed MEG/text features from existing run
# (read-only; no data is written here)
FEATURE_CACHE = Path(
    str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli'
    "/work_09.10.2026/runs_msnn_fresh/cache/sentence_decoding"
)

for d in (RUNS_DIR, RUN_DIR, CACHE_DIR):
    d.mkdir(parents=True, exist_ok=True)

# ── MD-SigLIP hyperparameters (arXiv:2608.16975) ───────────────────
MDSIG_DELTA   = 0.999   # cosine threshold for text-space duplicate detection
LAMBDA_MARGIN = 0.3     # weight of listwise margin term

# ── Training hyperparameters ────────────────────────────────────────
N_EPOCHS        = 50
LR              = 1.0e-4
GRAD_CLIP       = 1.0
PATIENCE        = 5
BATCH_PER_GPU   = 256
BATCH_EVAL      = 512
WORKERS_PER_GPU = 30
PREFETCH        = 6
N_SUBJECTS      = 40
SHUFFLE_SEED    = 1234

# ── Environment ─────────────────────────────────────────────────────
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
os.environ["SAVEPATH"]               = str(RUNS_DIR)
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["OMP_NUM_THREADS"]        = "1"
os.environ["MKL_NUM_THREADS"]        = "1"
os.environ.setdefault("NCCL_DEBUG", "WARN")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

LOCAL_RANK = int(os.environ.get("LOCAL_RANK", "0"))
IS_MAIN    = LOCAL_RANK == 0

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import lightning.pytorch as pl
from lightning.pytorch.callbacks import Callback
from lightning.pytorch.loggers import CSVLogger
from lightning.pytorch.strategies import DDPStrategy

torch.set_float32_matmul_precision("high")
torch.backends.cudnn.benchmark        = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32       = True

N_GPUS = int(os.environ.get("NUM_GPUS", torch.cuda.device_count()))

# =====================================================================
# 2. MD-SigLIP LOSS  (exact implementation of arXiv:2608.16975)
# =====================================================================

class MDSigLipLoss(nn.Module):
    """
    Margin-Regularized Duplicate-aware SigLIP (MD-SigLIP).
    arXiv:2608.16975, Wang et al. 2026, equations 1–8.

    Parameters
    ----------
    delta : float
        Cosine similarity threshold for text-space duplicate detection (eq. 3).
        Default 0.999 matches the existing D-SigLIP codebase.
    lambda_margin : float
        Weight of the listwise margin regularisation term (eq. 8). Range 0.1–0.5.
    temperature : bool
        Learnable temperature parameter; initialised to ln(10) ≈ 2.303.
    bias : bool
        Learnable bias; initialised to -10.0 (most pairs are negative).
    reweigh_positives : bool
        Zero-out duplicate entries in BCE to avoid double-counting within a cluster.
    """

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
            nn.Parameter(torch.tensor(10.0).log())     # init = ln(10)
            if temperature
            else nn.Parameter(torch.tensor(0.0), requires_grad=False)
        )
        self.bias = (
            nn.Parameter(torch.tensor(-10.0))
            if bias
            else nn.Parameter(torch.tensor(0.0), requires_grad=False)
        )

    # ── helpers ───────────────────────────────────────────────────────
    def _similarity_scores(self, z: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """s_ij = tau * <z_i, t_j> + b  (eq. 1). Both inputs L2-normalised."""
        return torch.matmul(z, t.T) * self.temperature.exp() + self.bias  # [B, B']

    def _duplicate_mask(self, t: torch.Tensor) -> torch.Tensor:
        """M_jk = 1(cosine(t_j,t_k) >= delta)  (eqs. 2–3). Returns [B', B']."""
        t_n = F.normalize(t, p=2, dim=-1)
        return (torch.matmul(t_n, t_n.T) >= self.delta).float()

    # ── forward ───────────────────────────────────────────────────────
    def forward(self, estimate: torch.Tensor, candidate: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        estimate  : [B,  d] — L2-normalised brain embeddings
        candidate : [B', d] — L2-normalised text (T5) embeddings, B' >= B

        Returns
        -------
        Scalar loss: L_D-SigLIP + lambda_margin * L_margin
        """
        assert estimate.size(0) <= candidate.size(0), (
            f"need B' >= B, got {candidate.size(0)} < {estimate.size(0)}"
        )

        B, Bp = estimate.size(0), candidate.size(0)
        S      = self._similarity_scores(estimate, candidate)  # [B, B']
        M_full = self._duplicate_mask(candidate)               # [B', B']
        M      = M_full[:B]                                    # [B, B']
        Y      = M                                             # target labels

        # ── (A) D-SigLIP: multi-positive BCE ──────────────────────────
        if self.reweigh_positives:
            # Remove duplicate entries from BCE: keep exactly one per cluster
            weights = (1.0 - M_full) + torch.eye(Bp, device=candidate.device)
            weights = weights[:B]                              # [B, B']
        else:
            weights = None

        L_d = F.binary_cross_entropy_with_logits(
            S, Y, weight=weights, reduction="sum"
        ) / B                                                  # eq. 5

        # ── (B) Listwise Margin Regularisation ────────────────────────
        NEG_INF  = -1e4
        pos_mask = (Y > 0.5)                                   # [B, B']
        neg_mask = ~pos_mask

        # log-mean-exp over positives: s^pos_i (eq. §2.3)
        n_pos   = pos_mask.float().sum(dim=1, keepdim=True).clamp(min=1)
        S_pos   = S.masked_fill(neg_mask, NEG_INF)
        s_pos   = torch.logsumexp(S_pos, dim=1, keepdim=True) - torch.log(n_pos)  # [B,1]

        # log-sum-exp over (s_ij - s^pos_i) for negatives only
        S_shift = (S - s_pos).masked_fill(pos_mask, NEG_INF)
        lse_neg = torch.logsumexp(S_shift, dim=1)             # [B,]

        L_margin = F.softplus(lse_neg).mean()                 # eq. 7

        # ── (C) Combined loss ─────────────────────────────────────────
        return L_d + self.lambda_margin * L_margin             # eq. 8


# =====================================================================
# 3. RUNTIME PATCHES
# =====================================================================
from sentence_decoding import main as sd_main
from sentence_decoding.callbacks import TestRetrieval
from sentence_decoding.pl_module import BrainModule
from sentence_decoding.utils import ShuffledSegmentDataset
from neuraltrain.losses.losses import SigLipLoss

# --- 3.1  NCCL CPU all_gather fix -------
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

# --- 3.2  Bypass sentence-BLEU crash ----
def _no_sentence_metrics(self, y_pred, y_true, true_words, sentence_uids, metrics):
    return {}, [], [], []
TestRetrieval._get_sentence_metrics = _no_sentence_metrics

_orig_save = TestRetrieval._save_outputs
def _save_rank0(self, trainer, step_name):
    if trainer.is_global_zero:
        _orig_save(self, trainer, step_name)
TestRetrieval._save_outputs = _save_rank0

# --- 3.3  Inject MDSigLipLoss into BrainModule ----
#     Replaces whatever SigLIP/Clip loss was built from config,
#     preserving temperature and bias initialisations.
_orig_brain_init = BrainModule.__init__

def _brain_init_mdsig(self, *args, **kwargs):
    _orig_brain_init(self, *args, **kwargs)
    old_loss = self.loss
    new_loss = MDSigLipLoss(
        delta             = MDSIG_DELTA,
        lambda_margin     = LAMBDA_MARGIN,
        temperature       = True,
        bias              = True,
        reweigh_positives = True,
    )
    # Copy initialised temperature & bias from the original config-built loss
    with torch.no_grad():
        if hasattr(old_loss, "temperature"):
            new_loss.temperature.copy_(old_loss.temperature)
        if hasattr(old_loss, "bias"):
            new_loss.bias.copy_(old_loss.bias)
    self.loss = new_loss
    if IS_MAIN:
        print(
            f"[MD-SigLIP] Injected. delta={MDSIG_DELTA}, "
            f"lambda_margin={LAMBDA_MARGIN}, "
            f"tau={new_loss.temperature.exp().item():.4f}, "
            f"b={new_loss.bias.item():.4f}",
            flush=True,
        )

BrainModule.__init__ = _brain_init_mdsig

# --- 3.4  Run MDSigLipLoss forward in fp32 (safe under bf16-mixed) ---
_orig_mdsig_fwd = MDSigLipLoss.forward

def _mdsig_fp32(self, estimate, candidate):
    with torch.autocast(device_type="cuda", enabled=False):
        return _orig_mdsig_fwd(self, estimate.float(), candidate.float())

MDSigLipLoss.forward = _mdsig_fp32

# --- 3.5  Shuffling & contiguous distributed sampler ----------------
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

def _slim(collate):
    def fn(batches):
        out = collate(batches)
        for seg in out.segments:
            seg.events      = None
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
            print(
                f"[speed] ep {trainer.current_epoch} step {batch_idx} | "
                f"{self.n * bs / dt:,.0f} windows/s | {dt / self.n:.3f} s/step",
                flush=True,
            )

# --- 3.6  Patch Lightning Trainer (bypasses Pydantic ValidationError) ---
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
        kwargs["default_root_dir"]        = str(RUN_DIR)
        kwargs["num_sanity_val_steps"]    = 0
        kwargs["enable_progress_bar"]     = IS_MAIN
        kwargs["log_every_n_steps"]       = 50
        if not kwargs.get("logger"):
            kwargs["logger"] = CSVLogger(save_dir=str(RUN_DIR), name="csv_logs")
        kwargs["callbacks"] = list(kwargs.get("callbacks") or []) + [Throughput()]
        super().__init__(*args, **kwargs)

pl.Trainer = PatchedTrainer

# =====================================================================
# 4. EXPERIMENT CONFIGURATION
# =====================================================================
from sentence_decoding.grids.libribrain100 import updated_config as _base_cfg

cfg = copy.deepcopy(_base_cfg)
cfg["infra"].update(
    workdir      = None,
    cluster      = None,
    mode         = "force",
    folder       = str(RUN_DIR),
    gpus_per_node = N_GPUS,
)
cfg["use_wandb"]       = False
cfg["cache"]           = str(CACHE_DIR)
cfg["use_transformer"] = True
cfg.pop("reload_checkpoint", None)

d = cfg["data"]
d.update(
    cache           = str(CACHE_DIR),
    data_path       = str(DATA_PATH),
    query           = "subject == 'LibriBrain100/0'",
    start           = 0.0,
    duration        = 3.0,
    batch_size      = BATCH_PER_GPU,
    batch_size_eval = BATCH_EVAL,
    num_workers     = WORKERS_PER_GPU,
)
d["neuro"]["infra"]["folder"]   = str(FEATURE_CACHE)
d["feature"]["infra"]["folder"] = str(FEATURE_CACHE)

cfg["brain_model_config"]["n_subjects"] = N_SUBJECTS
cfg["trainer_config"].update(
    n_epochs          = N_EPOCHS,
    lr                = LR,
    patience          = PATIENCE,
    gradient_clip_val = GRAD_CLIP,
    monitor           = "val_retrieval_acc10_vocab=libribrain50_macro_0",
)

# =====================================================================
# 5. ENTRY POINT
# =====================================================================
if __name__ == "__main__":
    if IS_MAIN:
        print("=" * 80)
        print(
            f"MD-SigLIP (arXiv:2608.16975) | GPUs={N_GPUS} | bf16-mixed\n"
            f"  batch {BATCH_PER_GPU}/GPU  (global {BATCH_PER_GPU * N_GPUS})\n"
            f"  epochs={N_EPOCHS} | lr={LR} | patience={PATIENCE}\n"
            f"  delta={MDSIG_DELTA} | lambda_margin={LAMBDA_MARGIN}\n"
            f"  Repo  : {REPO_ROOT}  (original d'Ascoli only)\n"
            f"  Cache : {CACHE_DIR}\n"
            f"  Run   : {RUN_DIR}"
        )
        print("=" * 80, flush=True)

    exp = sd_main.Experiment(**cfg)

    if IS_MAIN:
        print("--> Loading event manifest...", flush=True)
    events = exp.data.get_events()
    if IS_MAIN:
        print(f"--> {len(events):,} events found.", flush=True)

    loaders = exp.data.get_loaders(events)

    if IS_MAIN:
        print("--> Fitting model...", flush=True)
    exp.fit(loaders["train"], loaders["val"])

    if IS_MAIN:
        print(f"--> Done. Checkpoints in: {RUN_DIR}", flush=True)
