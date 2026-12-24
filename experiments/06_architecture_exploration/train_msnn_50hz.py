#!/usr/bin/env python
"""Train, evaluate, and infer the d'Ascoli + MSNN word classifier on GPU 1."""
from __future__ import annotations
import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path
from typing import Iterable

WORKSPACE = Path(__file__).resolve().parent
for key, value in {
    "CUDA_VISIBLE_DEVICES": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
}.items():
    os.environ[key] = value

REPO_ROOT = Path(str(PNPL_ROOT) + '/dascoli-word-decoding')
DATA_PATH = Path(str(PNPL_ROOT) + '/libribrain_data/deep_track')
POSITION_PATH = Path(str(PNPL_ROOT) + '/pnpl_ashmitaa/neuromag_pos_canonical.pt')
WORD_EMBEDDINGS_PATH = Path(
    str(PNPL_ROOT) + '/pnpl_ashmitaa/t5_large_vocab_embeddings.pt'
)
HOLDOUT_DATA_PATH = WORKSPACE / "data" / "competition_holdout"
OUTPUT_DIR = WORKSPACE / "results" / "dascoli_msnn_ce_60ep"
CHECKPOINT_DIR = OUTPUT_DIR / "checkpoints"
PLOT_DIR = OUTPUT_DIR / "plots"
SUBMISSION_DIR = OUTPUT_DIR / "submissions"
STATS_PATH = OUTPUT_DIR / "train_channel_statistics.pt"

for path in (REPO_ROOT / "neuralset", REPO_ROOT / "neuraltrain", REPO_ROOT):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from pnpl.competition import LibriBrainCompetitionHoldout, load_vocabulary, write_submission
from pnpl.datasets import LibriBrain100Word

from model import BatchSigLipLoss, DascoliMSNNWordClassifier

N_EPOCHS = 60
BATCH_SIZE = 512
EVAL_BATCH_SIZE = 512
NUM_WORKERS = 16
STAT_WINDOWS = 16_384
LEARNING_RATE = 8.0e-4
WEIGHT_DECAY = 1.0e-2
GRAD_CLIP = 1.0
CE_WEIGHT = 1.0
SIGLIP_WEIGHT = 0.4
LABEL_SMOOTHING = 0.05
CLIP_BOUNDARY = 10.0
TMIN = 0.0
TMAX = 1.0
SEED = 20261015
TTA_SHIFTS = (0, -3, 3)
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")


def normalize_word(value: object) -> str:
    return str(value).strip().lower().replace("\u2019", "'")


VOCABULARY = [normalize_word(word) for word in load_vocabulary("primary")]
VOCAB_TO_ID = {word: index for index, word in enumerate(VOCABULARY)}
N_CLASSES = len(VOCABULARY)


class PrimaryWordWindows(Dataset):
    def __init__(self, base: LibriBrain100Word):
        self.base = base
        selected = []
        labels = []
        for index, sample in enumerate(base.samples):
            class_id = VOCAB_TO_ID.get(normalize_word(sample[5]))
            if class_id is not None:
                selected.append(index)
                labels.append(class_id)
        if not selected:
            raise ValueError("The organizer split contains no primary-vocabulary words.")
        self.indices = np.asarray(selected, dtype=np.int64)
        self.labels = np.asarray(labels, dtype=np.int64)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, index: int) -> tuple[torch.Tensor, int]:
        meg, _ = self.base[int(self.indices[index])]
        return meg, int(self.labels[index])


def make_loader(dataset: Dataset, batch_size: int, shuffle: bool = False) -> DataLoader:
    kwargs = {
        "dataset": dataset,
        "batch_size": batch_size,
        "shuffle": shuffle,
        "num_workers": NUM_WORKERS,
        "pin_memory": True,
    }
    if NUM_WORKERS:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 4
    return DataLoader(**kwargs)


def build_split(partition: str) -> tuple[LibriBrain100Word, PrimaryWordWindows]:
    base = LibriBrain100Word(
        data_path=str(DATA_PATH),
        partition=partition,
        subjects="deep",
        corpus="all",
        tmin=TMIN,
        tmax=TMAX,
        standardize=False,
        clipping_boundary=None,
        include_info=False,
        preload_files=False,
        download=False,
    )
    return base, PrimaryWordWindows(base)


def fit_channel_statistics(train: PrimaryWordWindows) -> tuple[torch.Tensor, torch.Tensor]:
    rng = np.random.default_rng(SEED)
    n_samples = min(STAT_WINDOWS, len(train))
    chosen = np.sort(rng.choice(len(train), size=n_samples, replace=False))
    selected = torch.utils.data.Subset(train, chosen.tolist())
    loader = make_loader(selected, batch_size=256)

    total = torch.zeros(306, dtype=torch.float64)
    total_sq = torch.zeros(306, dtype=torch.float64)
    n_values = 0
    start = time.monotonic()
    for meg, _ in loader:
        values = meg.to(torch.float64)
        total += values.sum(dim=(0, 2))
        total_sq += values.square().sum(dim=(0, 2))
        n_values += values.shape[0] * values.shape[2]
    mean = total / n_values
    variance = (total_sq / n_values - mean.square()).clamp_min(1e-30)
    std = variance.sqrt().clamp_min(1e-15)
    mean, std = mean.float(), std.float()

    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "mean": mean,
            "std": std,
            "fit_scope": "only canonical organizer training split, primary-vocabulary word windows",
            "fit_windows": n_samples,
            "population_windows": len(train),
            "seed": SEED,
            "tmin_seconds": TMIN,
            "tmax_seconds": TMAX,
            "samples_per_window": int(train.base.points_per_sample),
            "normalization": "channelwise train-only mean/std; clip to [-10, 10]",
        },
        STATS_PATH,
    )
    print(
        f"[preprocess] fitted channel mean/std on {n_samples:,} train windows "
        f"({n_values:,} channel-time values) in {time.monotonic() - start:.1f}s; "
        f"std range={std.min().item():.3e}..{std.max().item():.3e}",
        flush=True,
    )
    return mean, std


def materialize_split(
    dataset: PrimaryWordWindows,
    mean: torch.Tensor,
    std: torch.Tensor,
    name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    loader = make_loader(dataset, batch_size=EVAL_BATCH_SIZE)
    n_samples = len(dataset)
    n_times = int(dataset.base.points_per_sample)
    windows = torch.empty(
        (n_samples, 306, n_times), device=DEVICE, dtype=torch.float16
    )
    labels = torch.as_tensor(dataset.labels.copy(), device=DEVICE, dtype=torch.long)
    mean_device = mean.to(DEVICE).view(1, 306, 1)
    std_device = std.to(DEVICE).view(1, 306, 1)
    offset = 0
    start = time.monotonic()
    for raw, _ in loader:
        raw = raw.to(DEVICE, dtype=torch.float32, non_blocking=True)
        normalized = ((raw - mean_device) / std_device).clamp(
            -CLIP_BOUNDARY, CLIP_BOUNDARY
        )
        if offset == 0:
            normalized_std = normalized.std().item()
            if not np.isfinite(normalized_std) or not 0.05 < normalized_std < 50.0:
                raise FloatingPointError(
                    f"{name} normalization produced suspicious std={normalized_std:.6g}."
                )
            print(
                f"[normalize] {name} first batch: mean={normalized.mean().item():.4f}, "
                f"std={normalized_std:.4f}",
                flush=True,
            )
        end = offset + len(raw)
        windows[offset:end] = normalized.to(torch.float16)
        offset = end
    if offset != n_samples:
        raise RuntimeError(f"{name} preload returned {offset} of {n_samples} windows.")
    print(
        f"[data] cached {name}: {n_samples:,} x 306 x {n_times} "
        f"in {time.monotonic() - start:.1f}s on {DEVICE}",
        flush=True,
    )
    return windows, labels


def load_candidate_embeddings() -> tuple[torch.Tensor, torch.Tensor]:
    raw = torch.load(WORD_EMBEDDINGS_PATH, map_location="cpu", weights_only=False)
    lookup = {normalize_word(key): value.float() for key, value in raw.items()}
    for key, value in raw.items():
        lookup.setdefault(normalize_word(key).replace("'", ""), value.float())
    vectors = []
    for word in VOCABULARY:
        key = word if word in lookup else word.replace("'", "")
        if key not in lookup:
            raise KeyError(f"No T5 word embedding exists for vocabulary word {word!r}.")
        vector = lookup[key]
        vectors.append(vector / vector.norm().clamp_min(1e-12))
    matrix = torch.stack(vectors).to(DEVICE)
    return matrix, F.normalize(matrix, dim=1)


def validate_channel_positions() -> torch.Tensor:
    positions = torch.load(POSITION_PATH, map_location="cpu", weights_only=False)
    if not isinstance(positions, torch.Tensor):
        raise TypeError(f"Expected tensor channel positions, got {type(positions)!r}.")
    positions = positions.float()
    if positions.ndim != 2 or positions.shape[0] != 306 or positions.shape[1] < 2:
        raise ValueError(f"Expected canonical (306, >=2) channel positions, got {positions.shape}.")
    positions = positions[:, :2].contiguous()
    if not torch.isfinite(positions).all():
        raise ValueError("Canonical channel positions contain non-finite values.")
    return positions.to(DEVICE)


def balanced_topk(
    probabilities: torch.Tensor, labels: torch.Tensor, k: int
) -> tuple[float, torch.Tensor]:
    topk = probabilities.topk(min(k, probabilities.shape[1]), dim=1).indices
    hits = topk.eq(labels[:, None]).any(dim=1)
    per_class = torch.full(
        (N_CLASSES,), float("nan"), dtype=torch.float32, device=probabilities.device
    )
    present = []
    for class_id in range(N_CLASSES):
        mask = labels.eq(class_id)
        if mask.any():
            per_class[class_id] = hits[mask].float().mean()
            present.append(per_class[class_id])
    score = float(torch.stack(present).mean().item()) if present else float("nan")
    return score, per_class


def predict_windows(
    model: torch.nn.Module,
    windows: torch.Tensor,
    candidate_norm: torch.Tensor,
    positions: torch.Tensor,
    shifts: Iterable[int] = (0,),
) -> tuple[torch.Tensor, torch.Tensor]:
    logits_all = []
    embedding_probs_all = []
    subject_ids = torch.zeros(EVAL_BATCH_SIZE, dtype=torch.long, device=DEVICE)
    with torch.inference_mode():
        for shift in shifts:
            logits_chunks = []
            embedding_chunks = []
            for start in range(0, len(windows), EVAL_BATCH_SIZE):
                raw = windows[start : start + EVAL_BATCH_SIZE].float()
                batch_size = len(raw)
                x = torch.roll(raw, shifts=shift, dims=2) if shift else raw
                subjects = subject_ids[:batch_size]
                channel_positions = positions.unsqueeze(0).expand(batch_size, -1, -1)
                with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                    embedding, logits = model(x, subjects, channel_positions)
                embedding_probs = F.softmax(
                    F.normalize(embedding.float(), dim=1) @ candidate_norm.T * 10.0,
                    dim=1,
                )
                logits_chunks.append(logits.float())
                embedding_chunks.append(embedding_probs)
            logits_all.append(torch.cat(logits_chunks))
            embedding_probs_all.append(torch.cat(embedding_chunks))
    return torch.stack(logits_all).mean(0), torch.stack(embedding_probs_all).mean(0)


def predict_epoch(
    model: torch.nn.Module,
    windows: torch.Tensor,
    labels: torch.Tensor,
    candidate_embeddings: torch.Tensor,
    positions: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    losses = []
    logits_chunks = []
    with torch.inference_mode():
        for start in range(0, len(windows), EVAL_BATCH_SIZE):
            x = windows[start : start + EVAL_BATCH_SIZE].float()
            y = labels[start : start + EVAL_BATCH_SIZE]
            b = len(x)
            subjects = torch.zeros(b, dtype=torch.long, device=DEVICE)
            channel_positions = positions.unsqueeze(0).expand(b, -1, -1)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                embedding, logits = model(x, subjects, channel_positions)
            loss_ce = F.cross_entropy(logits.float(), y, label_smoothing=LABEL_SMOOTHING)
            loss_siglip = BatchSigLipLoss.forward(
                model.siglip_loss, embedding, candidate_embeddings[y], y
            )
            losses.append((loss_ce + SIGLIP_WEIGHT * loss_siglip).detach())
            logits_chunks.append(logits.float())
    logits = torch.cat(logits_chunks)
    probabilities = F.softmax(logits, dim=1)
    bacc1, _ = balanced_topk(probabilities, labels, 1)
    bacc10, _ = balanced_topk(probabilities, labels, 10)
    return {
        "loss": float(torch.stack(losses).mean().item()),
        "bacc1": bacc1,
        "bacc10": bacc10,
        "logits": logits,
    }


def calibrate(
    logits: torch.Tensor,
    embedding_probs: torch.Tensor,
    labels: torch.Tensor,
    log_priors: torch.Tensor,
) -> tuple[float, float, float]:
    best_score = -1.0
    best_tau, best_alpha = 0.0, 1.0
    for tau in np.linspace(0.0, 1.5, 16):
        class_probs = F.softmax(logits - float(tau) * log_priors[None, :], dim=1)
        for alpha in np.linspace(1.0, 0.0, 5):
            probabilities = float(alpha) * class_probs + (1.0 - float(alpha)) * embedding_probs
            score, _ = balanced_topk(probabilities, labels, 10)
            if score > best_score:
                best_score = score
                best_tau, best_alpha = float(tau), float(alpha)
    return best_tau, best_alpha, best_score


def apply_calibration(
    logits: torch.Tensor,
    embedding_probs: torch.Tensor,
    log_priors: torch.Tensor,
    tau: float,
    alpha: float,
) -> torch.Tensor:
    class_probs = F.softmax(logits - tau * log_priors[None, :], dim=1)
    return alpha * class_probs + (1.0 - alpha) * embedding_probs


def per_word_report(
    probabilities: torch.Tensor, labels: torch.Tensor, split_name: str
) -> pd.DataFrame:
    score1, per_word1 = balanced_topk(probabilities, labels, 1)
    score10, per_word10 = balanced_topk(probabilities, labels, 10)
    predicted = probabilities.argmax(dim=1)
    rows = []
    for class_id, word in enumerate(VOCABULARY):
        mask = labels.eq(class_id)
        support = int(mask.sum().item())
        tp = int((predicted[mask] == class_id).sum().item()) if support else 0
        predicted_count = int(predicted.eq(class_id).sum().item())
        f1 = (
            2.0 * tp / (support + predicted_count)
            if support + predicted_count
            else 0.0
        )
        rows.append(
            {
                "word": word,
                f"{split_name}_support": support,
                f"{split_name}_top1_accuracy": (
                    float(per_word1[class_id].item()) if support else np.nan
                ),
                f"{split_name}_top10_accuracy": (
                    float(per_word10[class_id].item()) if support else np.nan
                ),
                f"{split_name}_top1_f1": f1,
            }
        )
    return pd.DataFrame(rows), score1, score10


def make_plots(
    history: list[dict[str, float]],
    validation_report: pd.DataFrame,
    validation_top10_counts: np.ndarray,
    holdout_top10_counts: np.ndarray,
    test_summary: dict[str, float],
) -> None:
    PLOT_DIR.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(frame["epoch"], frame["train_loss"], label="Train")
    ax.plot(frame["epoch"], frame["val_loss"], label="Validation")
    ax.set(
        xlabel="Epoch",
        ylabel="Loss",
        title="Training and validation loss (CE + 0.4 × SigLIP)",
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "training_validation_loss.png", dpi=180)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.plot(frame["epoch"], frame["val_bacc10"], marker="o", label="Validation BAcc@10")
    ax.axhline(
        min(10, N_CLASSES) / N_CLASSES,
        color="#aa4337",
        linestyle="--",
        label="Uniform-ranking baseline",
    )
    ax.set(
        xlabel="Epoch",
        ylabel="Balanced Top-10 accuracy",
        title="Organizer validation BAcc@10",
        ylim=(0, 1),
    )
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "validation_bacc10_curve.png", dpi=180)
    plt.close(fig)

    words = validation_report["word"].tolist()
    x = np.arange(len(words))
    top1 = validation_report["validation_top1_accuracy"].fillna(0).to_numpy()
    top10 = validation_report["validation_top10_accuracy"].fillna(0).to_numpy()
    support = validation_report["validation_support"].to_numpy(dtype=int)
    fig, ax = plt.subplots(figsize=(20, 7))
    width = 0.39
    ax.bar(x - width / 2, top1, width, label="Top-1 accuracy", color="#3977a8")
    ax.bar(x + width / 2, top10, width, label="Top-10 accuracy", color="#e78a36")
    ax.set_xticks(
        x, [f"{word}\n(n={count})" for word, count in zip(words, support)], rotation=90
    )
    ax.set(
        xlabel="Ground-truth word (validation support)",
        ylabel="Per-word accuracy",
        title=(
            f"Organizer validation per-word accuracy — "
            f"balanced Top-1={test_summary['validation_bacc1']:.3f}, "
            f"Top-10={test_summary['validation_bacc10']:.3f}"
        ),
        ylim=(0, 1.05),
    )
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "validation_accuracy_per_word.png", dpi=200)
    plt.close(fig)

    validation_occupancy = pd.DataFrame(
        {
            "word": words,
            "validation_top10_slots": validation_top10_counts,
            "validation_top10_slot_share": validation_top10_counts
            / validation_top10_counts.sum(),
        }
    )
    validation_occupancy.to_csv(
        OUTPUT_DIR / "validation_top10_occupancy.csv", index=False
    )
    fig, ax = plt.subplots(figsize=(19, 6))
    ax.bar(words, validation_top10_counts, color="#3977a8")
    ax.axhline(
        validation_top10_counts.sum() / len(words),
        color="#aa4337",
        linestyle="--",
        label="Uniform allocation",
    )
    ax.set(
        xlabel="Predicted word",
        ylabel="Number of validation Top-10 slots",
        title="Validation Top-10 slot occupancy by predicted word",
    )
    ax.tick_params(axis="x", rotation=90)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "validation_top10_occupancy_by_word.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(19, 6))
    ax.bar(words, holdout_top10_counts, color="#558b75")
    ax.axhline(960 * 10 / len(words), color="#aa4337", linestyle="--", label="Uniform allocation")
    ax.set(
        xlabel="Predicted word",
        ylabel="Number of holdout Top-10 slots",
        title="Holdout Top-10 slot occupancy by word label",
    )
    ax.tick_params(axis="x", rotation=90)
    ax.grid(axis="y", alpha=0.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOT_DIR / "holdout_top10_occupancy_by_word.png", dpi=200)
    plt.close(fig)
    (PLOT_DIR / "training_validation_curves.png").unlink(missing_ok=True)


def atomic_torch_save(payload: dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    temporary.replace(path)


def prepare_output_dirs() -> None:
    for path in (OUTPUT_DIR, CHECKPOINT_DIR, PLOT_DIR, SUBMISSION_DIR, HOLDOUT_DATA_PATH):
        path.mkdir(parents=True, exist_ok=True)


def train_and_run(smoke_test: bool = False) -> None:
    if DEVICE.type != "cuda":
        raise RuntimeError("This run must use physical GPU 1; CUDA is unavailable.")
    torch.cuda.set_device(0)
    torch.backends.cudnn.benchmark = True
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.set_float32_matmul_precision("high")
    torch.manual_seed(SEED)
    np.random.seed(SEED)
    random.seed(SEED)
    torch.cuda.manual_seed_all(SEED)
    prepare_output_dirs()

    print(
        f"GPU visible as cuda:0: {torch.cuda.get_device_name(0)} "
        "(physical GPU 1; CUDA_VISIBLE_DEVICES=1)",
        flush=True,
    )
    print(
        "Organizer splits: LibriBrain100 manifest partitions; deep subject; all corpora; "
        "one-second windows at 250 Hz.",
        flush=True,
    )
    started = time.monotonic()
    base_splits: dict[str, LibriBrain100Word] = {}
    word_splits: dict[str, PrimaryWordWindows] = {}
    for split in ("train", "validation", "test"):
        base_splits[split], word_splits[split] = build_split(split)
        dataset = word_splits[split]
        labels = dataset.labels
        counts = np.bincount(labels, minlength=N_CLASSES)
        corpora = sorted({run_key[2] for run_key in dataset.base.run_keys})
        print(
            f"[split] {split}: {len(dataset):,} primary-word examples, "
            f"{(counts > 0).sum()}/{N_CLASSES} classes; "
            f"{len(dataset.base.run_keys)} organizer recordings; corpora={corpora}",
            flush=True,
        )
        if not np.all(counts > 0) and split == "train":
            missing = [VOCABULARY[i] for i, count in enumerate(counts) if count == 0]
            raise ValueError(f"Training split lacks primary vocabulary classes: {missing}")

    mean, std = fit_channel_statistics(word_splits["train"])
    windows: dict[str, torch.Tensor] = {}
    labels: dict[str, torch.Tensor] = {}
    for split in ("train", "validation", "test"):
        windows[split], labels[split] = materialize_split(
            word_splits[split], mean, std, split
        )
    del base_splits, word_splits
    torch.cuda.empty_cache()
    free_gb, total_gb = torch.cuda.mem_get_info()
    print(
        f"[gpu-cache] {free_gb / 2**30:.1f} GiB free / {total_gb / 2**30:.1f} GiB "
        "after staging all labeled splits.",
        flush=True,
    )

    candidates, candidate_norm = load_candidate_embeddings()
    channel_positions = validate_channel_positions()
    n_samples = windows["train"].shape[2]
    model = DascoliMSNNWordClassifier(
        n_channels=306,
        n_classes=N_CLASSES,
        embedding_dim=candidates.shape[1],
        n_samples=n_samples,
    ).to(DEVICE)
    model.siglip_loss = BatchSigLipLoss().to(DEVICE)
    model.train()
    with torch.inference_mode(), torch.autocast(
        device_type="cuda", dtype=torch.bfloat16
    ):
        probe_size = min(8, len(windows["train"]))
        probe_subjects = torch.zeros(probe_size, dtype=torch.long, device=DEVICE)
        probe_positions = channel_positions.unsqueeze(0).expand(probe_size, -1, -1)
        probe_embedding, probe_logits = model(
            windows["train"][:probe_size].float(), probe_subjects, probe_positions
        )
    if probe_embedding.shape != (probe_size, candidates.shape[1]):
        raise RuntimeError(f"Unexpected embedding output shape {probe_embedding.shape}.")
    if probe_logits.shape != (probe_size, N_CLASSES):
        raise RuntimeError(f"Unexpected classifier output shape {probe_logits.shape}.")
    print(
        f"[model] smoke forward passed: embeddings={tuple(probe_embedding.shape)}, "
        f"class_logits={tuple(probe_logits.shape)}",
        flush=True,
    )
    del probe_embedding, probe_logits

    train_counts = torch.bincount(labels["train"], minlength=N_CLASSES).float()
    log_priors = torch.log(train_counts / train_counts.sum()).to(DEVICE)
    weights_by_class = train_counts.clamp_min(1).rsqrt()
    sample_weights = weights_by_class[labels["train"]]
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    steps_per_epoch = int(np.ceil(len(windows["train"]) / BATCH_SIZE))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=N_EPOCHS * steps_per_epoch,
        eta_min=1e-5,
    )
    generator = torch.Generator(device=DEVICE).manual_seed(SEED)
    history: list[dict[str, float]] = []
    best_score = -1.0
    best_epoch = -1
    epoch_times: list[float] = []
    chance_streak = 0

    run_config = {
        "epochs": N_EPOCHS,
        "batch_size": BATCH_SIZE,
        "eval_batch_size": EVAL_BATCH_SIZE,
        "num_workers": NUM_WORKERS,
        "learning_rate": LEARNING_RATE,
        "weight_decay": WEIGHT_DECAY,
        "scheduler": "CosineAnnealingLR(T_max=60 epochs, eta_min=1e-5)",
        "mixed_precision": "bfloat16 autocast",
        "gradient_clip_norm": GRAD_CLIP,
        "ce_weight": CE_WEIGHT,
        "siglip_weight": SIGLIP_WEIGHT,
        "label_smoothing": LABEL_SMOOTHING,
        "tmin_seconds": TMIN,
        "tmax_seconds": TMAX,
        "sfreq_hz": 250,
        "clip_boundary": CLIP_BOUNDARY,
        "statistics_path": str(STATS_PATH),
        "statistics_fit_scope": "organizer train partition only",
        "splits": "LibriBrain100 official manifest; subject 0; all corpora",
        "mha_heads": 4,
        "mha_embedding_dim": 64,
        "mha_branch_weight": 0.1,
        "geometry_branch_weight": 0.1,
        "max_epochs": N_EPOCHS,
        "best_checkpoint_selection": "unaugmented organizer-validation balanced Top-10",
    }
    with (OUTPUT_DIR / "run_config.json").open("w", encoding="utf-8") as handle:
        json.dump(run_config, handle, indent=2)

    csv_path = OUTPUT_DIR / "epoch_metrics.csv"
    print(
        f"[train] starting {N_EPOCHS} epochs; {len(windows['train']):,} train "
        f"windows, {steps_per_epoch} steps/epoch; GPU-cache={windows['train'].numel() * 2 / 2**30:.1f} GiB.",
        flush=True,
    )
    for epoch in range(N_EPOCHS):
        epoch_started = time.monotonic()
        model.train()
        order = torch.multinomial(
            sample_weights,
            num_samples=len(sample_weights),
            replacement=True,
            generator=generator,
        )
        total_loss = 0.0
        total_ce = 0.0
        total_siglip = 0.0
        processed = 0
        for batch_start in range(0, len(order), BATCH_SIZE):
            batch_indices = order[batch_start : batch_start + BATCH_SIZE]
            x = windows["train"][batch_indices].float()
            y = labels["train"][batch_indices]

            noise_scale = x.std(dim=2, keepdim=True).clamp_min(1e-4)
            x = x + torch.randn_like(x) * noise_scale * 0.05
            shifts = torch.randint(-3, 4, (len(x),), device=DEVICE)
            time_indices = (
                torch.arange(x.shape[2], device=DEVICE)[None, :]
                + shifts[:, None]
            ).remainder(x.shape[2])
            x = x.gather(2, time_indices[:, None, :].expand(-1, x.shape[1], -1))
            channel_keep = (
                torch.rand(len(x), x.shape[1], 1, device=DEVICE) > 0.08
            )
            x = x * channel_keep

            subjects = torch.zeros(len(x), dtype=torch.long, device=DEVICE)
            positions = channel_positions.unsqueeze(0).expand(len(x), -1, -1)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                embedding, logits = model(x, subjects, positions)
            ce_loss = F.cross_entropy(
                logits.float(), y, label_smoothing=LABEL_SMOOTHING
            )
            siglip_loss = model.siglip_loss(embedding, candidates[y], y)
            loss = CE_WEIGHT * ce_loss + SIGLIP_WEIGHT * siglip_loss
            if not torch.isfinite(loss):
                raise FloatingPointError(
                    f"Non-finite loss at epoch {epoch + 1}, step "
                    f"{batch_start // BATCH_SIZE + 1} "
                    f"(CE={ce_loss.item()}, SigLIP={siglip_loss.item()}, "
                    f"LR={optimizer.param_groups[0]['lr']})."
                )
            loss.backward()
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            if not torch.isfinite(grad_norm):
                raise FloatingPointError(
                    f"Non-finite gradient norm at epoch {epoch + 1}, step "
                    f"{batch_start // BATCH_SIZE + 1}."
                )
            optimizer.step()
            scheduler.step()
            count = len(x)
            total_loss += loss.detach().item() * count
            total_ce += ce_loss.detach().item() * count
            total_siglip += siglip_loss.detach().item() * count
            processed += count

        train_loss = total_loss / processed
        train_ce = total_ce / processed
        train_siglip = total_siglip / processed
        validation = predict_epoch(
            model,
            windows["validation"],
            labels["validation"],
            candidates,
            channel_positions,
        )
        epoch_seconds = time.monotonic() - epoch_started
        epoch_times.append(epoch_seconds)
        mean_epoch = float(np.mean(epoch_times))
        eta_minutes = mean_epoch * (N_EPOCHS - epoch - 1) / 60.0
        metrics = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_ce_loss": train_ce,
            "train_siglip_loss": train_siglip,
            "val_loss": validation["loss"],
            "val_bacc1": validation["bacc1"],
            "val_bacc10": validation["bacc10"],
            "learning_rate": scheduler.get_last_lr()[0],
            "epoch_seconds": epoch_seconds,
            "estimated_remaining_minutes": eta_minutes,
        }
        history.append(metrics)
        pd.DataFrame(history).to_csv(csv_path, index=False)
        model_state = {key: value.detach().cpu() for key, value in model.state_dict().items()}
        checkpoint = {
            "model_state": model_state,
            "epoch": epoch + 1,
            "best_validation_bacc10": max(best_score, validation["bacc10"]),
            "run_config": run_config,
            "vocabulary": VOCABULARY,
            "class_counts": train_counts.detach().cpu(),
            "channel_mean": mean,
            "channel_std": std,
            "siglip_log_scale": model.siglip_loss.log_scale.detach().cpu(),
            "siglip_bias": model.siglip_loss.bias.detach().cpu(),
        }
        atomic_torch_save(checkpoint, CHECKPOINT_DIR / "last.pt")
        improved = validation["bacc10"] > best_score
        if improved:
            best_score = validation["bacc10"]
            best_epoch = epoch + 1
            checkpoint["best_validation_bacc10"] = best_score
            atomic_torch_save(checkpoint, CHECKPOINT_DIR / "best.pt")
        print(
            f"[epoch {epoch + 1:02d}/{N_EPOCHS}] "
            f"train={train_loss:.4f} (CE={train_ce:.4f}, SigLIP={train_siglip:.4f}) "
            f"val={validation['loss']:.4f} BAcc@1={validation['bacc1']:.4f} "
            f"BAcc@10={validation['bacc10']:.4f} "
            f"time={epoch_seconds / 60:.2f}m ETA={eta_minutes:.1f}m"
            + (" [best]" if improved else ""),
            flush=True,
        )
        chance_top1 = 1.0 / N_CLASSES
        chance_top10 = min(10, N_CLASSES) / N_CLASSES
        if (
            validation["bacc1"] <= chance_top1 + 0.0025
            and validation["bacc10"] <= chance_top10 + 0.0025
            and train_ce >= float(np.log(N_CLASSES)) - 0.25
        ):
            chance_streak += 1
        else:
            chance_streak = 0
        if chance_streak >= 5:
            raise RuntimeError(
                "Training failed its learning sanity check: balanced Top-1/Top-10 "
                f"remained at chance for {chance_streak} consecutive epochs "
                f"(Top-1={validation['bacc1']:.4f}, "
                f"Top-10={validation['bacc10']:.4f}, train CE={train_ce:.4f})."
            )
        del model_state, checkpoint

    best_checkpoint_path = CHECKPOINT_DIR / "best.pt"
    if best_epoch < 0 or not best_checkpoint_path.exists():
        raise RuntimeError("Training ended without a valid best checkpoint.")
    best = torch.load(best_checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(best["model_state"], strict=True)
    model.siglip_loss.log_scale.data.copy_(best["siglip_log_scale"].to(DEVICE))
    model.siglip_loss.bias.data.copy_(best["siglip_bias"].to(DEVICE))
    model.eval()
    print(
        f"[best] epoch {best_epoch}; organizer validation BAcc@10={best_score:.4f}",
        flush=True,
    )

    val_logits, val_embedding_probs = predict_windows(
        model,
        windows["validation"],
        candidate_norm,
        channel_positions,
        TTA_SHIFTS,
    )
    tau, alpha, calibrated_val_bacc10 = calibrate(
        val_logits, val_embedding_probs, labels["validation"], log_priors
    )
    val_probs = apply_calibration(
        val_logits, val_embedding_probs, log_priors, tau, alpha
    )
    validation_report, val_bacc1, val_bacc10 = per_word_report(
        val_probs, labels["validation"], "validation"
    )
    validation_report.to_csv(OUTPUT_DIR / "validation_per_word_accuracy.csv", index=False)
    validation_top10 = torch.topk(val_probs, k=min(10, N_CLASSES), dim=1).indices
    validation_top10_counts = np.bincount(
        validation_top10.cpu().numpy().reshape(-1), minlength=N_CLASSES
    )
    expected_validation_slots = len(labels["validation"]) * min(10, N_CLASSES)
    if int(validation_top10_counts.sum()) != expected_validation_slots:
        raise RuntimeError(
            f"Validation Top-10 slot count was {validation_top10_counts.sum()}, "
            f"expected {expected_validation_slots}."
        )
    del val_logits, val_embedding_probs, validation_top10

    test_logits, test_embedding_probs = predict_windows(
        model, windows["test"], candidate_norm, channel_positions, TTA_SHIFTS
    )
    test_probs = apply_calibration(
        test_logits, test_embedding_probs, log_priors, tau, alpha
    )
    test_report, test_bacc1, test_bacc10 = per_word_report(
        test_probs, labels["test"], "test"
    )
    test_report.to_csv(OUTPUT_DIR / "test_per_word_accuracy.csv", index=False)
    test_summary = {
        "best_epoch": best_epoch,
        "best_validation_bacc10_before_tta": best_score,
        "validation_bacc1_after_calibration": val_bacc1,
        "validation_bacc10_after_calibration": val_bacc10,
        "calibration_validation_bacc10": calibrated_val_bacc10,
        "test_bacc1": test_bacc1,
        "test_bacc10": test_bacc10,
        "tau": tau,
        "alpha": alpha,
        "validation_examples": int(len(labels["validation"])),
        "test_examples": int(len(labels["test"])),
        "test_macro_f1": float(test_report["test_top1_f1"].mean()),
        "training_epochs": len(history),
    }
    del test_logits, test_embedding_probs, test_probs
    with (OUTPUT_DIR / "evaluation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(test_summary, handle, indent=2)
    print(
        f"[calibration] tau={tau:.2f}, alpha={alpha:.2f}; "
        f"validation BAcc@1={val_bacc1:.4f}, BAcc@10={val_bacc10:.4f}",
        flush=True,
    )
    print(
        f"[test] organizer test: n={len(labels['test']):,}; "
        f"BAcc@1={test_bacc1:.4f}, BAcc@10={test_bacc10:.4f}, "
        f"macro-F1={test_summary['test_macro_f1']:.4f}",
        flush=True,
    )

    print("[holdout] loading organizer-provided deep-track holdout.", flush=True)
    holdout = LibriBrainCompetitionHoldout(
        track="deep",
        sources=("sentence", "word"),
        data_path=str(HOLDOUT_DATA_PATH),
        download=True,
    )
    if len(holdout) != 960 or len(holdout.indices) != 960:
        raise ValueError(f"Expected 960 canonical holdout rows, found {len(holdout)}.")
    if getattr(holdout, "_window_samples", None) != n_samples:
        raise ValueError(
            f"Holdout has {getattr(holdout, '_window_samples', None)} samples; "
            f"training uses {n_samples}."
        )
    holdout_probs: list[torch.Tensor] = []
    holdout_mean: torch.Tensor | None = None
    with torch.inference_mode():
        for raw_array, _metadata in holdout.iter_windows(batch_size=EVAL_BATCH_SIZE):
            raw = torch.from_numpy(raw_array).to(DEVICE, dtype=torch.float32)
            normalized = (
                (raw - mean.to(DEVICE).view(1, 306, 1))
                / std.to(DEVICE).view(1, 306, 1)
            ).clamp(-CLIP_BOUNDARY, CLIP_BOUNDARY)
            if holdout_mean is None:
                normalized_std = normalized.std().item()
                if not np.isfinite(normalized_std) or not 0.05 < normalized_std < 50.0:
                    raise FloatingPointError(
                        "Holdout normalization produced suspicious "
                        f"std={normalized_std:.6g}; refusing to create a submission."
                    )
                holdout_mean = normalized.mean().detach().cpu()
                print(
                    f"[holdout] first normalized batch: shape={tuple(normalized.shape)}, "
                    f"mean={normalized.mean().item():.4f}, std={normalized_std:.4f}",
                    flush=True,
                )
            logits, embedding_probs = predict_windows(
                model, normalized.to(torch.float16), candidate_norm, channel_positions, TTA_SHIFTS
            )
            probabilities = apply_calibration(
                logits, embedding_probs, log_priors, tau, alpha
            )
            holdout_probs.append(probabilities.cpu())
    holdout_matrix = torch.cat(holdout_probs).numpy()
    if holdout_matrix.shape != (960, N_CLASSES):
        raise ValueError(f"Holdout probabilities have unexpected shape {holdout_matrix.shape}.")
    if not np.isfinite(holdout_matrix).all() or (holdout_matrix < 0).any():
        raise FloatingPointError("Holdout probabilities are non-finite or negative.")
    row_sums = holdout_matrix.sum(axis=1)
    if not np.allclose(row_sums, 1.0, atol=1e-5):
        raise ValueError(f"Holdout probability rows do not sum to one: {row_sums[:5]}.")

    submission_path = SUBMISSION_DIR / "holdout_deep_960x51.csv"
    write_submission(
        path=submission_path,
        indices=holdout.indices,
        primary_probs=holdout_matrix,
        primary_vocab=VOCABULARY,
        normalize=True,
    )
    top10 = np.argsort(-holdout_matrix, axis=1, kind="stable")[:, :10]
    top10_counts = np.bincount(top10.reshape(-1), minlength=N_CLASSES)
    if int(top10_counts.sum()) != 9600:
        raise RuntimeError(f"Top-10 occupancy total was {top10_counts.sum()}, expected 9,600.")
    pd.DataFrame(
        {
            "word": VOCABULARY,
            "holdout_top10_slots": top10_counts,
            "holdout_top10_slot_share": top10_counts / 9600.0,
        }
    ).to_csv(OUTPUT_DIR / "holdout_top10_occupancy.csv", index=False)

    make_plots(
        history,
        validation_report,
        validation_top10_counts,
        top10_counts,
        {
            "validation_bacc1": val_bacc1,
            "validation_bacc10": val_bacc10,
        },
    )
    elapsed_minutes = (time.monotonic() - started) / 60.0
    test_summary["elapsed_minutes_including_preprocessing_and_inference"] = elapsed_minutes
    with (OUTPUT_DIR / "evaluation_summary.json").open("w", encoding="utf-8") as handle:
        json.dump(test_summary, handle, indent=2)
    print(f"[done] elapsed={elapsed_minutes:.1f} minutes", flush=True)
    print(f"[done] best checkpoint: {CHECKPOINT_DIR / 'best.pt'}", flush=True)
    print(f"[done] last checkpoint: {CHECKPOINT_DIR / 'last.pt'}", flush=True)
    print(f"[done] submission: {submission_path}", flush=True)
    print(f"[done] plots: {PLOT_DIR}", flush=True)


def regenerate_validation_plots() -> None:
    if DEVICE.type != "cuda":
        raise RuntimeError("Validation plot generation requires physical GPU 1.")
    torch.cuda.set_device(0)
    metrics_path = OUTPUT_DIR / "epoch_metrics.csv"
    summary_path = OUTPUT_DIR / "evaluation_summary.json"
    holdout_counts_path = OUTPUT_DIR / "holdout_top10_occupancy.csv"
    for path in (STATS_PATH, CHECKPOINT_DIR / "best.pt", metrics_path, summary_path, holdout_counts_path):
        if not path.exists():
            raise FileNotFoundError(f"Required completed-run artifact is missing: {path}")

    stats = torch.load(STATS_PATH, map_location="cpu", weights_only=False)
    validation_base, validation_dataset = build_split("validation")
    del validation_base
    validation_windows, validation_labels = materialize_split(
        validation_dataset, stats["mean"], stats["std"], "validation plot refresh"
    )
    candidates, candidate_norm = load_candidate_embeddings()
    channel_positions = validate_channel_positions()
    checkpoint = torch.load(
        CHECKPOINT_DIR / "best.pt", map_location="cpu", weights_only=False
    )
    model = DascoliMSNNWordClassifier(
        n_channels=306,
        n_classes=N_CLASSES,
        embedding_dim=candidates.shape[1],
        n_samples=validation_windows.shape[2],
    ).to(DEVICE)
    model.siglip_loss = BatchSigLipLoss().to(DEVICE)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.siglip_loss.log_scale.data.copy_(checkpoint["siglip_log_scale"].to(DEVICE))
    model.siglip_loss.bias.data.copy_(checkpoint["siglip_bias"].to(DEVICE))
    model.eval()

    with summary_path.open(encoding="utf-8") as handle:
        summary = json.load(handle)
    class_counts = checkpoint["class_counts"].to(DEVICE)
    log_priors = torch.log(class_counts / class_counts.sum())
    logits, embedding_probs = predict_windows(
        model, validation_windows, candidate_norm, channel_positions, TTA_SHIFTS
    )
    probabilities = apply_calibration(
        logits,
        embedding_probs,
        log_priors,
        float(summary["tau"]),
        float(summary["alpha"]),
    )
    validation_report, val_bacc1, val_bacc10 = per_word_report(
        probabilities, validation_labels, "validation"
    )
    validation_report.to_csv(OUTPUT_DIR / "validation_per_word_accuracy.csv", index=False)
    top10 = torch.topk(probabilities, k=min(10, N_CLASSES), dim=1).indices
    validation_top10_counts = np.bincount(
        top10.cpu().numpy().reshape(-1), minlength=N_CLASSES
    )
    expected_slots = len(validation_labels) * min(10, N_CLASSES)
    if int(validation_top10_counts.sum()) != expected_slots:
        raise RuntimeError(
            f"Validation Top-10 occupancy sum {validation_top10_counts.sum()} "
            f"does not match {expected_slots} slots."
        )
    holdout_top10_counts = pd.read_csv(holdout_counts_path)[
        "holdout_top10_slots"
    ].to_numpy(dtype=np.int64)
    if int(holdout_top10_counts.sum()) != 960 * min(10, N_CLASSES):
        raise RuntimeError("Saved holdout Top-10 occupancy has an unexpected total.")

    history = pd.read_csv(metrics_path).to_dict(orient="records")
    summary["validation_bacc1_after_calibration"] = val_bacc1
    summary["validation_bacc10_after_calibration"] = val_bacc10
    summary["validation_bacc1"] = val_bacc1
    summary["validation_bacc10"] = val_bacc10
    make_plots(
        history,
        validation_report,
        validation_top10_counts,
        holdout_top10_counts,
        summary,
    )
    with summary_path.open("w", encoding="utf-8") as handle:
        json.dump(summary, handle, indent=2)
    print(
        f"[plots] refreshed from best checkpoint; validation BAcc@10={val_bacc10:.4f}; "
        f"saved loss, BAcc@10, per-word accuracy, and Top-10 occupancy plots to {PLOT_DIR}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Validate the classifier and optimizer on a synthetic batch; do not train.",
    )
    parser.add_argument(
        "--plots-only",
        action="store_true",
        help="Recompute validation plots from the completed best checkpoint.",
    )
    args = parser.parse_args()
    if args.smoke_test:
        if DEVICE.type != "cuda":
            raise RuntimeError("The smoke test requires GPU 1.")
        torch.cuda.set_device(0)
        candidates, _ = load_candidate_embeddings()
        positions = validate_channel_positions()
        model = DascoliMSNNWordClassifier(
            n_channels=306,
            n_classes=N_CLASSES,
            embedding_dim=candidates.shape[1],
            n_samples=250,
        ).to(DEVICE)
        model.siglip_loss = BatchSigLipLoss().to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
        x = torch.randn(4, 306, 250, device=DEVICE)
        y = torch.tensor([0, 1, 0, 2], device=DEVICE)
        subject_ids = torch.zeros(4, dtype=torch.long, device=DEVICE)
        channel_positions = positions.unsqueeze(0).expand(4, -1, -1)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            embedding, logits = model(x, subject_ids, channel_positions)
        loss = F.cross_entropy(logits.float(), y) + 0.4 * model.siglip_loss(
            embedding, candidates[y], y
        )
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Smoke-test loss is non-finite: {loss.item()}")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
        optimizer.step()
        print(
            f"Smoke test passed on {torch.cuda.get_device_name(0)}: "
            f"loss={loss.item():.4f}, logits={tuple(logits.shape)}, "
            f"embedding={tuple(embedding.shape)}",
            flush=True,
        )
        return
    if args.plots_only:
        regenerate_validation_plots()
        return
    train_and_run()


if __name__ == "__main__":
    main()
