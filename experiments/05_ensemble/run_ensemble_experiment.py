#!/usr/bin/env python
import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
import os, sys, re, types, warnings
import pandas as pd
import numpy as np

warnings.filterwarnings("ignore")
for p in [
    str(PNPL_ROOT) + '/dascoli-word-decoding',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuralset',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuraltrain'
]:
    if p not in sys.path: sys.path.insert(0, p)

from pnpl.competition import LibriBrainCompetitionHoldout, write_submission
from sentence_decoding.grids.libribrain100 import LIBRIBRAIN100_50_WORD_VOCABULARY

VOCAB = LIBRIBRAIN100_50_WORD_VOCABULARY
vocab_idx = {w: i for i, w in enumerate(VOCAB)}
def norm_w(w): return str(w).strip().lower().replace("\u2019", "'").replace("'", "'")

holdout = LibriBrainCompetitionHoldout(track="deep")
meta = pd.DataFrame(holdout.metadata)

# Paths to models
PATH_CONF_FINAL = str(PNPL_ROOT) + '/pnpl_forward/ce5.csv'
PATH_67_FINAL   = str(PNPL_ROOT) + '/submission_0.67.csv'

PATH_CONF_CALIB = str(PNPL_ROOT) + '/pnpl_forward/submission_conformer_065_calibrated.csv'
PATH_DASC_CALIB = str(PNPL_ROOT) + '/pnpl_forward/submission_dascoli_ce_calibrated.csv'
SHERLOCK_PATH   = str(PNPL_ROOT) + '/pnpl_forward/sherlock.txt'

# 1. Load post-bigram models
df_conf = pd.read_csv(PATH_CONF_FINAL)
df_67   = pd.read_csv(PATH_67_FINAL)
words = [c for c in df_conf.columns if c != "index"]

p_conf = df_conf[words].values
p_67   = df_67[words].values

print("=== LOADED BASE MODELS ===")
print(f"Conformer (ce5.csv) shape: {p_conf.shape}")
print(f"0.67 Model shape:          {p_67.shape}")

# Strategy 1: Linear 50/50 Blend
p_ens_50_50 = 0.5 * p_conf + 0.5 * p_67
p_ens_50_50 /= p_ens_50_50.sum(axis=1, keepdims=True)

# Strategy 2: Weighted 40/60 Blend (40% Conformer, 60% 0.67 Model)
p_ens_40_60 = 0.4 * p_conf + 0.6 * p_67
p_ens_40_60 /= p_ens_40_60.sum(axis=1, keepdims=True)

# Strategy 3: Geometric / Log-Linear Blend
log_p_conf = np.log(p_conf + 1e-12)
log_p_67   = np.log(p_67 + 1e-12)
p_ens_geom = np.exp(0.5 * log_p_conf + 0.5 * log_p_67)
p_ens_geom /= p_ens_geom.sum(axis=1, keepdims=True)

# Strategy 4: Sensory MEG Blend (Pre-Bigram) + Shared Sherlock Bigram
p_conf_calib = pd.read_csv(PATH_CONF_CALIB)[words].values
p_dasc_calib = pd.read_csv(PATH_DASC_CALIB)[words].values
p_calib_ens = 0.5 * p_conf_calib + 0.5 * p_dasc_calib
p_calib_ens /= p_calib_ens.sum(axis=1, keepdims=True)

with open(SHERLOCK_PATH, 'r', encoding='utf-8') as f:
    sherlock_text = f.read().lower()
sherlock_words = re.findall(r'\b[a-z]+\b', sherlock_text)
filtered_sherlock = [w for w in sherlock_words if w in vocab_idx]

bigram_counts = np.ones((50, 50)) * 0.1
for i in range(len(filtered_sherlock) - 1):
    w1, w2 = filtered_sherlock[i], filtered_sherlock[i+1]
    bigram_counts[vocab_idx[w1], vocab_idx[w2]] += 1
transition_probs = bigram_counts / bigram_counts.sum(axis=1, keepdims=True)

raw_epochs = meta["epoch"].values
epochs_unique = []
for val in raw_epochs:
    if val not in epochs_unique: epochs_unique.append(val)

ALPHA = 0.0716
p_sensory_bigram = np.zeros_like(p_calib_ens)
for ep in epochs_unique:
    indices = [i for i, val in enumerate(raw_epochs) if val == ep]
    context_idx = -1
    for i, idx in enumerate(indices):
        meg_p = p_calib_ens[idx]
        if i == 0 or context_idx == -1:
            p_sensory_bigram[idx] = meg_p
            context_idx = np.argmax(meg_p)
            continue
        lm_p = transition_probs[context_idx, :]
        combined = (meg_p ** (1 - ALPHA)) * (lm_p ** ALPHA)
        combined /= combined.sum()
        p_sensory_bigram[idx] = combined
        context_idx = np.argmax(combined)

# Save all submissions
OUT_DIR = str(PNPL_ROOT) + '/pnpl_forward'
write_submission(f"{OUT_DIR}/ensemble_conf_67_linear_50_50.csv", holdout.indices, p_ens_50_50)
write_submission(f"{OUT_DIR}/ensemble_conf_67_weighted_40_60.csv", holdout.indices, p_ens_40_60)
write_submission(f"{OUT_DIR}/ensemble_conf_67_geometric.csv", holdout.indices, p_ens_geom)
write_submission(f"{OUT_DIR}/ensemble_conf_67_sensory_bigram.csv", holdout.indices, p_sensory_bigram)

# Also create stealth name ce_ens1.csv, ce_ens2.csv
write_submission(f"{OUT_DIR}/ce_ens_50_50.csv", holdout.indices, p_ens_50_50)
write_submission(f"{OUT_DIR}/ce_ens_sensory.csv", holdout.indices, p_sensory_bigram)

def evaluate_distribution(name, probs):
    preds = [VOCAB[i] for i in np.argmax(probs, axis=-1)]
    top10_sets = [set(np.array(VOCAB)[row.argsort()[::-1][:10]]) for row in probs]
    unique_in_top10 = len(set().union(*top10_sets))
    vc = pd.Series(preds).value_counts()

    # Overlap with 0.67 model top 10
    top10_67 = [set(np.argsort(row)[-10:]) for row in p_67]
    top10_ens = [set(np.argsort(row)[-10:]) for row in probs]
    overlap_67 = np.mean([len(s1.intersection(s2)) for s1, s2 in zip(top10_ens, top10_67)])

    # Overlap with Conformer top 10
    top10_conf = [set(np.argsort(row)[-10:]) for row in p_conf]
    overlap_conf = np.mean([len(s1.intersection(s2)) for s1, s2 in zip(top10_ens, top10_conf)])

    print(f"\n--- {name} ---")
    print(f"Unique argmax predictions: {len(vc)} / 50")
    print(f"Unique words in Top-10 sets: {unique_in_top10} / 50")
    print(f"Mean max confidence: {probs.max(axis=-1).mean():.4f}")
    print(f"Top-10 Overlap with 0.67 model: {overlap_67:.2f} / 10 ({overlap_67*10:.1f}%)")
    print(f"Top-10 Overlap with Conformer:   {overlap_conf:.2f} / 10 ({overlap_conf*10:.1f}%)")
    print(f"Top 5 predicted words: {dict(vc.head(5))}")

evaluate_distribution("Base Conformer (ce5.csv)", p_conf)
evaluate_distribution("Base 0.67 Model (submission_0.67.csv)", p_67)
evaluate_distribution("Ensemble 1: Linear 50/50", p_ens_50_50)
evaluate_distribution("Ensemble 2: Weighted 40/60 (Favoring 0.67)", p_ens_40_60)
evaluate_distribution("Ensemble 3: Geometric Blend", p_ens_geom)
evaluate_distribution("Ensemble 4: Sensory MEG Blend + Bigram", p_sensory_bigram)
print("\n>>> ALL ENSEMBLES GENERATED SUCCESSFULLY! <<<")
