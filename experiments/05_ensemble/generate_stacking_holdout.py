#!/usr/bin/env python
import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
WORKSPACE_ROOT = os.environ.get("WORKSPACE_ROOT", str(Path(PNPL_ROOT).parent))
"""
generate_stacking_holdout.py
============================
Generates official Kaggle holdout predictions from the newly trained 80:20 Stacking Pipeline:
Checkpoints:
  1. best_original.ckpt (Val BAcc@10: 0.7397)
  2. best_ce05.ckpt     (Val BAcc@10: 0.7257)
  3. best_mdsiglip.ckpt (Val BAcc@10: 0.7029)

Key Architecture Detail:
  - n_subjects = 40 (carefully matched to the stacking model configuration)
  - SimpleConvTimeAgg + 16-Layer TransformerEncoder
  - Clean sentence stitching (no collision with words)
  - Clean word holdout integration from word_holdout_stitched.pt
  - Multi-model stacking ensemble + Prior Calibration (gamma=0.81) + Sherlock Bigram LM
"""
import os, sys, re, argparse
import torch
import numpy as np
import pandas as pd
import mne
from torch.nn.parameter import UninitializedParameter

# Path imports
REPO_ROOT = str(PNPL_ROOT) + '/dascoli-word-decoding'
for p in [
    f"{REPO_ROOT}/neuralset", f"{REPO_ROOT}/neuraltrain", REPO_ROOT,
    str(WORKSPACE_ROOT) + '/dascoli-word-decoding',
    str(WORKSPACE_ROOT) + '/dascoli-word-decoding/neuralset',
    str(WORKSPACE_ROOT) + '/dascoli-word-decoding/neuraltrain'
]:
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

from pnpl.competition import LibriBrainCompetitionHoldout, write_submission
from sentence_decoding.grids.libribrain100 import LIBRIBRAIN100_50_WORD_VOCABULARY
from neuraltrain.models.simpleconv import SimpleConvTimeAggConfig, SimpleConvTimeAgg
from neuraltrain.models.transformer import TransformerEncoderConfig

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_float32_matmul_precision("high")
print(f"--> Compute device: {DEVICE}")

# -------------------------------------------------------------
# 1. FILE PATHS
# -------------------------------------------------------------
CKPT_DIR        = str(PNPL_ROOT) + '/pnpl_ashmitaa/stacking_80_20_exp/checkpoints'
POS_PATH        = str(PNPL_ROOT) + '/pnpl_ashmitaa/neuromag_pos_canonical.pt'
EMBEDDINGS_PATH = str(PNPL_ROOT) + '/pnpl_ashmitaa/t5_large_vocab_embeddings.pt'
SCALER_PATH     = str(PNPL_ROOT) + '/pnpl_ashmitaa/robust_scaler_stats.pt'
WORD_STITCHED   = str(PNPL_ROOT) + '/word_holdout_stitched.pt'
SHERLOCK_PATH   = str(PNPL_ROOT) + '/pnpl_ashmitaa/sherlock.txt'

OUT_DIR = str(PNPL_ROOT) + '/pnpl_ashmitaa'
OUTPUT_ORIGINAL = f"{OUT_DIR}/submission_stacking_base_original.csv"
OUTPUT_CE05     = f"{OUT_DIR}/submission_stacking_base_ce05.csv"
OUTPUT_MDSIGLIP = f"{OUT_DIR}/submission_stacking_base_mdsiglip.csv"
OUTPUT_WEIGHTED = f"{OUT_DIR}/submission_stacking_ensemble_weighted.csv"
OUTPUT_CALIB    = f"{OUT_DIR}/submission_stacking_final_calib.csv"
OUTPUT_FINAL    = f"{OUT_DIR}/submission_stacking_final_sota.csv"

VOCAB = LIBRIBRAIN100_50_WORD_VOCABULARY
vocab_idx = {w: i for i, w in enumerate(VOCAB)}
def norm_w(w): return str(w).strip().lower().replace("\u2019", "'").replace("'", "'")

# -------------------------------------------------------------
# 2. LOAD CHANNEL POSITIONS & VOCABULARY EMBEDDINGS
# -------------------------------------------------------------
print("--> 1. Loading Channel Positions & Target T5 Embeddings...")
channel_pos = torch.load(POS_PATH, map_location=DEVICE, weights_only=False).float()
if channel_pos.shape[-1] > 2: channel_pos = channel_pos[:, :2]

raw_embs = torch.load(EMBEDDINGS_PATH, map_location=DEVICE, weights_only=False)
lookup = {norm_w(k): v.float() for k, v in raw_embs.items()}
for k, v in raw_embs.items(): lookup.setdefault(norm_w(k).replace("'", ""), v.float())
def get_emb(w):
    key = norm_w(w)
    if key in lookup: return lookup[key]
    key2 = key.replace("'", "")
    if key2 in lookup: return lookup[key2]
    raise KeyError(f"No embedding for '{w}'")
vocab_matrix = torch.stack([get_emb(w)/get_emb(w).norm(dim=-1, keepdim=True) for w in VOCAB]).to(DEVICE)

# -------------------------------------------------------------
# 3. PREPARE CLEAN HOLDOUT DATA (NO COLLISION!)
# -------------------------------------------------------------
print("--> 2. Loading Holdout Data & Stitching Clean Sentences...")
holdout = LibriBrainCompetitionHoldout(track="deep")
meta = pd.DataFrame(holdout.metadata)

all_meg = []
for meg, _ in holdout.iter_windows(batch_size=64):
    all_meg.append(meg if isinstance(meg, np.ndarray) else meg.numpy())
raw_meg = np.concatenate(all_meg, axis=0).astype(np.float64)

# Load global scaler stats
scaler_stats = torch.load(SCALER_PATH, map_location="cpu", weights_only=False)
rs_scale = scaler_stats['scale'].clone()
rs_scale[rs_scale == 0] = 1.0
center = scaler_stats['center'].float().to(DEVICE).view(1, 306, 1)
scale  = rs_scale.float().to(DEVICE).view(1, 306, 1)

final_windows = np.zeros((len(meta), 306, 150), dtype=np.float32)

# Stitch sentences CLEANLY (filter ONLY source == 'sentence')
sent_mask = (meta["source"] == "sentence")
sent_epochs = meta.loc[sent_mask, "epoch"].unique()

print(f"    Stitching {len(sent_epochs)} continuous sentences (868 words, no collision)...")
for ep in sent_epochs:
    group = meta[(meta["source"] == "sentence") & (meta["epoch"] == ep)]
    total_len_250hz = group["start_sample"].max() + 250
    sentence_raw = np.zeros((306, total_len_250hz), dtype=np.float64)
    for _, row in group.iterrows():
        sentence_raw[:, row["start_sample"]:row["start_sample"]+250] = raw_meg[row["index"]]

    filtered = mne.filter.filter_data(
        sentence_raw, sfreq=250.0, l_freq=0.1, h_freq=40.0,
        method="iir", iir_params=dict(order=4, ftype="butter"), verbose=False
    )
    downsampled = mne.filter.resample(filtered, down=5, npad="auto", axis=-1, verbose=False)

    for _, row in group.iterrows():
        idx = row["index"]
        start_50hz = row["start_sample"] // 5
        win = downsampled[:, start_50hz : start_50hz + 150]
        if win.shape[1] < 150:
            win = np.pad(win, ((0,0), (0, 150 - win.shape[1])), mode="edge")
        final_windows[idx] = win

# 1. Normalize sentence windows (indices 0 to 867)
print("    Normalizing 868 continuous sentence windows (RobustScaler + baseline subtraction)...")
x_sent = torch.from_numpy(final_windows[:868]).float().to(DEVICE)
x_sent = (x_sent - center) / scale
x_sent = (x_sent - x_sent[:, :, :25].mean(dim=-1, keepdim=True)).clamp(-5.0, 5.0)

# 2. Load already-normalized word windows (indices 868 to 959)
print(f"    Loading clean stitched word holdout windows from {WORD_STITCHED} (already normalized)...")
word_payload = torch.load(WORD_STITCHED, map_location=DEVICE, weights_only=False)
x_word = word_payload["meg"].float().to(DEVICE)

# 3. Concatenate cleanly into full 960-sample tensor
x = torch.cat([x_sent, x_word], dim=0)
print(f"    Full holdout tensor ready: shape={x.shape}, min={x.min():.2f}, max={x.max():.2f}, mean={x.mean():.4f}, std={x.std():.4f}")


# -------------------------------------------------------------
# 4. MODEL LOADER & INFERENCE FUNCTION (n_subjects = 40)
# -------------------------------------------------------------
def run_model_inference(ckpt_name):
    ckpt_path = os.path.join(CKPT_DIR, ckpt_name)
    print(f"\n--> Running inference with [{ckpt_name}] (n_subjects=40)...")

    cnn_cfg = SimpleConvTimeAggConfig(
        hidden=160, depth=5, kernel_size=3, dilation_period=5, skip=True,
        glu=2, glu_context=1, initial_linear=512, gelu=True, dropout_input=0.1,
        batch_norm=True, time_agg_out="att", merger=True, merger_channels=270,
        merger_per_subject=True, n_subjects=40, subject_layers=True,
    )
    backbone = SimpleConvTimeAgg(in_channels=306, out_channels=1024, config=cnn_cfg).to(DEVICE)

    # Dummy pass to initialize lazy layers
    with torch.no_grad():
        dummy_x = torch.zeros(1, 306, 150, device=DEVICE)
        dummy_pos = channel_pos.unsqueeze(0)
        dummy_subj = torch.zeros(1, dtype=torch.long, device=DEVICE)
        _ = backbone(dummy_x, subject_ids=dummy_subj, channel_positions=dummy_pos)

    trans_cfg = TransformerEncoderConfig(
        depth=16, heads=16, attn_dropout=0.1, ff_dropout=0.0,
        use_scalenorm=True, rotary_pos_emb=True, scale_residual=True, resi_dual=True,
    )
    transformer = trans_cfg.build(dim=1024).to(DEVICE)

    with torch.serialization.safe_globals([UninitializedParameter]):
        checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)

    for prefix, component in [('model.', backbone), ('transformer.', transformer)]:
        weights = {k[len(prefix):]: v for k, v in checkpoint['state_dict'].items() if k.startswith(prefix)}
        component.load_state_dict(weights, strict=True)
    backbone.eval()
    transformer.eval()

    # Learned SigLIP temperature and bias
    loss_weights = {k: v for k, v in checkpoint['state_dict'].items() if k.startswith('loss.')}
    temp_scale = torch.exp(loss_weights['loss.temperature']).to(DEVICE) if 'loss.temperature' in loss_weights else torch.tensor(10.0, device=DEVICE)
    bias = loss_weights['loss.bias'].to(DEVICE) if 'loss.bias' in loss_weights else torch.tensor(-10.0, device=DEVICE)
    print(f"    Loaded SigLIP Scaling: Temp={temp_scale.item():.4f}, Bias={bias.item():.4f}")

    N = x.shape[0]
    b_pos  = channel_pos.unsqueeze(0).expand(N, -1, -1)
    b_subj = torch.zeros(N, dtype=torch.long, device=DEVICE)

    cnn_list = []
    with torch.no_grad():
        for i in range(0, N, 64):
            out = backbone(x[i:i+64], subject_ids=b_subj[i:i+64], channel_positions=b_pos[i:i+64])
            out = out / out.norm(dim=-1, keepdim=True)
            cnn_list.append(out)
    cnn_all = torch.cat(cnn_list, dim=0)

    final_embs = torch.zeros_like(cnn_all)
    source_col = meta["source"].astype(str).values
    epoch_col = meta["epoch"].astype(str).values
    seq_uids = np.array([f"{s}_{e}" for s, e in zip(source_col, epoch_col)])
    unique_uids, first_indices = np.unique(seq_uids, return_index=True)
    unique_uids = unique_uids[np.argsort(first_indices)]

    with torch.no_grad():
        for uid in unique_uids:
            idx = np.where(seq_uids == uid)[0]
            seq_in = cnn_all[idx].unsqueeze(0)
            mask = torch.ones(1, len(idx), dtype=torch.bool, device=DEVICE)
            trans_out = transformer(seq_in, mask=mask).squeeze(0)
            trans_out = trans_out / trans_out.norm(dim=-1, keepdim=True)

            if len(idx) > 1 and "sentence" in uid:
                final_embs[idx] = trans_out
            else:
                final_embs[idx] = 0.5 * cnn_all[idx] + 0.5 * trans_out

    final_embs = final_embs / final_embs.norm(dim=-1, keepdim=True)
    logits = torch.matmul(final_embs, vocab_matrix.T) * temp_scale + bias
    probs = torch.softmax(logits, dim=-1).cpu().numpy()
    return logits.cpu().numpy(), probs

# -------------------------------------------------------------
# 5. RUN ALL 3 STACKING BASE MODELS
# -------------------------------------------------------------
L_orig, P_orig = run_model_inference("best_original.ckpt")
L_ce05, P_ce05 = run_model_inference("best_ce05.ckpt")
L_mdsig, P_mdsig = run_model_inference("best_mdsiglip.ckpt")

# Save individual base model submissions
write_submission(path=OUTPUT_ORIGINAL, indices=holdout.indices, primary_probs=P_orig)
write_submission(path=OUTPUT_CE05,     indices=holdout.indices, primary_probs=P_ce05)
write_submission(path=OUTPUT_MDSIGLIP, indices=holdout.indices, primary_probs=P_mdsig)
print(f"Saved base model submissions to {OUT_DIR}/")

# -------------------------------------------------------------
# 6. ENSEMBLE COMBINATION (VALIDATION-OPTIMAL WEIGHTS)
# -------------------------------------------------------------
# Weights based on validation performance: Original (0.7397), CE05 (0.7257), MDSigLIP (0.7029)
w_orig, w_ce05, w_mdsig = 0.40, 0.35, 0.25
print(f"\n--> 3. Combining Stacking Base Models (weights: {w_orig:.2f} Orig, {w_ce05:.2f} CE05, {w_mdsig:.2f} MDSig)...")
ensemble_probs = w_orig * P_orig + w_ce05 * P_ce05 + w_mdsig * P_mdsig
write_submission(path=OUTPUT_WEIGHTED, indices=holdout.indices, primary_probs=ensemble_probs)

# -------------------------------------------------------------
# 7. CALIBRATION (GAMMA = 0.81) & SHERLOCK BIGRAM RESCORING
# -------------------------------------------------------------
print("--> 4. Applying Marginal Prior Calibration (Gamma = 0.81)...")
priors = ensemble_probs.mean(axis=0)
cal_probs = ensemble_probs / (priors ** 0.81 + 1e-9)
cal_probs = cal_probs / cal_probs.sum(axis=1, keepdims=True)
write_submission(path=OUTPUT_CALIB, indices=holdout.indices, primary_probs=cal_probs)

print("--> 5. Applying Sherlock Holmes Bigram LM Rescoring (Alpha = 0.08)...")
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
source_vals = meta["source"].values
epochs_unique = []
for val in raw_epochs:
    if val not in epochs_unique: epochs_unique.append(val)

final_probs = np.zeros_like(cal_probs)
for ep in epochs_unique:
    indices = [i for i, (v, s) in enumerate(zip(raw_epochs, source_vals)) if v == ep and s == "sentence"]
    if not indices:
        continue
    context_idx = -1
    for i, idx in enumerate(indices):
        meg_p = cal_probs[idx]
        if i == 0 or context_idx == -1:
            final_probs[idx] = meg_p
            context_idx = np.argmax(meg_p)
            continue
        lm_p = transition_probs[context_idx, :]
        combined = (meg_p ** (1 - 0.08)) * (lm_p ** 0.08)
        combined /= combined.sum()
        final_probs[idx] = combined
        context_idx = np.argmax(combined)

# For word samples, copy calibrated probabilities without LM
word_mask_idx = np.where(source_vals == "word")[0]
final_probs[word_mask_idx] = cal_probs[word_mask_idx]

write_submission(path=OUTPUT_FINAL, indices=holdout.indices, primary_probs=final_probs)

print("\n" + "=" * 70)
print("--> SUCCESS! Generated Stacking Holdout CSVs:")
print(f"    1. Base Model 1 (Original, Val 0.7397): {OUTPUT_ORIGINAL}")
print(f"    2. Base Model 2 (CE 0.5,    Val 0.7257): {OUTPUT_CE05}")
print(f"    3. Base Model 3 (MD-SigLIP, Val 0.7029): {OUTPUT_MDSIGLIP}")
print(f"    4. Weighted Stacking Blend:             {OUTPUT_WEIGHTED}")
print(f"    5. Calibrated (Gamma=0.81):             {OUTPUT_CALIB}")
print(f"    6. Final SOTA (Calib + Sherlock):       {OUTPUT_FINAL}")
print("=" * 70)
