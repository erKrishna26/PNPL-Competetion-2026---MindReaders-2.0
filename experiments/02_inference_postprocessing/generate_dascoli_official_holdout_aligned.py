import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
WORKSPACE_ROOT = os.environ.get("WORKSPACE_ROOT", str(Path(PNPL_ROOT).parent))
"""
generate_dascoli_official_holdout_aligned.py
=============================================
Holdout inference script for the official d'Ascoli checkpoint with PREPROCESSING FIXES
aligned to how the model was trained in neuralset/features/neuro.py:

FIX 1 (Filter):
  - Original 0.67 script used: MNE IIR 4th-order Butterworth filter
  - Training used: MNE default FIR filter (firwin, linear-phase)
  - Parameter: --filter-method {fir, iir}  (default: fir)

FIX 2 (Normalization / Scaler):
  - Original 0.67 script used: Fixed global robust_scaler_stats.pt
  - Training used: sklearn.preprocessing.RobustScaler().fit_transform() fitted locally per run
  - Parameter: --scaler-mode {session, per_sentence, global}  (default: session)
    * session: Fits RobustScaler across all continuous holdout windows (adapts to test subject)
    * per_sentence: Fits RobustScaler per sentence epoch (exact match to per-run fit)
    * global: Uses pre-computed robust_scaler_stats.pt (original 0.67 behavior)

POST-PROCESSING PRESERVED (6 Pillars):
  1. Continuous sentence stitching (reconstructed at 250 Hz)
  2. Resample 250 -> 50 Hz
  3. Pre-stimulus baseline subtraction (first 25 samples = 0.5s at 50 Hz)
  4. Clamping [-5.0, 5.0]
  5. Marginal Prior Calibration (gamma = 0.81)
  6. Sherlock Holmes Bigram LM Rescoring (alpha = 0.08)

Outputs:
  - submission_aligned_raw.csv
  - submission_aligned_calibrated.csv
  - submission_aligned_final.csv
"""

import os, sys, re, argparse
import torch
import numpy as np
import pandas as pd
import mne
import sklearn.preprocessing
from torch.nn.parameter import UninitializedParameter

os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE']       = '1'

# Path imports for official d'Ascoli repo
for p in [
    str(PNPL_ROOT) + '/dascoli-word-decoding',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuralset',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuraltrain',
    str(WORKSPACE_ROOT) + '/krishna_pnpl_2026/dascoli-word-decoding',
    str(WORKSPACE_ROOT) + '/krishna_pnpl_2026/dascoli-word-decoding/neuralset',
    str(WORKSPACE_ROOT) + '/krishna_pnpl_2026/dascoli-word-decoding/neuraltrain'
]:
    if os.path.exists(p) and p not in sys.path:
        sys.path.insert(0, p)

from pnpl.competition import LibriBrainCompetitionHoldout, write_submission
from sentence_decoding.grids.libribrain100 import LIBRIBRAIN100_50_WORD_VOCABULARY
from neuraltrain.models.simpleconv import SimpleConvTimeAggConfig, SimpleConvTimeAgg
from neuraltrain.models.transformer import TransformerEncoderConfig

# -------------------------------------------------------------
# CLI ARGUMENTS
# -------------------------------------------------------------
parser = argparse.ArgumentParser(description="Holdout inference with training-aligned preprocessing")
parser.add_argument("--filter-method", choices=["fir", "iir"], default="fir",
                    help="Filter algorithm: 'fir' (training default firwin) or 'iir' (0.67 Butterworth)")
parser.add_argument("--scaler-mode", choices=["session", "per_sentence", "global"], default="session",
                    help="RobustScaler mode: 'session' (fitted on holdout), 'per_sentence', or 'global' (fixed stats)")
parser.add_argument("--gamma", type=float, default=0.81, help="Marginal calibration power")
parser.add_argument("--alpha", type=float, default=0.08, help="Sherlock bigram language model weight")
parser.add_argument("--output-prefix", default="./submission_aligned", help="Prefix for output CSV files")
parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
args = parser.parse_args()

DEVICE = torch.device(args.device)
if torch.cuda.is_available():
    torch.set_float32_matmul_precision("high")
print(f"--> Compute device: {DEVICE}")
print(f"--> Preprocessing Configuration:")
print(f"    Filter Method: {args.filter_method.upper()} ({'firwin linear-phase (training-aligned)' if args.filter_method == 'fir' else '4th-order Butterworth (0.67 recipe)'})")
print(f"    Scaler Mode:   {args.scaler_mode.upper()} ({'fitted across holdout' if args.scaler_mode == 'session' else 'fitted per sentence' if args.scaler_mode == 'per_sentence' else 'fixed global stats'})")
print(f"    Gamma (Calib): {args.gamma}")
print(f"    Alpha (Bigram):{args.alpha}")

# -------------------------------------------------------------
# 1. FILE PATHS (Auto-resolve between new server and fallback paths)
# -------------------------------------------------------------
def resolve_path(candidates):
    for c in candidates:
        if os.path.exists(c):
            return c
    raise FileNotFoundError(f"None of the candidate paths exist: {candidates}")

CHECKPOINT_PATH = resolve_path([
    str(PNPL_ROOT) + '/pnpl_ashmitaa/best_dascoli_official.ckpt',
    str(PNPL_ROOT) + '/dascoli-word-decoding-official/best.ckpt',
    str(WORKSPACE_ROOT) + '/krishna_pnpl_2026/dascoli-word-decoding-official/best.ckpt'
])
POS_PATH = resolve_path([
    str(PNPL_ROOT) + '/pnpl_ashmitaa/neuromag_pos_canonical.pt',
    str(WORKSPACE_ROOT) + '/krishna_pnpl_2026/my_work_on_dascoli/neuromag_pos_canonical.pt'
])
EMBEDDINGS_PATH = resolve_path([
    str(PNPL_ROOT) + '/pnpl_ashmitaa/t5_large_vocab_embeddings.pt',
    str(WORKSPACE_ROOT) + '/ashmitaa_pnpl_2026/t5_large_vocab_embeddings.pt'
])
SCALER_PATH = resolve_path([
    str(PNPL_ROOT) + '/pnpl_ashmitaa/robust_scaler_stats.pt',
    str(WORKSPACE_ROOT) + '/krishna_pnpl_2026/my_work_on_dascoli/robust_scaler_stats.pt'
])
SHERLOCK_PATH = resolve_path([
    str(PNPL_ROOT) + '/pnpl_ashmitaa/sherlock.txt',
    str(WORKSPACE_ROOT) + '/ashmitaa_pnpl_2026/sherlock.txt',
    str(PNPL_ROOT) + '/pnpl_forward/sherlock.txt'
])

OUTPUT_RAW   = f"{args.output_prefix}_{args.filter_method}_{args.scaler_mode}_raw.csv"
OUTPUT_CALIB = f"{args.output_prefix}_{args.filter_method}_{args.scaler_mode}_calib.csv"
OUTPUT_FINAL = f"{args.output_prefix}_{args.filter_method}_{args.scaler_mode}_final.csv"

VOCAB = LIBRIBRAIN100_50_WORD_VOCABULARY
vocab_idx = {w: i for i, w in enumerate(VOCAB)}
def norm_w(w): return str(w).strip().lower().replace("’", "'").replace("'", "'")

# -------------------------------------------------------------
# 2. LOAD OFFICIAL D'ASCOLI MODEL (n_subjects = 500)
# -------------------------------------------------------------
print(f"--> 1. Loading d'Ascoli Official Model from: {CHECKPOINT_PATH}")
channel_pos = torch.load(POS_PATH, map_location=DEVICE, weights_only=False).float()
if channel_pos.shape[-1] > 2: channel_pos = channel_pos[:, :2]

cnn_cfg = SimpleConvTimeAggConfig(
    hidden=160, depth=5, kernel_size=3, dilation_period=5, skip=True,
    glu=2, glu_context=1, initial_linear=512, gelu=True, dropout_input=0.1,
    batch_norm=True, time_agg_out="att", merger=True, merger_channels=270,
    merger_per_subject=True, n_subjects=500, subject_layers=True,
)
backbone = SimpleConvTimeAgg(in_channels=306, out_channels=1024, config=cnn_cfg).to(DEVICE)

# Run dummy pass to initialize lazy layers if needed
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
    checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=False)

for prefix, component in [('model.', backbone), ('transformer.', transformer)]:
    weights = {k[len(prefix):]: v for k, v in checkpoint['state_dict'].items() if k.startswith(prefix)}
    component.load_state_dict(weights, strict=True)
backbone.eval()
transformer.eval()

# Learned SigLIP temperature and bias
loss_weights = {k: v for k, v in checkpoint['state_dict'].items() if k.startswith('loss.')}
temp_scale = torch.exp(loss_weights['loss.temperature']).to(DEVICE)
bias = loss_weights['loss.bias'].to(DEVICE)
del checkpoint
print(f"    Loaded SigLIP Scaling: Temp={temp_scale.item():.4f}, Bias={bias.item():.4f}")

# Target Vocabulary Embeddings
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
# 3. CONTINUOUS SENTENCE STITCHING & ALIGNED PREPROCESSING
# -------------------------------------------------------------
print("--> 2. Loading Holdout Data & Reconstructing Continuous Sentences...")
holdout = LibriBrainCompetitionHoldout(track="deep")
meta = pd.DataFrame(holdout.metadata)

all_meg = []
for meg, _ in holdout.iter_windows(batch_size=64):
    all_meg.append(meg if isinstance(meg, np.ndarray) else meg.numpy())
raw_meg = np.concatenate(all_meg, axis=0).astype(np.float64)

# Load global scaler stats (used directly in 'global' mode, or as fallback)
scaler_stats = torch.load(SCALER_PATH, map_location="cpu", weights_only=False)
global_rs_scale = scaler_stats['scale'].clone()
global_rs_scale[global_rs_scale == 0] = 1.0
global_center = scaler_stats['center'].float().numpy()
global_scale  = global_rs_scale.float().numpy()

final_windows = np.zeros((len(meta), 306, 150), dtype=np.float32)
epochs = meta['epoch'].unique()

print(f"--> Filtering with {args.filter_method.upper()} and downsampling 250 -> 50 Hz...")
for ep in epochs:
    group = meta[meta['epoch'] == ep]
    total_len_250hz = group['start_sample'].max() + 250
    sentence_raw = np.zeros((306, total_len_250hz), dtype=np.float64)
    for _, row in group.iterrows():
        sentence_raw[:, row['start_sample']:row['start_sample']+250] = raw_meg[row['index']]

    # ── FIX 1: Filter Algorithm ───────────────────────────────────
    if args.filter_method == "fir":
        # MNE default FIR filter (firwin, linear phase) - matches training raw.filter(0.1, 40.0)
        filtered = mne.filter.filter_data(
            sentence_raw, sfreq=250.0, l_freq=0.1, h_freq=40.0,
            method="fir", fir_design="firwin", verbose=False
        )
    else:
        # IIR 4th-order Butterworth (0.67 recipe)
        filtered = mne.filter.filter_data(
            sentence_raw, sfreq=250.0, l_freq=0.1, h_freq=40.0,
            method="iir", iir_params=dict(order=4, ftype="butter"), verbose=False
        )

    # Downsample from 250 Hz to 50 Hz
    downsampled = mne.filter.resample(filtered, down=5, npad="auto", axis=-1, verbose=False)

    # ── FIX 2: Per-Sentence Scaler (if requested) ──────────────────
    if args.scaler_mode == "per_sentence":
        # Only fit per-sentence if the sentence is long enough (>150 samples)
        if downsampled.shape[1] >= 150:
            sc = sklearn.preprocessing.RobustScaler()
            downsampled = sc.fit_transform(downsampled.T).T
        else:
            # Fallback for short isolated word segments
            c = global_center[:downsampled.shape[0]].reshape(-1, 1)
            s = global_scale[:downsampled.shape[0]].reshape(-1, 1)
            downsampled = (downsampled - c) / s

    # Slice windows for each word trigger
    for _, row in group.iterrows():
        idx = row['index']
        start_50hz = row['start_sample'] // 5
        win = downsampled[:, start_50hz : start_50hz + 150]
        if win.shape[1] < 150:
            win = np.pad(win, ((0,0), (0, 150 - win.shape[1])), mode="edge")
        final_windows[idx] = win

# ── FIX 2: Scaler Application ─────────────────────────────────────
print(f"--> Applying Scaler Mode: {args.scaler_mode.upper()}...")
if args.scaler_mode == "session":
    # Fitted across all holdout windows (Test-Time Adaptation to holdout recording)
    # Shape of final_windows: (N, 306, 150) -> reshape to (N*150, 306) to compute median & IQR
    N, C, T = final_windows.shape
    flat = final_windows.transpose(0, 2, 1).reshape(-1, C)  # (N*150, 306)
    sc = sklearn.preprocessing.RobustScaler()
    sc.fit(flat)
    sess_center = torch.tensor(sc.center_, dtype=torch.float32, device=DEVICE).view(1, 306, 1)
    sess_scale  = torch.tensor(sc.scale_, dtype=torch.float32, device=DEVICE).view(1, 306, 1)
    sess_scale[sess_scale == 0] = 1.0

    x = torch.from_numpy(final_windows).float().to(DEVICE)
    x = (x - sess_center) / sess_scale
    print(f"    Fitted session RobustScaler: center mean={sess_center.mean():.4e}, scale mean={sess_scale.mean():.4e}")

elif args.scaler_mode == "global":
    # Pre-computed global stats (original 0.67 behavior)
    c_tensor = torch.tensor(global_center, dtype=torch.float32, device=DEVICE).view(1, 306, 1)
    s_tensor = torch.tensor(global_scale,  dtype=torch.float32, device=DEVICE).view(1, 306, 1)
    x = torch.from_numpy(final_windows).float().to(DEVICE)
    x = (x - c_tensor) / s_tensor

elif args.scaler_mode == "per_sentence":
    # Already scaled above during per-sentence processing
    x = torch.from_numpy(final_windows).float().to(DEVICE)

# Baseline subtraction (0.5s pre-stimulus = first 25 frames) + clamp [-5.0, 5.0]
x = (x - x[:, :, :25].mean(dim=-1, keepdim=True)).clamp(-5.0, 5.0)
print(f"    Preprocessed tensor shape: {x.shape}, min={x.min().item():.3f}, max={x.max().item():.3f}")

# -------------------------------------------------------------
# 4. FORWARD PASS & TRANSFORMER CONTEXTUALIZATION
# -------------------------------------------------------------
print("--> 3. CNN Feature Extraction & Transformer Contextualization...")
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
raw_probs = torch.softmax(logits, dim=-1).cpu().numpy()

# -------------------------------------------------------------
# 5. POST-PROCESSING: CALIBRATION & SHERLOCK BIGRAM
# -------------------------------------------------------------
print(f"--> 4. Marginal Prior Calibration (Gamma = {args.gamma})...")
priors = raw_probs.mean(axis=0)
cal_probs = raw_probs / (priors ** args.gamma + 1e-9)
cal_probs = cal_probs / cal_probs.sum(axis=1, keepdims=True)

print(f"--> 5. Sherlock Holmes Bigram LM Rescoring (Alpha = {args.alpha})...")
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

final_probs = np.zeros_like(cal_probs)
for ep in epochs_unique:
    indices = [i for i, val in enumerate(raw_epochs) if val == ep]
    context_idx = -1
    for i, idx in enumerate(indices):
        meg_p = cal_probs[idx]
        if i == 0 or context_idx == -1:
            final_probs[idx] = meg_p
            context_idx = np.argmax(meg_p)
            continue
        lm_p = transition_probs[context_idx, :]
        combined = (meg_p ** (1 - args.alpha)) * (lm_p ** args.alpha)
        combined /= combined.sum()
        final_probs[idx] = combined
        context_idx = np.argmax(combined)

# -------------------------------------------------------------
# 6. WRITE FINAL SUBMISSIONS
# -------------------------------------------------------------
write_submission(path=OUTPUT_RAW,   indices=holdout.indices, primary_probs=raw_probs)
write_submission(path=OUTPUT_CALIB, indices=holdout.indices, primary_probs=cal_probs)
write_submission(path=OUTPUT_FINAL, indices=holdout.indices, primary_probs=final_probs)

print("=" * 70)
print(f"--> SUCCESS! Generated Holdout CSVs:")
print(f"    Raw:        {OUTPUT_RAW}")
print(f"    Calibrated: {OUTPUT_CALIB}")
print(f"    Final SOTA: {OUTPUT_FINAL}")
print("=" * 70)
