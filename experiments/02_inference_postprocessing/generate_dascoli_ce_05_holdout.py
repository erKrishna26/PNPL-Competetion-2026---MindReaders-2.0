import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
import os, sys
import re
import torch
import numpy as np
import pandas as pd
import mne

os.environ['TRANSFORMERS_OFFLINE'] = '1'
os.environ['HF_HUB_OFFLINE'] = '1'

for p in [
    str(PNPL_ROOT) + '/dascoli-word-decoding',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuralset',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuraltrain'
]:
    if p not in sys.path:
        sys.path.insert(0, p)

from pnpl.competition import LibriBrainCompetitionHoldout, write_submission
from sentence_decoding.grids.libribrain100 import LIBRIBRAIN100_50_WORD_VOCABULARY
from neuraltrain.models.simpleconv import SimpleConvTimeAggConfig, SimpleConvTimeAgg
from neuraltrain.models.transformer import TransformerEncoderConfig

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_float32_matmul_precision("high")
print(f"--> Compute device: {DEVICE}")

CHECKPOINT_PATH = str(PNPL_ROOT) + '/pnpl_forward/dascoli_ce_05_results/best_ce_05.ckpt'
POS_PATH        = str(PNPL_ROOT) + '/pnpl_forward/neuromag_pos_canonical.pt'
EMBEDDINGS_PATH = str(PNPL_ROOT) + '/pnpl_forward/t5_large_vocab_embeddings.pt'
SCALER_PATH     = str(PNPL_ROOT) + '/pnpl_forward/robust_scaler_stats.pt'
SHERLOCK_PATH   = str(PNPL_ROOT) + '/pnpl_forward/sherlock.txt'

OUTPUT_RAW     = str(PNPL_ROOT) + '/pnpl_forward/submission_dascoli_ce_05_raw.csv'
OUTPUT_CALIB   = str(PNPL_ROOT) + '/pnpl_forward/submission_dascoli_ce_05_calibrated.csv'
OUTPUT_FINAL   = str(PNPL_ROOT) + '/pnpl_forward/submission_dascoli_ce_05_FINAL_SOTA.csv'
OUTPUT_STEALTH = str(PNPL_ROOT) + '/pnpl_forward/ce6.csv'

VOCAB = LIBRIBRAIN100_50_WORD_VOCABULARY
vocab_idx = {w: i for i, w in enumerate(VOCAB)}
def norm_w(w): return str(w).strip().lower().replace("\u2019", "'").replace("'", "'")

# -------------------------------------------------------------
# 1. LOAD MODELS AND WEIGHTS
# -------------------------------------------------------------
print("--> 1. Loading d'Ascoli Models & Checkpoint (best_ce_05.ckpt)...")
channel_pos = torch.load(POS_PATH, map_location=DEVICE, weights_only=False).float()
if channel_pos.shape[-1] > 2:
    channel_pos = channel_pos[:, :2]

cnn_cfg = SimpleConvTimeAggConfig(
    hidden=160, depth=5, kernel_size=3, dilation_period=5, skip=True,
    glu=2, glu_context=1, initial_linear=512, gelu=True, dropout_input=0.1,
    batch_norm=True, time_agg_out="att", merger=True, merger_channels=270,
    merger_per_subject=True, n_subjects=40, subject_layers=True,
)
backbone = SimpleConvTimeAgg(in_channels=306, out_channels=1024, config=cnn_cfg).to(DEVICE)

# Run dummy forward pass to build lazy modules
with torch.no_grad():
    dummy_x = torch.zeros(1, 306, 150, device=DEVICE)
    dummy_pos = channel_pos.unsqueeze(0)
    dummy_subj = torch.zeros(1, dtype=torch.long, device=DEVICE)
    _ = backbone(dummy_x, subject_ids=dummy_subj, channel_positions=dummy_pos)

trans_cfg = TransformerEncoderConfig(
    depth=16, heads=16, attn_dropout=0.1, ff_dropout=0.0,
    use_scalenorm=True, rotary_pos_emb=True, scale_residual=True, resi_dual=True
)
transformer = trans_cfg.build(dim=1024).to(DEVICE)

checkpoint = torch.load(CHECKPOINT_PATH, map_location='cpu', weights_only=False)
model_weights = {k.replace("model.", ""): v for k, v in checkpoint['state_dict'].items() if k.startswith("model.")}
trans_weights = {k.replace("transformer.", ""): v for k, v in checkpoint['state_dict'].items() if k.startswith("transformer.")}

backbone.load_state_dict(model_weights, strict=True)
transformer.load_state_dict(trans_weights, strict=True)
backbone.eval()
transformer.eval()
print("    Both SimpleConv Backbone and 16-Layer Transformer loaded with strict=True!")

temp_scale = torch.exp(torch.tensor(checkpoint['state_dict']['loss.temperature'].item())).to(DEVICE)
bias = torch.tensor(checkpoint['state_dict']['loss.bias'].item()).to(DEVICE)
print(f"    Loaded learned SigLIP parameters: Temp={temp_scale.item():.4f}, Bias={bias.item():.4f}")

# Target Vocabulary Embeddings
raw_embs = torch.load(EMBEDDINGS_PATH, map_location=DEVICE, weights_only=False)
lookup = {norm_w(k): v.float() for k, v in raw_embs.items()}
for k, v in raw_embs.items(): lookup.setdefault(norm_w(k).replace("'", ""), v.float())
vocab_matrix = torch.stack([lookup[norm_w(w)] / lookup[norm_w(w)].norm(dim=-1, keepdim=True) for w in VOCAB]).to(DEVICE)
print(f"    Loaded Vocabulary Matrix: {vocab_matrix.shape}")

# -------------------------------------------------------------
# 2. CONTINUOUS SENTENCE STITCHING & ROBUST SCALER PREPROCESSING
# -------------------------------------------------------------
print("--> 2. Loading Holdout Data & Performing Continuous MNE Stitching...")
holdout = LibriBrainCompetitionHoldout(track="deep")
meta = pd.DataFrame(holdout.metadata)

all_meg = []
for meg, _ in holdout.iter_windows(batch_size=64):
    all_meg.append(meg if isinstance(meg, np.ndarray) else meg.numpy())
raw_meg = np.concatenate(all_meg, axis=0).astype(np.float64)

scaler_stats = torch.load(SCALER_PATH, map_location="cpu", weights_only=False)
rs_scale = scaler_stats['scale'].clone()
rs_scale[rs_scale == 0] = 1.0
center = scaler_stats['center'].float().to(DEVICE).view(1, 306, 1)
scale  = rs_scale.float().to(DEVICE).view(1, 306, 1)

final_windows = np.zeros((960, 306, 150), dtype=np.float32)
for ep in meta['epoch'].unique():
    group = meta[meta['epoch'] == ep]
    total_len_250hz = group['start_sample'].max() + 250
    sentence_raw = np.zeros((306, total_len_250hz), dtype=np.float64)
    for _, row in group.iterrows():
        sentence_raw[:, row['start_sample']:row['start_sample']+250] = raw_meg[row['index']]
    filtered = mne.filter.filter_data(
        sentence_raw, sfreq=250.0, l_freq=0.1, h_freq=40.0,
        method="iir", iir_params=dict(order=4, ftype="butter"), verbose=False
    )
    downsampled = mne.filter.resample(filtered, down=5, npad="auto", axis=-1, verbose=False)
    for _, row in group.iterrows():
        idx = row['index']
        start_50hz = row['start_sample'] // 5
        win = downsampled[:, start_50hz : start_50hz + 150]
        if win.shape[1] < 150:
            win = np.pad(win, ((0,0), (0, 150 - win.shape[1])), mode="edge")
        final_windows[idx] = win

x = torch.from_numpy(final_windows).float().to(DEVICE)
x = (x - center) / scale
x = (x - x[:, :, :25].mean(dim=-1, keepdim=True)).clamp(-5.0, 5.0)
print(f"    Preprocessed Holdout Tensor Shape: {x.shape}")

# -------------------------------------------------------------
# 3. MODEL FORWARD PASS & SEQUENCE CONTEXTUALIZATION
# -------------------------------------------------------------
print("--> 3. Extracting CNN Representations...")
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

print("--> 4. Sequence Contextualization via 16-Layer Transformer...")
source_col = meta["source"].astype(str).values
epoch_col = meta["epoch"].astype(str).values
seq_uids = np.array([f"{s}_{e}" for s, e in zip(source_col, epoch_col)])
unique_uids, first_indices = np.unique(seq_uids, return_index=True)
unique_uids = unique_uids[np.argsort(first_indices)]

final_embs = torch.zeros_like(cnn_all)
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
# 4. POST-PROCESSING: MARGINAL CALIBRATION + SHERLOCK BIGRAM
# -------------------------------------------------------------
print("--> 5. Applying Marginal Prior Calibration (Gamma = 0.81)...")
priors = raw_probs.mean(axis=0)
cal_probs = raw_probs / (priors ** 0.81 + 1e-9)
cal_probs = cal_probs / cal_probs.sum(axis=1, keepdims=True)

print("--> 6. Applying Sherlock Bigram Grammar (Alpha = 0.0716)...")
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
        combined = (meg_p ** (1 - ALPHA)) * (lm_p ** ALPHA)
        combined /= combined.sum()
        final_probs[idx] = combined
        context_idx = np.argmax(combined)

# -------------------------------------------------------------
# 5. WRITE SUBMISSION FILES & EVALUATE
# -------------------------------------------------------------
print("--> 7. Writing Official Submissions...")
write_submission(path=OUTPUT_RAW, indices=holdout.indices, primary_probs=raw_probs)
write_submission(path=OUTPUT_CALIB, indices=holdout.indices, primary_probs=cal_probs)
write_submission(path=OUTPUT_FINAL, indices=holdout.indices, primary_probs=final_probs)
write_submission(path=OUTPUT_STEALTH, indices=holdout.indices, primary_probs=final_probs)

def print_stats(name, probs):
    preds = [VOCAB[i] for i in np.argmax(probs, axis=-1)]
    top10_sets = [set(np.array(VOCAB)[row.argsort()[::-1][:10]]) for row in probs]
    unique_in_top10 = len(set().union(*top10_sets))
    vc = pd.Series(preds).value_counts()
    print(f"\n--- {name} ---")
    print(f"Unique argmax predictions: {len(vc)} / 50")
    print(f"Unique words across Top-10 sets: {unique_in_top10} / 50")
    print(f"Confidence (mean max prob): {probs.max(axis=-1).mean():.4f}")
    print("Top 10 predicted words:")
    print(vc.head(10))

print_stats("RAW CE-05 STITCHED", raw_probs)
print_stats("CALIBRATED CE-05 (GAMMA 0.81)", cal_probs)
print_stats("FINAL SOTA CE-05 (GAMMA + SHERLOCK) -> ce6.csv", final_probs)
print("\n>>> CE-05 HOLDOUT GENERATION COMPLETE! <<<")
