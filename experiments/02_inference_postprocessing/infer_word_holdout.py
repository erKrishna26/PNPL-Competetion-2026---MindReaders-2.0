#!/usr/bin/env python
import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
WORKSPACE_ROOT = os.environ.get("WORKSPACE_ROOT", str(Path(PNPL_ROOT).parent))
"""
infer_word_holdout.py
=====================
Runs official d'Ascoli model inference on /path/to/pnpl/word_holdout_stitched.pt:
1. Uses official best checkpoint: /path/to/pnpl/pnpl_ashmitaa/best_dascoli_official.ckpt
2. Uses exact same architecture: SimpleConvTimeAgg + 16-layer Transformer + Learned SigLIP Scaling
3. Generates holdout predictions CSV for the 92 clean-stitched word samples
4. Compares predictions with the old 0.67 submission for those exact indices (868 to 959).
"""
import os, sys, re
import torch
import numpy as np
import pandas as pd
from torch.nn.parameter import UninitializedParameter

# Path imports for official dascoli repo
for p in [
    str(WORKSPACE_ROOT) + '/dascoli-word-decoding',
    str(WORKSPACE_ROOT) + '/dascoli-word-decoding/neuralset',
    str(WORKSPACE_ROOT) + '/dascoli-word-decoding/neuraltrain',
    str(PNPL_ROOT) + '/dascoli-word-decoding',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuralset',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuraltrain',
    str(WORKSPACE_ROOT) + '/krishna_pnpl_2026/dascoli-word-decoding',
    str(WORKSPACE_ROOT) + '/krishna_pnpl_2026/dascoli-word-decoding/neuralset',
    str(WORKSPACE_ROOT) + '/krishna_pnpl_2026/dascoli-word-decoding/neuraltrain'
]:
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

try:
    from pnpl.competition import LIBRIBRAIN100_50_WORD_VOCABULARY
except ImportError:
    from sentence_decoding.grids.libribrain100 import LIBRIBRAIN100_50_WORD_VOCABULARY
from neuraltrain.models.simpleconv import SimpleConvTimeAggConfig, SimpleConvTimeAgg
from neuraltrain.models.transformer import TransformerEncoderConfig

DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
torch.set_float32_matmul_precision("high")
print(f"--> Compute device: {DEVICE}")

CHECKPOINT_PATH = str(PNPL_ROOT) + '/pnpl_ashmitaa/best_dascoli_official.ckpt'
POS_PATH        = str(PNPL_ROOT) + '/pnpl_ashmitaa/neuromag_pos_canonical.pt'
EMBEDDINGS_PATH = str(PNPL_ROOT) + '/pnpl_ashmitaa/t5_large_vocab_embeddings.pt'
INPUT_PT        = str(PNPL_ROOT) + '/word_holdout_stitched.pt'

OUTPUT_RAW   = str(PNPL_ROOT) + '/pnpl_ashmitaa/word_holdout_raw.csv'
OUTPUT_CALIB = str(PNPL_ROOT) + '/pnpl_ashmitaa/word_holdout_calib.csv'
OUTPUT_PSEUDO = str(PNPL_ROOT) + '/pnpl_ashmitaa/word_holdout_pseudo_sentence.csv'

VOCAB = LIBRIBRAIN100_50_WORD_VOCABULARY
vocab_idx = {w: i for i, w in enumerate(VOCAB)}
def norm_w(w): return str(w).strip().lower().replace("\u2019", "'").replace("'", "'")

# -------------------------------------------------------------
# 1. LOAD MODEL & CHECKPOINT
# -------------------------------------------------------------
print(f"--> 1. Loading official d'Ascoli Model & Weights from {CHECKPOINT_PATH}...")
channel_pos = torch.load(POS_PATH, map_location=DEVICE, weights_only=False).float()
if channel_pos.shape[-1] > 2: channel_pos = channel_pos[:, :2]

cnn_cfg = SimpleConvTimeAggConfig(
    hidden=160, depth=5, kernel_size=3, dilation_period=5, skip=True,
    glu=2, glu_context=1, initial_linear=512, gelu=True, dropout_input=0.1,
    batch_norm=True, time_agg_out="att", merger=True, merger_channels=270,
    merger_per_subject=True, n_subjects=500, subject_layers=True,
)
backbone = SimpleConvTimeAgg(in_channels=306, out_channels=1024, config=cnn_cfg).to(DEVICE)

# Initialize lazy parameters if any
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
# 2. LOAD STITCHED WORD HOLDOUT DATA
# -------------------------------------------------------------
print(f"--> 2. Loading clean stitched holdout words from: {INPUT_PT}...")
payload = torch.load(INPUT_PT, map_location="cpu", weights_only=False)
x_meg = payload["meg"] # (92, 306, 150)
indices = payload["indices"].numpy() # (92,)
metadata = payload["metadata"]
N = x_meg.shape[0]
print(f"    Input MEG shape: {x_meg.shape}, indices range: [{indices.min()}, {indices.max()}]")

x = x_meg.to(DEVICE)
b_pos = channel_pos.unsqueeze(0).expand(N, -1, -1)
b_subj = torch.zeros(N, dtype=torch.long, device=DEVICE)

# -------------------------------------------------------------
# 3. CNN BACKBONE PASS
# -------------------------------------------------------------
print("--> 3. CNN Feature Extraction...")
cnn_list = []
with torch.no_grad():
    for i in range(0, N, 64):
        out = backbone(x[i:i+64], subject_ids=b_subj[i:i+64], channel_positions=b_pos[i:i+64])
        out = out / out.norm(dim=-1, keepdim=True)
        cnn_list.append(out)
cnn_all = torch.cat(cnn_list, dim=0)
print(f"    CNN embeddings shape: {cnn_all.shape}")

# -------------------------------------------------------------
# 4. TRANSFORMER PASS (STANDALONE & PSEUDO-SENTENCE)
# -------------------------------------------------------------
print("--> 4. Transformer Contextualization...")

# Mode A: Standalone words (length 1, exact official treatment for isolated words)
embs_standalone = torch.zeros_like(cnn_all)
with torch.no_grad():
    for i in range(N):
        seq_in = cnn_all[i:i+1].unsqueeze(0)
        mask = torch.ones(1, 1, dtype=torch.bool, device=DEVICE)
        trans_out = transformer(seq_in, mask=mask).squeeze(0)
        trans_out = trans_out / trans_out.norm(dim=-1, keepdim=True)
        # Official blend for isolated words
        embs_standalone[i] = 0.5 * cnn_all[i] + 0.5 * trans_out.squeeze(0)
embs_standalone = embs_standalone / embs_standalone.norm(dim=-1, keepdim=True)

# Mode B: Pseudo-sentence contextualization (16 pseudo-sentences of 5-6 words)
embs_pseudo = torch.zeros_like(cnn_all)
pseudo_epochs = np.array([m.get("pseudo_epoch", 0) for m in metadata])
unique_pe = np.unique(pseudo_epochs)
with torch.no_grad():
    for pe in unique_pe:
        pe_idx = np.where(pseudo_epochs == pe)[0]
        seq_in = cnn_all[pe_idx].unsqueeze(0)
        mask = torch.ones(1, len(pe_idx), dtype=torch.bool, device=DEVICE)
        trans_out = transformer(seq_in, mask=mask).squeeze(0)
        trans_out = trans_out / trans_out.norm(dim=-1, keepdim=True)
        embs_pseudo[pe_idx] = 0.5 * cnn_all[pe_idx] + 0.5 * trans_out
embs_pseudo = embs_pseudo / embs_pseudo.norm(dim=-1, keepdim=True)

# -------------------------------------------------------------
# 5. LOGITS & PROBABILITIES
# -------------------------------------------------------------
logits_std = torch.matmul(embs_standalone, vocab_matrix.T) * temp_scale + bias
raw_probs = torch.softmax(logits_std, dim=-1).cpu().numpy()

logits_pse = torch.matmul(embs_pseudo, vocab_matrix.T) * temp_scale + bias
pseudo_probs = torch.softmax(logits_pse, dim=-1).cpu().numpy()

# Marginal prior calibration (gamma = 0.81)
priors = raw_probs.mean(axis=0)
cal_probs = raw_probs / (priors ** 0.81 + 1e-9)
cal_probs = cal_probs / cal_probs.sum(axis=1, keepdims=True)

# -------------------------------------------------------------
# 6. SAVE PREDICTIONS CSVS
# -------------------------------------------------------------
def make_csv(path, probs):
    df = pd.DataFrame(probs, columns=VOCAB)
    df.insert(0, "index", indices)
    df.to_csv(path, index=False)
    print(f"Saved: {path} (shape: {df.shape})")

make_csv(OUTPUT_RAW, raw_probs)
make_csv(OUTPUT_CALIB, cal_probs)
make_csv(OUTPUT_PSEUDO, pseudo_probs)

# -------------------------------------------------------------
# 7. COMPARISON WITH 0.67 SUBMISSION FOR INDICES 868 TO 959
# -------------------------------------------------------------
print("\n" + "=" * 70)
print("--> 6. Comparison with Old 0.67 Submission (Rows 868 to 959):")
print("=" * 70)

OLD_67_PATH = str(WORKSPACE_ROOT) + '/krishna_pnpl_2026/my_work_on_dascoli/submission_0.67.csv'
if not os.path.exists(OLD_67_PATH):
    OLD_67_PATH = str(PNPL_ROOT) + '/submission_0.67.csv'

if os.path.exists(OLD_67_PATH):
    df_old = pd.read_csv(OLD_67_PATH)
    old_words_df = df_old[df_old["index"].isin(indices)].sort_values("index")
    old_probs = old_words_df[VOCAB].values

    # Top-1 predictions
    pred_old = [VOCAB[i] for i in old_probs.argmax(axis=-1)]
    pred_new_raw = [VOCAB[i] for i in raw_probs.argmax(axis=-1)]
    pred_new_cal = [VOCAB[i] for i in cal_probs.argmax(axis=-1)]
    pred_new_pse = [VOCAB[i] for i in pseudo_probs.argmax(axis=-1)]

    top1_match_raw = np.mean(np.array(pred_old) == np.array(pred_new_raw)) * 100
    top1_match_cal = np.mean(np.array(pred_old) == np.array(pred_new_cal)) * 100
    top1_match_pse = np.mean(np.array(pred_old) == np.array(pred_new_pse)) * 100

    # Top-10 sets overlap
    top10_old = [set(np.argsort(row)[-10:]) for row in old_probs]
    top10_new_cal = [set(np.argsort(row)[-10:]) for row in cal_probs]
    top10_overlap = np.mean([len(s1.intersection(s2)) for s1, s2 in zip(top10_old, top10_new_cal)])

    print(f"Old 0.67 vs Clean-Stitched Words (N={N}):")
    print(f"  Top-1 Match (Raw):            {top1_match_raw:.2f}%")
    print(f"  Top-1 Match (Calibrated):     {top1_match_cal:.2f}%")
    print(f"  Top-1 Match (Pseudo-Sentence):{top1_match_pse:.2f}%")
    print(f"  Top-10 Overlap (Calibrated):  {top10_overlap:.2f} / 10 words ({top10_overlap*10:.1f}%)")
    print(f"  Average Confidence (Old):     {old_probs.max(axis=-1).mean():.4f}")
    print(f"  Average Confidence (Clean):   {cal_probs.max(axis=-1).mean():.4f}")

    print("\nSample Top-3 Predictions Comparison (First 10 words):")
    for i in range(min(10, N)):
        idx_val = indices[i]
        t3_old = [VOCAB[j] for j in np.argsort(old_probs[i])[-3:][::-1]]
        t3_new = [VOCAB[j] for j in np.argsort(cal_probs[i])[-3:][::-1]]
        print(f"  Index {idx_val:3d}: Old Top-3 = {t3_old} | Clean Top-3 = {t3_new}")
else:
    print(f"Old 0.67 submission not found at {OLD_67_PATH}, skipping comparison.")
    print("Top 10 predicted words (Calibrated):")
    for i in range(min(10, N)):
        t3 = [VOCAB[j] for j in np.argsort(cal_probs[i])[-3:][::-1]]
        print(f"  Index {indices[i]:3d}: Top-3 = {t3}")

print("=" * 70)
print("Done!")
