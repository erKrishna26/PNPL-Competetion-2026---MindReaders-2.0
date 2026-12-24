import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
import os, sys, time, copy, types
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

os.environ["CUDA_VISIBLE_DEVICES"] = "1"
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

for p in [
    str(PNPL_ROOT) + '/dascoli-word-decoding',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuralset',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuraltrain'
]:
    if p not in sys.path: sys.path.insert(0, p)

if "kenlm" not in sys.modules:
    _k = types.ModuleType("kenlm")
    _k.State = object; _k.Model = object
    sys.modules["kenlm"] = _k

import neuralset as ns
from sentence_decoding.grids.libribrain100 import updated_config, LIBRIBRAIN100_50_WORD_VOCABULARY
import sentence_decoding.main as sd_main
from neuraltrain.models.simpleconv import SimpleConvTimeAggConfig, SimpleConvTimeAgg
from neuraltrain.models.transformer import TransformerEncoderConfig

DATA_PATH = str(PNPL_ROOT) + '/libribrain_data/deep_track'
CACHE_DIR = Path(str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli/work_09.10.2026/runs_dascoli_fresh/cache')
FEATURE_CACHE = Path(str(PNPL_ROOT) + '/krishna_pnpl/working_with_dascoli/work_09.10.2026/runs_msnn_fresh/cache/sentence_decoding')

CKPT_PATH = str(PNPL_ROOT) + '/pnpl_ashmitaa/best_dascoli_official.ckpt'
POS_PATH = str(PNPL_ROOT) + '/pnpl_ashmitaa/neuromag_pos_canonical.pt'
EMB_PATH = str(PNPL_ROOT) + '/pnpl_ashmitaa/t5_large_vocab_embeddings.pt'

VOCAB = LIBRIBRAIN100_50_WORD_VOCABULARY
def norm_w(w): return str(w).strip().lower().replace("’", "'").replace("'", "")
VOCAB_TO_IDX = {norm_w(w): i for i, w in enumerate(VOCAB)}

raw_embs = torch.load(EMB_PATH, map_location=DEVICE, weights_only=False)
lookup = {norm_w(k): v.float() for k, v in raw_embs.items()}
for k, v in raw_embs.items(): lookup.setdefault(norm_w(k).replace("'", ""), v.float())
W = torch.stack([lookup[norm_w(w)] / lookup[norm_w(w)].norm(dim=-1, keepdim=True) for w in VOCAB]).to(DEVICE)

channel_pos = torch.load(POS_PATH, map_location=DEVICE, weights_only=False).float()
if channel_pos.shape[-1] > 2: channel_pos = channel_pos[:, :2]

cnn_cfg = SimpleConvTimeAggConfig(
    hidden=160, depth=5, kernel_size=3, dilation_period=5, skip=True,
    glu=2, glu_context=1, initial_linear=512, gelu=True, dropout_input=0.1,
    batch_norm=True, time_agg_out="att", merger=True, merger_channels=270,
    merger_per_subject=True, n_subjects=500, subject_layers=True,
)
backbone = SimpleConvTimeAgg(in_channels=306, out_channels=1024, config=cnn_cfg).to(DEVICE)
with torch.no_grad():
    _ = backbone(torch.zeros(1, 306, 150, device=DEVICE),
                 subject_ids=torch.zeros(1, dtype=torch.long, device=DEVICE),
                 channel_positions=channel_pos.unsqueeze(0))

trans_cfg = TransformerEncoderConfig(depth=16, heads=16, attn_dropout=0.1, ff_dropout=0.0,
                                     use_scalenorm=True, rotary_pos_emb=True, scale_residual=True, resi_dual=True)
transformer = trans_cfg.build(dim=1024).to(DEVICE)

checkpoint = torch.load(CKPT_PATH, map_location='cpu', weights_only=False)
model_sd = {k.replace("model.", ""): v for k, v in checkpoint['state_dict'].items() if k.startswith("model.")}
trans_sd = {k.replace("transformer.", ""): v for k, v in checkpoint['state_dict'].items() if k.startswith("transformer.")}
backbone.load_state_dict(model_sd, strict=True)
transformer.load_state_dict(trans_sd, strict=True)
backbone.eval()
transformer.eval()

temp_scale = torch.exp(torch.tensor(checkpoint['state_dict']['loss.temperature'].item())).to(DEVICE)
bias = torch.tensor(checkpoint['state_dict']['loss.bias'].item()).to(DEVICE)

cfg = copy.deepcopy(updated_config)
cfg["infra"].update(workdir=None, cluster=None, mode="force", folder="/tmp/val_eval_fast", gpus_per_node=1)
cfg["use_wandb"] = False
cfg["cache"] = str(CACHE_DIR)
cfg["use_transformer"] = True
cfg.pop("reload_checkpoint", None)

d = cfg["data"]
d.update(cache=str(CACHE_DIR), data_path=str(DATA_PATH),
         query="subject == 'LibriBrain100/0'", start=0.0, duration=3.0,
         batch_size=256, batch_size_eval=256, num_workers=8)
d["neuro"]["infra"]["folder"] = str(FEATURE_CACHE)
d["feature"]["infra"]["folder"] = str(FEATURE_CACHE)

exp = sd_main.Experiment(**cfg)
events = exp.data.get_events()
neuro_type = exp.data.neuro.event_type.__name__
exp.data.feature.prepare(events)
exp.data.neuro.prepare(events)
subject_id = ns.features.LabelEncoder(event_types=neuro_type, event_field="subject")
subject_id.prepare(events)
subject_id.__class__.event_type = getattr(ns.events, neuro_type)
channel_positions = ns.features.ChannelPositions(meg=exp.data.neuro)
events = channel_positions.prepare(events)

features = {"neuro": exp.data.neuro, "feature": exp.data.feature, "subject_id": subject_id, "channel_positions": channel_positions}
is_trigger = events.type == exp.data.event_type
dataset_name = exp.data.dataset[0] if isinstance(exp.data.dataset, list) else exp.data.dataset
val_segments = events.ns.list_segments(
    is_trigger & (events.split == "val") & (events.study == dataset_name),
    start=exp.data.start, duration=exp.data.duration
)

def _slim(collate):
    def fn(batches):
        out = collate(batches)
        for seg in out.segments: seg.events = None; seg._event_list = None
        return out
    return fn

val_dataset = ns.SegmentDataset(features, val_segments, remove_incomplete_segments=True)
val_loader = DataLoader(val_dataset, batch_size=256, collate_fn=_slim(val_dataset.collate_fn), num_workers=8, prefetch_factor=2)

print("--> Extracting and properly aligning validation logits...")
valid_logits_list = []
valid_words_list = []

with torch.no_grad():
    for batch in val_loader:
        neuro = batch.data["neuro"].to(DEVICE)
        B = neuro.shape[0]
        b_pos = channel_pos.unsqueeze(0).expand(B, -1, -1)
        b_subj = torch.zeros(B, dtype=torch.long, device=DEVICE)
        sentence_uids = np.array([f"{s._trigger['sequence_id']}_{s._trigger['timeline']}" for s in batch.segments])

        cnn = backbone(neuro, subject_ids=b_subj, channel_positions=b_pos)
        cnn = cnn / cnn.norm(dim=-1, keepdim=True)

        unique_uids, sentence_idx = np.unique(sentence_uids, return_index=True)
        unique_uids = unique_uids[np.argsort(sentence_idx)]
        grouped = [torch.stack([cnn[i] for i in np.where(sentence_uids == uid)[0]]) for uid in unique_uids]
        max_len = max([len(y) for y in grouped])
        t_in = torch.zeros(len(grouped), max_len, 1024, device=DEVICE)
        mask = torch.zeros(len(grouped), max_len, device=DEVICE)
        for i, y in enumerate(grouped):
            t_in[i, :len(y)] = y; mask[i, :len(y)] = 1
        t_out = transformer(t_in, mask=mask.bool())

        final = torch.zeros_like(cnn)
        for i, uid in enumerate(unique_uids):
            idx = np.where(seq_ids := sentence_uids == uid)[0]
            for j_pos, j_idx in enumerate(idx):
                final[j_idx] = t_out[i, j_pos] if len(idx) > 1 else 0.5 * cnn[j_idx] + 0.5 * t_out[i, j_pos]
        final = final / final.norm(dim=-1, keepdim=True)
        logits = (final @ W.T) * temp_scale + bias
        logits_cpu = logits.cpu().numpy()

        # PROPER ROW-BY-ROW ALIGNMENT:
        for i, seg in enumerate(batch.segments):
            w = norm_w(seg._trigger["text"])
            if w in VOCAB_TO_IDX:
                valid_words_list.append(w)
                valid_logits_list.append(logits_cpu[i])

val_logits = np.stack(valid_logits_list, axis=0) # [3058, 50]
true_indices = [VOCAB_TO_IDX[w] for w in valid_words_list]
N = len(true_indices)
print(f"--> Successfully aligned {N} validation sample logits!")

def compute_macro_bacc(probs):
    top10_idx = np.argsort(-probs, axis=1)[:, :10]
    hits = [int(true_indices[i] in top10_idx[i]) for i in range(N)]
    df_h = pd.DataFrame({"word": valid_words_list, "hit": hits})
    per_w = df_h.groupby("word")["hit"].mean()
    return per_w.mean() * 100, per_w

raw_probs = np.exp(val_logits - val_logits.max(axis=1, keepdims=True))
raw_probs = raw_probs / raw_probs.sum(axis=1, keepdims=True)

base_macro, pw_base = compute_macro_bacc(raw_probs)
print(f"\n=================================================================")
print(f"BASELINE RAW MACRO BAcc@10: {base_macro:.2f}%")
print(f"  'a' (count={valid_words_list.count('a')}):   recall = {pw_base.get('a', 0)*100:.2f}%")
print(f"  'the' (count={valid_words_list.count('the')}): recall = {pw_base.get('the', 0)*100:.2f}%")
print(f"=================================================================")

# 1. Sweep Gamma Prior Calibration
print("\n--- 1. Testing Marginal Prior Calibration (Gamma Sweep) ---")
best_gamma = None
best_gamma_acc = 0.0
for gamma in [0.0, 0.2, 0.4, 0.6, 0.81, 1.0]:
    if gamma == 0:
        cp = raw_probs
    else:
        priors = raw_probs.mean(axis=0)
        cp = raw_probs / (priors ** gamma + 1e-9)
        cp = cp / cp.sum(axis=1, keepdims=True)
    m, pw = compute_macro_bacc(cp)
    print(f"Gamma = {gamma:.2f} -> Macro BAcc@10 = {m:.2f}% | 'a': {pw.get('a', 0)*100:.1f}%, 'the': {pw.get('the', 0)*100:.1f}%")
    if m > best_gamma_acc:
        best_gamma_acc = m
        best_gamma = gamma

# 2. Testing Frequency-Equalized Rebalancing
print("\n--- 2. Testing Frequency-Equalized Multipliers on Top of Gamma ---")
# Count how often each word currently appears in Top-10
top10_current = np.argsort(-raw_probs, axis=1)[:, :10]
word_counts = pd.Series([VOCAB[idx] for row in top10_current for idx in row]).value_counts()
print("Top 3 most frequent in Top-10:", word_counts.head(3).to_dict())
print("Bottom 3 least frequent in Top-10:", word_counts.tail(3).to_dict())

# Under-represented words weighting:
priors = raw_probs.mean(axis=0)
calib_base = raw_probs / (priors ** 0.81 + 1e-9)
calib_base = calib_base / calib_base.sum(axis=1, keepdims=True)

# Test boosting starved words by factor
starved_list = ['a', 'the', 'am', 'an', 'on', 'as', 'she', 'be', 'are', 'to']
starved_indices = [VOCAB_TO_IDX[w] for w in starved_list if w in VOCAB_TO_IDX]

for boost in [1.05, 1.10, 1.15, 1.20, 1.30, 1.50]:
    cp = calib_base.copy()
    cp[:, starved_indices] *= boost
    cp = cp / cp.sum(axis=1, keepdims=True)
    m, pw = compute_macro_bacc(cp)
    delta = m - 69.22
    print(f"Starved Boost {boost:.2f}x -> Macro BAcc@10 = {m:.2f}% (Delta: {delta:+.2f}%) | 'a': {pw.get('a', 0)*100:.1f}%, 'the': {pw.get('the', 0)*100:.1f}%")

# Save aligned logits to file on server for rapid testing
np.save(str(PNPL_ROOT) + '/pnpl_ashmitaa/val_aligned_logits.npy', val_logits)
with open(str(PNPL_ROOT) + '/pnpl_ashmitaa/val_aligned_words.txt', "w") as f:
    f.write("\n".join(valid_words_list))
print("\nSaved aligned validation cache for instant zero-GPU parameter sweeps!")
