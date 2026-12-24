#!/usr/bin/env python
import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))
"""
stitch_full_holdout_raw.py
==========================
Generates the clean stitched holdout data (both sentence and word) in RAW physical units (Teslas):
1. Sentence holdout (rows 0-867):
   - Stitched by sentence epoch (epochs 0-155) into continuous recordings at 250 Hz.
   - Filtered with 4th-order zero-phase Butterworth IIR bandpass (0.1 - 40.0 Hz).
   - Resampled from 250 Hz -> 50 Hz (down=5).
   - Sliced into 150-sample (3.0s) windows at start_sample // 5 (edge padded if < 150).
   - Cleanly separated from isolated words so no epoch collisions occur.
2. Word holdout (rows 868-959):
   - Stitched sequentially into a continuous 92-second MEG stream at 250 Hz.
   - Filtered with 4th-order zero-phase Butterworth IIR bandpass (0.1 - 40.0 Hz).
   - Resampled from 250 Hz -> 50 Hz (down=5).
   - Sliced into 150-sample (3.0s) windows starting at i * 50 (edge padded if < 150).
3. NO NORMALIZATION:
   - NO RobustScaler ((x - center) / scale).
   - NO baseline subtraction (x - x[:, :, :25].mean()).
   - NO clamping ([-5.0, 5.0]).
   - Retained in pure raw physical MEG units (Teslas).
4. Outputs:
   - Full holdout file: holdout_stitched_raw.pt (960, 306, 150)
   - Word holdout file: word_holdout_stitched_raw.pt (92, 306, 150)
"""
import sys, os
from pathlib import Path

for p in [
    str(PNPL_ROOT) + '/dascoli-word-decoding',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuralset',
    str(PNPL_ROOT) + '/dascoli-word-decoding/neuraltrain',
]:
    if p not in sys.path and os.path.exists(p):
        sys.path.insert(0, p)

import mne
import numpy as np
import pandas as pd
import torch
from pnpl.competition import LibriBrainCompetitionHoldout

def main():
    print("=" * 70)
    print("--> 1. Loading LibriBrain Competition Holdout (track='deep')...")
    print("=" * 70)
    holdout = LibriBrainCompetitionHoldout(track="deep")
    meta = pd.DataFrame(holdout.metadata)
    total_samples = len(meta)
    print(f"    Loaded metadata for {total_samples} samples.")

    sentence_meta = meta[meta["source"] == "sentence"].copy()
    word_meta = meta[meta["source"] == "word"].copy()
    n_sentences = len(sentence_meta)
    n_words = len(word_meta)
    print(f"    Sentence samples: {n_sentences} (indices {sentence_meta['index'].min()} to {sentence_meta['index'].max()})")
    print(f"    Word samples:     {n_words} (indices {word_meta['index'].min()} to {word_meta['index'].max()})")

    print("--> 2. Extracting raw 250 Hz MEG windows...")
    all_meg = []
    for meg, _ in holdout.iter_windows(batch_size=64):
        all_meg.append(meg if isinstance(meg, np.ndarray) else meg.numpy())
    raw_meg = np.concatenate(all_meg, axis=0).astype(np.float64)
    print(f"    raw_meg shape: {raw_meg.shape}, range: [{raw_meg.min():.4e}, {raw_meg.max():.4e}] Teslas")

    final_windows = np.zeros((total_samples, 306, 150), dtype=np.float32)

    # -------------------------------------------------------------
    # 3. SENTENCE STITCHING (Rows 0-867)
    # -------------------------------------------------------------
    print("=" * 70)
    print("--> 3. Stitching Sentence Epochs (Continuous Filtering & Downsampling)...")
    print("=" * 70)
    sentence_epochs = sorted(sentence_meta["epoch"].unique())
    print(f"    Total unique sentence epochs: {len(sentence_epochs)} (epochs {sentence_epochs[0]} to {sentence_epochs[-1]})")

    for ep in sentence_epochs:
        group = sentence_meta[sentence_meta["epoch"] == ep]
        total_len_250hz = int(group["start_sample"].max() + 250)
        sentence_raw = np.zeros((306, total_len_250hz), dtype=np.float64)
        for _, row in group.iterrows():
            idx = int(row["index"])
            start_s = int(row["start_sample"])
            sentence_raw[:, start_s : start_s + 250] = raw_meg[idx]

        filtered = mne.filter.filter_data(
            sentence_raw, sfreq=250.0, l_freq=0.1, h_freq=40.0,
            method="iir", iir_params=dict(order=4, ftype="butter"), verbose=False
        )
        downsampled = mne.filter.resample(filtered, down=5, npad="auto", axis=-1, verbose=False).astype(np.float32)

        for _, row in group.iterrows():
            idx = int(row["index"])
            start_50hz = int(row["start_sample"]) // 5
            win = downsampled[:, start_50hz : start_50hz + 150]
            if win.shape[1] < 150:
                win = np.pad(win, ((0, 0), (0, 150 - win.shape[1])), mode="edge")
            final_windows[idx] = win

    print(f"    Finished stitching {n_sentences} sentence windows.")
    sent_slice = final_windows[:n_sentences]
    print(f"    Sentence windows range: [{sent_slice.min():.4e}, {sent_slice.max():.4e}] Teslas, mean: {sent_slice.mean():.4e}, std: {sent_slice.std():.4e}")

    # -------------------------------------------------------------
    # 4. WORD STITCHING (Rows 868-959)
    # -------------------------------------------------------------
    print("=" * 70)
    print(f"--> 4. Stitching {n_words} Isolated Words into Continuous {n_words}.0s MEG...")
    print("=" * 70)
    word_indices = word_meta["index"].tolist()
    # Concatenate all word trials along time axis: (306, N_words * 250)
    continuous_word_raw = np.concatenate([raw_meg[idx] for idx in word_indices], axis=-1)
    print(f"    Continuous raw word stream shape: {continuous_word_raw.shape} ({continuous_word_raw.shape[1]/250.0:.1f} seconds)")

    filtered_word = mne.filter.filter_data(
        continuous_word_raw, sfreq=250.0, l_freq=0.1, h_freq=40.0,
        method="iir", iir_params=dict(order=4, ftype="butter"), verbose=False
    )
    downsampled_word = mne.filter.resample(filtered_word, down=5, npad="auto", axis=-1, verbose=False).astype(np.float32)
    print(f"    Downsampled word stream shape: {downsampled_word.shape} ({downsampled_word.shape[1]} samples at 50 Hz)")

    word_windows = np.zeros((n_words, 306, 150), dtype=np.float32)
    for i, idx in enumerate(word_indices):
        start_50hz = i * 50
        win = downsampled_word[:, start_50hz : start_50hz + 150]
        if win.shape[1] < 150:
            win = np.pad(win, ((0, 0), (0, 150 - win.shape[1])), mode="edge")
        word_windows[i] = win
        final_windows[idx] = win

    print(f"    Finished stitching {n_words} word windows.")
    print(f"    Word windows range: [{word_windows.min():.4e}, {word_windows.max():.4e}] Teslas, mean: {word_windows.mean():.4e}, std: {word_windows.std():.4e}")

    # -------------------------------------------------------------
    # 5. INTEGRITY VERIFICATION
    # -------------------------------------------------------------
    print("=" * 70)
    print("--> 5. Full Holdout Integrity & Consistency Verification...")
    print("=" * 70)
    assert not np.isnan(final_windows).any(), "ERROR: NaNs detected in final_windows!"
    assert not np.isinf(final_windows).any(), "ERROR: Infs detected in final_windows!"
    assert np.array_equal(final_windows[n_sentences:], word_windows), "ERROR: Word windows do not match final_windows!"
    print(f"    Total windows shape: {final_windows.shape}")
    print(f"    Full range:          [{final_windows.min():.4e}, {final_windows.max():.4e}] Teslas")
    print(f"    Overall mean:        {final_windows.mean():.4e} Teslas")
    print(f"    Overall std:         {final_windows.std():.4e} Teslas")
    print(f"    Normalization:       NONE (Unnormalized raw physical units)")

    # -------------------------------------------------------------
    # 6. SAVING FILES
    # -------------------------------------------------------------
    print("=" * 70)
    print("--> 6. Saving Unnormalized Stitched Artifacts...")
    print("=" * 70)

    meta_list = holdout.metadata
    indices_tensor = torch.tensor(meta["index"].values, dtype=torch.int64)

    # Full holdout payload
    full_payload = {
        "meg": torch.from_numpy(final_windows),
        "metadata": meta_list,
        "indices": indices_tensor,
        "source": meta["source"].tolist(),
        "preprocessing": {
            "sentence_stitching": "continuous_epoch_reconstructed",
            "word_stitching": "continuous_sequential_stream_92s",
            "filter": {"type": "butterworth_iir", "order": 4, "low_hz": 0.1, "high_hz": 40.0},
            "downsampling": "250 Hz -> 50 Hz (down=5)",
            "window_duration_seconds": 3.0,
            "window_samples": 150,
            "normalization": "none (raw physical units in Teslas)",
            "sentence_rows": f"0 to {n_sentences - 1}",
            "word_rows": f"{n_sentences} to {total_samples - 1}",
        }
    }

    # Word-only payload
    word_meta_list = [meta_list[i] for i in word_indices]
    word_payload = {
        "meg": torch.from_numpy(word_windows),
        "metadata": word_meta_list,
        "indices": torch.tensor(word_indices, dtype=torch.int64),
        "source": "word",
        "preprocessing": {
            "stitching": "continuous_sequential_stream_92s",
            "filter": {"type": "butterworth_iir", "order": 4, "low_hz": 0.1, "high_hz": 40.0},
            "downsampling": "250 Hz -> 50 Hz (down=5)",
            "window_duration_seconds": 3.0,
            "window_samples": 150,
            "normalization": "none (raw physical units in Teslas)",
            "num_words": n_words,
        }
    }

    out_paths = [
        (str(PNPL_ROOT) + '/holdout_stitched_raw.pt', full_payload),
        (str(PNPL_ROOT) + '/pnpl_ashmitaa/holdout_stitched_raw.pt', full_payload),
        (str(PNPL_ROOT) + '/word_holdout_stitched_raw.pt', word_payload),
        (str(PNPL_ROOT) + '/pnpl_ashmitaa/word_holdout_stitched_raw.pt', word_payload),
    ]

    for path_str, payload in out_paths:
        p = Path(path_str)
        p.parent.mkdir(parents=True, exist_ok=True)
        torch.save(payload, p)
        sz_mb = p.stat().st_size / (1024 * 1024)
        print(f"    Saved: {path_str:55s} ({sz_mb:.2f} MB)")

    print("\n[SUCCESS] All unnormalized stitched holdout datasets created and verified successfully!")

if __name__ == "__main__":
    main()
