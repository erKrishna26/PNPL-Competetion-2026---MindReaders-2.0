import os
from pathlib import Path
PNPL_ROOT = os.environ.get("PNPL_ROOT", str(Path.home() / "pnpl"))

import numpy as np
import pandas as pd

val_logits = np.load(str(PNPL_ROOT) + '/pnpl_ashmitaa/val_aligned_logits.npy')
with open(str(PNPL_ROOT) + '/pnpl_ashmitaa/val_aligned_words.txt') as f:
    valid_words = [line.strip() for line in f]

VOCAB = ['is', 'the', 'a', 'to', 'it', 'i', 'not', 'was', 'we', 'be', 'he', 'that', 'have', 'this', 'they', 'of', 'there', 'and', 'are', 'in', 'but', 'will', 'so', 'all', 'my', 'for', 'she', 'were', 'any', 'really', 'at', 'out', 'our', 'am', 'its', 'had', 'him', 'an', 'very', 'has', 'do', 'can', 'time', 'think', 'good', 'always', 'new', 'people', 'as', 'on']
VOCAB_TO_IDX = {w: i for i, w in enumerate(VOCAB)}
true_indices = [VOCAB_TO_IDX[w] for w in valid_words]
N = len(true_indices)

raw_probs = np.exp(val_logits - val_logits.max(axis=1, keepdims=True))
raw_probs = raw_probs / raw_probs.sum(axis=1, keepdims=True)

def score(probs):
    top10 = np.argsort(-probs, axis=1)[:, :10]
    hits = [int(true_indices[i] in top10[i]) for i in range(N)]
    df = pd.DataFrame({'word': valid_words, 'hit': hits})
    pw = df.groupby('word')['hit'].mean()
    return pw.mean() * 100, pw

priors = raw_probs.mean(axis=0)

print('--- SWEEPING GAMMA FROM 0.0 TO 0.8 IN STEPS OF 0.05 ---')
best_m = 0
best_g = 0
for g in np.linspace(0.0, 0.8, 17):
    if g == 0:
        p = raw_probs
    else:
        p = raw_probs / (priors ** g + 1e-9)
        p = p / p.sum(axis=1, keepdims=True)
    m, pw = score(p)
    print(f'Gamma {g:.2f}: Macro={m:.3f}% | a={pw.get("a", 0)*100:.1f}%, the={pw.get("the", 0)*100:.1f}%, good={pw.get("good", 0)*100:.1f}%, she={pw.get("she", 0)*100:.1f}%')
    if m > best_m:
        best_m = m; best_g = g

print(f'\nBEST GAMMA: {best_g:.2f} with Macro BAcc@10 = {best_m:.3f}%!')
