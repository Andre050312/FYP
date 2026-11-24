"""Read-only subject-balanced spectral audit of the LEAD input chunks."""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'LEAD-Model/dataset/MSU_RepOD_20s'
rows = json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))['subjects']
bands = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
         'beta': (13, 30), 'gamma': (30, 45)}
groups = defaultdict(list)
for row in rows:
    with np.load(DATA / (row['subject_id'] + '.npz')) as f:
        x = f['x']
    # Match LEAD training input: 2 s chunks, per-chunk time normalization.
    chunks = x.reshape(-1, 400, 16)
    chunks = chunks[:min(len(chunks), 80)]
    chunks = (chunks - chunks.mean(axis=1, keepdims=True)) / np.maximum(
        chunks.std(axis=1, keepdims=True), 1e-6)
    freq, psd = welch(chunks, fs=200, axis=1, nperseg=400)
    power = psd.mean(axis=(0, 2))
    total = power[(freq >= 1) & (freq < 45)].sum()
    features = {band: float(power[(freq >= low) & (freq < high)].sum() / total)
                for band, (low, high) in bands.items()}
    groups[(row['source'], row['label'])].append(features)
print('source label n delta theta alpha beta gamma (subject median relative power)')
for (source, label), values in sorted(groups.items()):
    print(source, label, len(values), *[round(float(np.median([v[b] for v in values])), 4)
                                         for b in bands])
