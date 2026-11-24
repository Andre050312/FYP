"""Read-only audit of MSU/RepOD signal scale and first-round predictions."""
import csv
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'LEAD-Model/dataset/MSU_RepOD_20s'
meta = json.loads((DATA / 'manifest.json').read_text(encoding='utf-8'))
groups = defaultdict(list)
for row in meta['subjects']:
    with np.load(DATA / (row['subject_id'] + '.npz')) as file:
        x = file['x']
        if int(file['label']) != row['label'] or x.shape[1:] != (4000, 16):
            raise ValueError(row['subject_id'])
        # Per-subject values avoid favoring the longer RepOD recordings.
        groups[(row['source'], row['label'])].append((row['windows'],
            float(np.median(np.abs(x))), float(np.percentile(np.abs(x), 99)),
            float(np.max(np.abs(x))), float(np.median(np.std(x.reshape(-1, 400, 16), axis=1)))))
print('PROCESSED source label subjects windows_med abs_median_uv abs_p99_uv abs_max_uv chunk_std_med_uv')
for key, values in sorted(groups.items()):
    a = np.array(values)
    print(*key, len(a), *[round(float(v), 3) for v in np.median(a, axis=0)])

print('RAW representative files, amplitudes in presumed microvolts')
for archive, label in [('norm.zip', 0), ('sch.zip', 1)]:
    with zipfile.ZipFile(ROOT / 'downloaded_datasets/MSU_SZ' / archive) as z:
        name = sorted(n for n in z.namelist() if n.lower().endswith('.eea'))[0]
        x = np.fromstring(z.read(name).decode('ascii'), sep=' ')
        print('MSU', label, name, 'median_abs', np.median(np.abs(x)), 'p99_abs', np.percentile(np.abs(x), 99), 'max_abs', np.max(np.abs(x)))
for name in ('h01.edf', 's01.edf'):
    raw = mne.io.read_raw_edf(ROOT / 'downloaded_datasets/RepOD_raw' / name, preload=False, verbose='ERROR')
    x = raw.get_data(picks=[0]) * 1e6
    print('RepOD', name, 'channel', raw.ch_names[0], 'median_abs', np.median(np.abs(x)), 'p99_abs', np.percentile(np.abs(x), 99), 'max_abs', np.max(np.abs(x)))

results = ROOT / 'output_Test/msu_repod_finetune_round1'
print('PREDICTIONS mode direction fold mean_p_HC mean_p_SZ predicted_SZ_rate_HC predicted_SZ_rate_SZ')
for path in sorted(results.rglob('external_subject_predictions.csv')):
    with path.open(encoding='utf-8-sig', newline='') as f:
        rows = list(csv.DictReader(f))
    if len(rows) not in (28, 84):
        raise ValueError(path)
    by_label = [[float(r['p_sz']) for r in rows if int(r['label']) == k] for k in (0, 1)]
    print(path.parts[-4], path.parts[-3], path.parts[-2].split('_')[1],
          *[round(float(np.mean(v)), 3) for v in by_label],
          *[round(float(np.mean(np.array(v) >= 0.5)), 3) for v in by_label])
