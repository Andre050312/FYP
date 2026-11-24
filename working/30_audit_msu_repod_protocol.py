"""Read-only protocol audit for the MSU/RepOD LEAD comparison."""
import hashlib
import json
import zipfile
from pathlib import Path

import mne
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
manifest = json.loads((ROOT / 'LEAD-Model/dataset/MSU_RepOD_20s/manifest.json').read_text(encoding='utf-8'))
download = json.loads((ROOT / 'downloaded_datasets/MSU_SZ/download_manifest.json').read_text(encoding='utf-8'))
for record in download['files']:
    path = ROOT / 'downloaded_datasets/MSU_SZ' / record['file']
    hasher = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            hasher.update(block)
    digest = hasher.hexdigest()
    with zipfile.ZipFile(path) as archive:
        names = [n for n in archive.namelist() if n.lower().endswith('.eea')]
        assert archive.testzip() is None
    assert digest == record['sha256'] and len(names) == record['recordings']
    print('MSU archive', record['file'], 'files', len(names), 'SHA256 OK')

rows = manifest['subjects']
assert len(rows) == 112 and len({r['subject_id'] for r in rows}) == 112
for source in ('MSU-SZ', 'RepOD-SZ'):
    for label in (0, 1):
        group = [r for r in rows if r['source'] == source and r['label'] == label]
        print(source, 'label', label, 'subjects', len(group), 'windows', sum(r['windows'] for r in group),
              'min/median/max per subject', min(r['windows'] for r in group),
              float(np.median([r['windows'] for r in group])), max(r['windows'] for r in group))
        for r in group:
            with np.load(ROOT / 'LEAD-Model/dataset/MSU_RepOD_20s' / (r['subject_id'] + '.npz')) as f:
                assert f['x'].shape == (r['windows'], 4000, 16) and int(f['label']) == label
assert len(list((ROOT / 'downloaded_datasets/RepOD_raw').glob('*.edf'))) == 28
for name in ('h01.edf', 's01.edf'):
    raw = mne.io.read_raw_edf(ROOT / 'downloaded_datasets/RepOD_raw' / name, preload=False, verbose='ERROR')
    print('RepOD raw', name, 'sampling Hz', raw.info['sfreq'], 'channels', len(raw.ch_names))

for direction in ('MSU-SZ_to_RepOD-SZ', 'RepOD-SZ_to_MSU-SZ'):
    files = list((ROOT / 'output_Test/msu_repod_external' / direction).rglob('metrics.json'))
    assert len(files) == 5
    for path in files:
        m = json.loads(path.read_text(encoding='utf-8'))
        train, val, target = [set(m[key]) for key in ('train_subject_ids', 'val_subject_ids', 'target_subject_ids')]
        assert not (train & val or train & target or val & target)
        expected_target = {r['subject_id'] for r in rows if r['source'] == m['target_source']}
        assert target == expected_target
    print(direction, 'five folds, disjoint train/validation/target IDs: OK')
print('MSU windows predicted from paper protocol: (60-20)/5+1 = 9 per subject')
print('UNRESOLVED: MSU .eea physical unit; exact artifact thresholds; paper RepOD window selection')
