"""MSU->RepOD feature bridge: 20 s EEG descriptors and source-only model selection.

This is not the paper's CWT/TOA-FSH system. Target subjects are used only
for final evaluation. One run per source fold; no target-based tuning.
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
BASIC_PIPELINE = 'msu_repod_lead_20s_5s_200hz_v1'
CHANNELS = ['F7', 'F3', 'F4', 'F8', 'T7', 'C3', 'Cz', 'C4', 'T8',
            'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'O2']
SOURCES = ('MSU-SZ', 'RepOD-SZ')
BANDS = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))


def folds(rows, seed):
    rng = np.random.default_rng(seed)
    classes = {label: [r for r in rows if r['label'] == label] for label in (0, 1)}
    chunks = {label: np.array_split(rng.permutation(len(group)), 5)
              for label, group in classes.items()}
    return [[classes[label][i] for label in (0, 1) for i in chunks[label][fold]]
            for fold in range(5)]


def descriptors(windows):
    """Return one 20 s feature row per window; average over common electrodes."""
    x = np.asarray(windows, dtype=np.float64)
    freq, psd = welch(x, fs=200, nperseg=800, axis=1)
    band = np.stack([psd[:, (freq >= lo) & (freq < hi), :].sum(axis=1)
                     for lo, hi in BANDS], axis=1)
    total = band.sum(axis=1, keepdims=True).clip(min=1e-12)
    relative = band / total
    mean_relative = relative.mean(axis=2)
    ratios = np.stack((band[:, 1] / band[:, 2].clip(min=1e-12),
                       band[:, 2] / band[:, 3].clip(min=1e-12),
                       (band[:, 0] + band[:, 1]) / band[:, 2].clip(min=1e-12)), axis=1)
    ratios = np.log1p(ratios).mean(axis=2)
    spectral_entropy = -(relative * np.log(relative.clip(min=1e-12))).sum(axis=1).mean(axis=1, keepdims=True)
    std = np.log1p(x.std(axis=1)).mean(axis=1, keepdims=True)
    line = np.log1p(np.abs(np.diff(x, axis=1)).mean(axis=1)).mean(axis=1, keepdims=True)
    features = np.concatenate((mean_relative, ratios, spectral_entropy, std, line), axis=1)
    if not np.isfinite(features).all():
        raise ValueError('Nonfinite descriptors')
    return features.astype(np.float32)


def predict_subjects(model, rows, feature_cache):
    out = []
    for row in rows:
        p = model.predict_proba(feature_cache[row['subject_id']])[:, 1]
        out.append({'subject_id': row['subject_id'], 'label': row['label'],
                    'p_sz': float(p.mean()), 'windows_evaluated': len(p)})
    return out


def metrics(rows):
    y = np.array([r['label'] for r in rows])
    p = np.array([r['p_sz'] for r in rows])
    return {'subjects': len(rows), 'balanced_accuracy': float(balanced_accuracy_score(y, p >= 0.5)),
            'auroc': float(roc_auc_score(y, p))}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--train-source', choices=SOURCES, default='MSU-SZ')
    p.add_argument('--fold', type=int, choices=range(5), required=True)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--data-root', type=Path, default=ROOT / 'LEAD-Model/dataset/MSU_RepOD_20s')
    p.add_argument('--output-root', type=Path, default=ROOT / 'output_Test/msu_repod_feature_bridge_v1')
    p.add_argument('--check-data', action='store_true')
    args = p.parse_args()
    meta = json.loads((args.data_root / 'manifest.json').read_text(encoding='utf-8'))
    if meta['pipeline_id'] != BASIC_PIPELINE or meta['channels'] != CHANNELS:
        raise ValueError('Use the original common 16-channel dataset')
    target_source = next(s for s in SOURCES if s != args.train_source)
    source = [r for r in meta['subjects'] if r['source'] == args.train_source]
    target = [r for r in meta['subjects'] if r['source'] == target_source]
    blocks = folds(source, args.seed)
    val = blocks[args.fold]
    train = [r for i, block in enumerate(blocks) if i != args.fold for r in block]
    ids = [set(r['subject_id'] for r in group) for group in (train, val, target)]
    if ids[0] & ids[1] or ids[0] & ids[2] or ids[1] & ids[2]:
        raise RuntimeError('Subject leakage')
    print(f'{args.train_source}: train={len(train)}, val={len(val)}; unseen {target_source}={len(target)}')
    if args.check_data:
        print('Split checked; no features or model generated.')
        return

    cache = {}
    for row in train + val + target:
        with np.load(args.data_root / (row['subject_id'] + '.npz')) as f:
            if int(f['label']) != row['label']:
                raise ValueError(row['subject_id'])
            cache[row['subject_id']] = descriptors(f['x'])
    # Every source subject contributes at most nine 20-second windows, keeping
    # source training balanced by subject without touching target labels.
    x_train = np.concatenate([cache[r['subject_id']] for r in train])
    y_train = np.concatenate([np.full(len(cache[r['subject_id']]), r['label']) for r in train])
    candidates = {
        'logreg_C0.1': make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=2000, random_state=args.seed)),
        'logreg_C1': make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=2000, random_state=args.seed)),
        'knn_3': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=3)),
        'knn_7': make_pipeline(StandardScaler(), KNeighborsClassifier(n_neighbors=7)),
    }
    candidates_val = {}
    for name, model in candidates.items():
        model.fit(x_train, y_train)
        candidates_val[name] = metrics(predict_subjects(model, val, cache))['auroc']
    best_name = max(candidates_val, key=candidates_val.get)
    best = candidates[best_name]
    val_predictions = predict_subjects(best, val, cache)
    target_predictions = predict_subjects(best, target, cache)
    run = (args.output_root / f'{args.train_source}_to_{target_source}' /
           f'seed{args.seed}_fold{args.fold}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}')
    run.mkdir(parents=True, exist_ok=False)
    write_csv(run / 'source_val_subject_predictions.csv', val_predictions)
    write_csv(run / 'external_subject_predictions.csv', target_predictions)
    result = {'protocol': 'source-only subject-stratified 5-fold; target fully unseen until final evaluation',
              'feature_kind': '20s Welch relative band power, ratios, entropy and time statistics',
              'train_source': args.train_source, 'target_source': target_source,
              'seed': args.seed, 'fold': args.fold, 'chosen_model': best_name,
              'candidate_source_val_auroc': candidates_val,
              'train_subject_ids': sorted(ids[0]), 'val_subject_ids': sorted(ids[1]),
              'target_subject_ids': sorted(ids[2]),
              'validation': metrics(val_predictions),
              'external_fixed_0.5': metrics(target_predictions)}
    (run / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'Chosen on source validation: {best_name}; target metrics: {result["external_fixed_0.5"]}')
    print(f'Saved {run}')


if __name__ == '__main__':
    main()
