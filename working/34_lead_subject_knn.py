"""Replace the LEAD classifier with source-trained subject-level k-NN.

Uses an existing LEAD checkpoint. MSU train subjects fit scaler/PCA/k-NN;
MSU validation subjects select k; RepOD is untouched until final evaluation.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

BASE = importlib.import_module('19_train_msu_repod_lead')
ROOT = Path(__file__).resolve().parents[1]


def features(model, x):
    rates = torch.full((len(x),), 200.0, device=x.device)
    tokens = model.embedding(x, rates)
    tokens, _, _ = model.encoder(tokens, attn_mask=None)
    channel_cls = tokens.reshape(len(x), 16, -1, tokens.shape[-1])[:, :, -1]
    return F.gelu(channel_cls).flatten(1)


def subject_features(model, rows, data_root, device, max_windows, chunk_seconds):
    vectors = {}
    model.eval()
    with torch.inference_mode():
        for row in rows:
            x, label = BASE.load_subject(data_root / (row['subject_id'] + '.npz'),
                                         chunk_seconds=chunk_seconds)
            if label != row['label']:
                raise ValueError(row['subject_id'])
            indices = np.linspace(0, len(x) - 1, min(len(x), max_windows), dtype=int)
            chunks = x[indices].reshape(-1, chunk_seconds * 200, 16)
            parts = []
            for start in range(0, len(chunks), 2):
                parts.append(features(model, torch.from_numpy(chunks[start:start + 2]).to(device)).cpu().numpy())
            vectors[row['subject_id']] = np.concatenate(parts).mean(axis=0)
    return vectors


def predictions(model, rows, vectors):
    p = model.predict_proba(np.stack([vectors[r['subject_id']] for r in rows]))[:, 1]
    return [{'subject_id': r['subject_id'], 'label': r['label'], 'p_sz': float(prob)}
            for r, prob in zip(rows, p)]


def metrics(rows):
    y = np.asarray([r['label'] for r in rows])
    p = np.asarray([r['p_sz'] for r in rows])
    return {'subjects': len(rows), 'balanced_accuracy': float(balanced_accuracy_score(y, p >= 0.5)),
            'auroc': float(roc_auc_score(y, p))}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--lead-results', type=Path, required=True,
                   help='Folder with exactly one metrics.json/checkpoint.pth per fold')
    p.add_argument('--fold', type=int, choices=range(5), required=True)
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--chunk-seconds', type=int, choices=(2, 20), default=20)
    p.add_argument('--eval-windows-per-subject', type=int, default=8)
    p.add_argument('--data-root', type=Path, default=ROOT / 'LEAD-Model/dataset/MSU_RepOD_20s')
    p.add_argument('--output-root', type=Path, default=ROOT / 'output_Test/msu_repod_lead_knn_v1')
    p.add_argument('--check-data', action='store_true')
    args = p.parse_args()
    if args.eval_windows_per_subject < 1:
        p.error('Window count must be positive')
    runs = []
    for path in args.lead_results.rglob('metrics.json'):
        m = json.loads(path.read_text(encoding='utf-8'))
        if m.get('fold') == args.fold and m.get('seed') == args.seed and m.get('train_source') == 'MSU-SZ':
            runs.append((path.parent, m))
    if len(runs) != 1:
        raise ValueError(f'Expected exactly one matching LEAD run, found {len(runs)}')
    run, prior = runs[0]
    if prior.get('chunk_seconds', 2) != args.chunk_seconds:
        raise ValueError('Checkpoint input duration differs from --chunk-seconds')
    meta = json.loads((args.data_root / 'manifest.json').read_text(encoding='utf-8'))
    if meta['pipeline_id'] != BASE.PIPELINE or meta['channels'] != BASE.CHANNELS:
        raise ValueError('Unexpected dataset')
    lookup = {r['subject_id']: r for r in meta['subjects']}
    train, val, target = [[lookup[sid] for sid in prior[key]] for key in
                          ('train_subject_ids', 'val_subject_ids', 'target_subject_ids')]
    if {r['subject_id'] for r in target} != {r['subject_id'] for r in meta['subjects'] if r['source'] == 'RepOD-SZ'}:
        raise ValueError('Target set is incomplete')
    print(f'Fold {args.fold}: MSU train={len(train)} val={len(val)}; unseen RepOD={len(target)}')
    if args.check_data:
        print('Split/checkpoint checked; no features extracted or model fitted.')
        return
    sys.path.insert(0, str(ROOT / 'LEAD-Model'))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    lead = BASE.LEAD16(args.chunk_seconds).to(device)
    state = torch.load(run / 'checkpoint.pth', map_location='cpu', weights_only=True)
    lead.load_state_dict(state, strict=True)
    vectors = subject_features(lead, train + val + target, args.data_root,
                               device, args.eval_windows_per_subject, args.chunk_seconds)
    x_train = np.stack([vectors[r['subject_id']] for r in train])
    y_train = np.array([r['label'] for r in train])
    candidates = {}
    for components in (16, 32):
        for neighbors in (3, 5, 7):
            name = f'pca{components}_knn{neighbors}'
            model = make_pipeline(StandardScaler(), PCA(n_components=components, random_state=args.seed),
                                  KNeighborsClassifier(n_neighbors=neighbors))
            model.fit(x_train, y_train)
            candidates[name] = (model, metrics(predictions(model, val, vectors)))
    chosen = max(candidates, key=lambda n: (candidates[n][1]['auroc'],
                                            candidates[n][1]['balanced_accuracy']))
    knn = candidates[chosen][0]
    val_pred = predictions(knn, val, vectors)
    target_pred = predictions(knn, target, vectors)
    out = (args.output_root / f'seed{args.seed}_fold{args.fold}_'
           f'{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}')
    out.mkdir(parents=True, exist_ok=False)
    write_csv(out / 'source_val_subject_predictions.csv', val_pred)
    write_csv(out / 'external_subject_predictions.csv', target_pred)
    result = {'protocol': 'MSU source-only k-NN selection; RepOD final external test',
              'source_checkpoint': str(run.resolve()), 'fold': args.fold, 'seed': args.seed,
              'chunk_seconds': args.chunk_seconds, 'chosen': chosen,
              'candidate_validation': {n: value[1] for n, value in candidates.items()},
              'validation': metrics(val_pred), 'external_fixed_0.5': metrics(target_pred)}
    (out / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'Chosen {chosen}; external {result["external_fixed_0.5"]}; saved {out}')


if __name__ == '__main__':
    main()
