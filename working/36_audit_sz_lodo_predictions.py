"""Summarize all completed SZ leave-one-dataset-out predictions; no training."""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def read_predictions(path):
    with path.open(newline='', encoding='utf-8-sig') as stream:
        rows = list(csv.DictReader(stream))
    return [{'label': int(r['label']), 'p_sz': float(r['p_sz'])} for r in rows]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--results', type=Path, default=ROOT / 'output_Test/sz_leave_one_dataset_out_v2')
    p.add_argument('--output', type=Path, default=ROOT / 'output_Test/sz_lodo_prediction_audit.csv')
    args = p.parse_args()
    grouped = defaultdict(list)
    for path in args.results.rglob('metrics.json'):
        m = json.loads(path.read_text(encoding='utf-8'))
        if m.get('experiment_version') != 'sz_lodo_v2':
            continue
        predictions = read_predictions(path.parent / 'external_subject_predictions.csv')
        by_class = {label: np.array([r['p_sz'] for r in predictions if r['label'] == label])
                    for label in (0, 1)}
        if any(len(v) == 0 for v in by_class.values()):
            raise ValueError(f'Missing class: {path}')
        cm = np.asarray(m['external']['confusion_matrix_hc_sz'])
        grouped[(m['target'], m['method'])].append({
            'fold': int(m['fold']), 'balanced_accuracy': float(m['external']['balanced_accuracy']),
            'auroc': float(m['external']['auroc']),
            'hc_recall': cm[0, 0] / cm[0].sum(), 'sz_recall': cm[1, 1] / cm[1].sum(),
            'hc_mean_p_sz': float(by_class[0].mean()), 'sz_mean_p_sz': float(by_class[1].mean()),
        })
    output = []
    for (target, method), folds in sorted(grouped.items()):
        if sorted(r['fold'] for r in folds) != list(range(5)):
            raise ValueError(f'Expected folds 0..4 for {target}/{method}')
        row = {'target': target, 'method': method, 'folds': 5}
        for key in ('balanced_accuracy', 'auroc', 'hc_recall', 'sz_recall',
                    'hc_mean_p_sz', 'sz_mean_p_sz'):
            row[key] = round(float(np.mean([r[key] for r in folds])), 5)
        output.append(row)
    if len(output) != 12:
        raise ValueError(f'Expected 12 target/method combinations, found {len(output)}')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader(); writer.writerows(output)
    for row in output:
        print(row)
    print(f'Saved {args.output}')


if __name__ == '__main__':
    main()
