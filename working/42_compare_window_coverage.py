"""Compare capped and complete test coverage with one saved checkpoint."""

import argparse
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

FULL = importlib.import_module('41_train_full_eeg')
METRICS = ('auroc', 'balanced_accuracy', 'macro_f1')


def coverage_indices(count, cap):
    return np.linspace(0, count - 1, min(count, cap), dtype=int)


@torch.inference_mode()
def compare(model, cohort, rows, device, batch_size, cap):
    model.eval()
    capped, complete, subjects = [], [], []
    for row in rows:
        x = torch.from_numpy(cohort.windows(row))
        prob = torch.cat([
            FULL.BASE.logits_for(model, batch.to(device)).softmax(-1).cpu()
            for batch in x.split(batch_size)
        ])
        indices = coverage_indices(len(prob), cap)
        cap_prob = prob[indices].mean(0).numpy()
        all_prob = prob.mean(0).numpy()
        sid, label = row['subject_id'], row['label']
        capped.append((sid, label, cap_prob))
        complete.append((sid, label, all_prob))
        subjects.append({'subject_id': sid, 'label': label, 'capped_windows': len(indices),
                         'all_windows': len(prob), 'capped_probabilities': cap_prob.tolist(),
                         'all_probabilities': all_prob.tolist()})
    return capped, complete, subjects


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=FULL.PREP.DATASETS, required=True)
    p.add_argument('--seed', type=int, required=True)
    p.add_argument('--model', choices=FULL.BASE.MODELS, default='matrix_lead')
    p.add_argument('--max-windows', type=int, default=40)
    p.add_argument('--micro-batch-size', type=int, default=16)
    p.add_argument('--data-root', type=Path, default=FULL.PREP.CACHE)
    p.add_argument('--run-root', type=Path, default=FULL.PREP.ROOT / 'output_Test/full_eeg_20s_60_30_10')
    p.add_argument('--output-root', type=Path, default=FULL.PREP.ROOT / 'output_Test/full_eeg_window_coverage')
    a = p.parse_args()
    if min(a.max_windows, a.micro_batch_size) < 1:
        p.error('Window cap and micro-batch size must be positive')
    run = a.run_root / a.dataset / a.model / f'seed{a.seed}'
    metrics = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
    if (metrics['dataset'], metrics['model'], metrics['seed']) != (a.dataset, a.model, a.seed):
        raise ValueError(f'Unexpected saved run metadata: {run}')
    cohort = FULL.FullCohort(a.data_root / a.dataset, a.dataset)
    by_id = {row['subject_id']: row for row in cohort.rows}
    rows = [by_id[sid] for sid in metrics['subjects']['test']]
    classes = len({row['label'] for row in cohort.rows})
    sys.path.insert(0, str(FULL.BASE.M.core.LEAD))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = FULL.BASE.make_model(a.model, cohort, classes).to(device)
    model.load_state_dict(torch.load(run / 'checkpoint.pth', map_location=device, weights_only=True))
    capped, complete, subjects = compare(model, cohort, rows, device, a.micro_batch_size, a.max_windows)
    cap_metrics = FULL.BASE.score_predictions(capped, classes)
    all_metrics = FULL.BASE.score_predictions(complete, classes)
    result = {'dataset': a.dataset, 'model': a.model, 'seed': a.seed, 'window_cap': a.max_windows,
              'checkpoint': str(run / 'checkpoint.pth'), 'capped': cap_metrics, 'all': all_metrics,
              'all_minus_capped': {k: all_metrics[k] - cap_metrics[k] for k in METRICS},
              'saved_original_test': metrics['test'],
              'subjects_over_cap': sum(r['all_windows'] > a.max_windows for r in subjects),
              'subjects': subjects}
    output = a.output_root / a.dataset / a.model / f'seed{a.seed}_cap{a.max_windows}.json'
    output.parent.mkdir(parents=True, exist_ok=True)
    pending = output.with_suffix('.json.tmp')
    pending.write_text(json.dumps(result, indent=2), encoding='utf-8')
    pending.replace(output)
    print(f'{a.dataset} seed {a.seed}: {result["subjects_over_cap"]}/{len(subjects)} subjects over cap')
    for key in METRICS:
        print(f'{key}: cap={cap_metrics[key]:.4f} all={all_metrics[key]:.4f} delta={result["all_minus_capped"][key]:+.4f}')
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
