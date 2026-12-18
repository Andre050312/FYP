"""Train and test on all windows from each participant's continuous EEG."""

import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.model_selection import train_test_split
import eeg_window_policy as pooling

PREP = importlib.import_module('40_prepare_full_eeg')
BASE = importlib.import_module('38_train_within_dataset')


class FullCohort:
    def __init__(self, folder, dataset, seconds=20, stride_seconds=None):
        self.folder = folder
        manifest = json.loads((folder / 'manifest.json').read_text(encoding='utf-8'))
        if (manifest['dataset'], manifest['sampling_rate'], manifest['window_seconds'],
                manifest['stride_seconds'], manifest['channels']) != (
                    dataset, 200, seconds, seconds if stride_seconds is None else stride_seconds,
                    BASE.APAVA_CHANNELS if dataset == 'APAVA' else PREP.BASE.CHANNELS):
            raise ValueError(f'Unexpected full-record dataset metadata: {folder}')
        self.channels = manifest['channels']
        self.seconds = seconds
        self.rows = manifest['subjects']
        if len({r['subject_id'] for r in self.rows}) != len(self.rows):
            raise ValueError('Participant IDs must be unique')
        self.arrays = {}

    def windows(self, row):
        sid = row['subject_id']
        if sid not in self.arrays:
            x = np.load(self.folder / f'{sid}.npy', mmap_mode='c', allow_pickle=False)
            if x.dtype != np.float32 or x.shape != (row['windows'], self.seconds * PREP.RATE, len(self.channels)):
                raise ValueError(f'Invalid window file for {sid}')
            self.arrays[sid] = x
        return self.arrays[sid]


def split_subjects(rows, seed):
    labels = np.array([row['label'] for row in rows])
    # Round the two held-out counts independently so small cohorts keep all three splits.
    test_count = round(len(rows) * .30)
    val_count = round(len(rows) * .10)
    train_val, test = train_test_split(np.arange(len(rows)), test_size=test_count,
                                       stratify=labels, random_state=seed)
    train, val = train_test_split(train_val, test_size=val_count,
                                  stratify=labels[train_val], random_state=seed)
    splits = {'train': train, 'validation': val, 'test': test}
    for name, indices in splits.items():
        if set(labels[indices]) != set(labels):
            raise ValueError(f'{name} split does not contain every class')
    return {name: [rows[i] for i in sorted(indices)] for name, indices in splits.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=PREP.DATASETS, required=True)
    p.add_argument('--model', choices=BASE.MODELS, default='matrix_lead')
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--micro-batch-size', type=int, default=16)
    p.add_argument('--window-seconds', type=int, choices=(5, 20), default=20)
    p.add_argument('--stride-seconds', type=int)
    p.add_argument('--rl-epochs', type=int, default=0, help='REINFORCE epochs for the subject pooling policy')
    p.add_argument('--data-root', type=Path)
    p.add_argument('--output-root', type=Path)
    p.add_argument('--check-data', action='store_true')
    a = p.parse_args()
    stride_seconds = a.window_seconds if a.stride_seconds is None else a.stride_seconds
    if not 0 < stride_seconds <= a.window_seconds:
        p.error('Stride must be positive and not exceed window length')
    stride_suffix = f'_stride{stride_seconds}s' if stride_seconds != a.window_seconds else ''
    if a.rl_epochs < 0:
        p.error('--rl-epochs must be nonnegative')
    if a.dataset == 'APAVA' and (a.window_seconds, stride_seconds) != (5, 5):
        p.error('APAVA supports original 5 s epochs only')
    if a.data_root is None:
        a.data_root = PREP.CACHE.with_name(f'FullEEG{a.window_seconds}s{stride_suffix}')
    if a.output_root is None:
        suffix = '_rl' if a.rl_epochs else ''
        a.output_root = PREP.ROOT / 'output_Test' / f'full_eeg_{a.window_seconds}s{stride_suffix}_60_30_10{suffix}'
    if min(a.epochs, a.patience, a.micro_batch_size) < 1 or a.micro_batch_size > a.batch_size:
        p.error('Positive training settings required, with micro-batch <= batch-size')

    cohort = FullCohort(a.data_root / a.dataset, a.dataset, a.window_seconds, stride_seconds)
    classes = sorted({r['label'] for r in cohort.rows})
    if len(classes) < 2 or classes != list(range(len(classes))):
        raise ValueError(f'Unexpected class labels: {classes}')
    parts = split_subjects(cohort.rows, a.seed)
    counts = {name: {'subjects': len(rows), 'windows': sum(r['windows'] for r in rows),
                     'padded_windows': sum(r['padded_samples'] > 0 for r in rows)}
              for name, rows in parts.items()}
    print(json.dumps(counts, indent=2), flush=True)
    if a.check_data:
        for row in cohort.rows:
            cohort.windows(row)
        return

    run = a.output_root / a.dataset / a.model / f'seed{a.seed}'
    if (run / 'metrics.json').is_file():
        print(f'Already completed: {run}')
        return
    run.mkdir(parents=True, exist_ok=True)
    BASE.M.core.set_seed(a.seed)
    sys.path.insert(0, str(BASE.M.core.LEAD))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BASE.make_model(a.model, cohort, len(classes)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(a.seed)
    train = parts['train']
    index = [(i, j) for i, row in enumerate(train) for j in range(row['windows'])]
    best_auc, best_epoch, history = -1., 0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        order = rng.permutation(len(index))
        loss_sum = 0.
        for start in range(0, len(order), a.batch_size):
            batch, labels = [], []
            for k in order[start:start + a.batch_size]:
                i, j = index[k]
                row = train[i]
                batch.append(cohort.windows(row)[j])
                labels.append(row['label'])
            loss_sum += len(batch) * BASE.train_batch(model, optimizer, batch, labels, device, a.micro_batch_size)
        val, _ = BASE.evaluate(model, cohort, parts['validation'], device, a.micro_batch_size, len(classes))
        history.append({'epoch': epoch, 'train_loss': loss_sum / len(index),
                        'train_windows_seen': len(index), **val})
        print(f'Epoch {epoch}: {len(index)} training windows, validation AUROC {val["auroc"]:.4f}', flush=True)
        if val['auroc'] > best_auc:
            best_auc, best_epoch = val['auroc'], epoch
            torch.save(model.state_dict(), run / 'checkpoint.pth')
        if epoch - best_epoch >= a.patience:
            break
    model.load_state_dict(torch.load(run / 'checkpoint.pth', map_location=device, weights_only=True))
    rl = {}
    if a.rl_epochs:
        args = (device, a.micro_batch_size, BASE.logits_for)
        train_probs = pooling.predict_windows(model, cohort, parts['train'], *args)
        val_probs = pooling.predict_windows(model, cohort, parts['validation'], *args)
        policy, policy_epoch, policy_history = pooling.fit_policy(train_probs, val_probs, a.rl_epochs, a.seed)
        test_probs = pooling.predict_windows(model, cohort, parts['test'], *args)
        uniform, predictions, actions = pooling.apply_policy(policy, test_probs)
        test = BASE.score_predictions(predictions, len(classes))
        torch.save(policy.state_dict(), run / 'pooling_policy.pth')
        rl = {'rl_epochs': a.rl_epochs, 'policy_best_epoch': policy_epoch, 'policy_history': policy_history,
              'test_uniform_pooling': BASE.score_predictions(uniform, len(classes)), 'test_actions': actions}
    else:
        test, predictions = BASE.evaluate(model, cohort, parts['test'], device, a.micro_batch_size, len(classes))
    with (run / 'test_subject_predictions.csv').open('w', newline='', encoding='utf-8') as stream:
        writer = csv.writer(stream)
        writer.writerow(['subject_id', 'label', *(f'p_{i}' for i in classes)])
        writer.writerows([sid, label, *prob] for sid, label, prob in predictions)
    metrics = {'dataset': a.dataset, 'model': a.model, 'seed': a.seed, 'window_seconds': a.window_seconds,
               'stride_seconds': stride_seconds, 'batch_size': a.batch_size, 'micro_batch_size': a.micro_batch_size,
               'target_split': {'train': .60, 'test': .30, 'validation': .10},
               'counts': counts, 'subjects': {k: [r['subject_id'] for r in rows] for k, rows in parts.items()},
               'best_epoch': best_epoch, 'test': test, 'history': history, **rl}
    pending = run / 'metrics.json.tmp'
    pending.write_text(json.dumps(metrics, indent=2), encoding='utf-8')
    pending.replace(run / 'metrics.json')
    print(f'Test: {test}')


if __name__ == '__main__':
    main()
