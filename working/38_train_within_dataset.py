"""Participant-level training and evaluation within each prepared EEG dataset."""
import argparse
import csv
import importlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from torch import nn

M = importlib.import_module('35_lead_sz_leave_one_dataset_out')
DATASETS = ('MSU-SZ', 'RepOD-SZ', 'Racz-SZ', 'ADFTD-RS', 'ADFTD-PS', 'MDD-Mumtaz', 'APAVA')
REFERENCE_MODELS = ('cwt_reference_lead', 'cwt_reference_cnn_lead')
MODELS = ('matrix_lead', 'waveform_lead', 'cwt_cnn', 'cwt_linear_lead', *REFERENCE_MODELS)
APAVA_CHANNELS = 'C3,C4,F3,F4,F7,F8,Fp1,Fp2,O1,O2,P3,P4,T7,T8,P7,P8'.split(',')


class Cohort:
    def __init__(self, root, name, window_cap, window_seconds=None):
        self.channels = APAVA_CHANNELS if name == 'APAVA' else M.BASE.CHANNELS
        self.cache = {}
        self.data = None
        if name in ('MSU-SZ', 'RepOD-SZ') or (name == 'Racz-SZ' and window_seconds != 20):
            self.seconds = 2 if name == 'Racz-SZ' else 20
            self.data = M.Data(root / 'MSU_RepOD_20s', root / 'HarmonizedSZ', window_cap,
                               include_racz=name == 'Racz-SZ', window_seconds=self.seconds)
            self.rows = self.data.rows[name]
            return

        folder = root / ('L1000' if window_seconds == 5 else 'L4000' if window_seconds == 20 else
                         'L200' if name == 'APAVA' else 'L400') / name
        if not (folder / 'meta.json').is_file():
            raise FileNotFoundError(f'{name}: prepare continuous {window_seconds or "native"} s windows in {folder}')
        meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8-sig'))
        n, t, c = (meta[k] for k in ('N', 'T', 'C'))
        self.seconds = t / 200
        if window_seconds is not None and self.seconds != window_seconds:
            raise ValueError(f'{name}: expected {window_seconds} s at 200 Hz, found {self.seconds} s')
        channels = meta.get('channels', APAVA_CHANNELS if name == 'APAVA' else None)
        if not channels or len(channels) != c:
            raise ValueError(f'Invalid channel metadata: {folder}')
        self.channel_indices = [channels.index(ch) for ch in self.channels]
        self.signals = np.memmap(folder / 'X.dat', mode='r', dtype='float32', shape=(n, t, c))
        info = np.memmap(folder / 'y.dat', mode='r', dtype='float32', shape=(n, 3))
        indices = np.flatnonzero(info[:, 2] == 200)
        self.rows = []
        for sid in np.unique(info[indices, 1]).astype(int):
            if name == 'Racz-SZ' and sid in M.core.RACZ_DUPLICATES:
                continue
            windows = indices[info[indices, 1] == sid]
            labels = np.unique(info[windows, 0])
            if len(labels) != 1:
                raise ValueError(f'Conflicting labels for {name}/{sid}')
            if window_cap is not None:
                chosen = np.linspace(0, len(windows) - 1, min(window_cap, len(windows)), dtype=int)
                windows = windows[chosen]
            self.rows.append({'subject_id': str(sid), 'label': int(labels[0]), 'indices': windows})

    def windows(self, row):
        if self.data is not None:
            return self.data.subject(row)
        sid = row['subject_id']
        if sid not in self.cache:
            x = self.signals[row['indices']][:, :, self.channel_indices]
            if not np.isfinite(x).all():
                raise ValueError(f'Nonfinite EEG for {sid}')
            self.cache[sid] = (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True).clip(1e-6)
        return self.cache[sid]


def make_model(kind, cohort, classes, deviation_threshold=3.0, reference_policy='global'):
    if kind == 'cwt_cnn':
        # Shared CNN token extractor makes this a direct control for the encoder.
        model = M.FrequencyMatrixLEAD(4)
        return MatrixClassifier(model.patch_cnn, classes)
    lead = M.BASE.LEAD16(int(cohort.seconds), cohort.channels)
    M.core.initialize_pretrained(lead)
    lead.disease_head = nn.Linear(16 * 128, classes)
    if kind == 'waveform_lead':
        return lead
    if kind == 'cwt_linear_lead' or kind in REFERENCE_MODELS:
        from models.LEADv2_TimeFrequency import TimeFrequencyLEAD
        threshold = deviation_threshold if kind in REFERENCE_MODELS else None
        return TimeFrequencyLEAD(lead, cohort.seconds, M.CWTCNN.matrix, threshold, reference_policy,
                                 convolutional_reference=(kind == 'cwt_reference_cnn_lead'))
    model = M.FrequencyMatrixLEAD(4)
    model.lead = lead
    model.use_token_teacher = False
    for parameter in lead.embedding.parameters():
        parameter.requires_grad_(False)
    return model


class MatrixClassifier(nn.Module):
    def __init__(self, extractor, classes):
        super().__init__()
        self.extractor = extractor
        self.head = nn.Linear(16 * 128 * 8, classes)

    def forward(self, x):
        matrix = M.CWTCNN.matrix(x)
        b, c, f, t = matrix.shape
        tokens = self.extractor(matrix.reshape(b * c, 1, f, t))
        return self.head(tokens.reshape(b, -1))


def logits_for(model, x):
    out = model(x)
    return out[0] if isinstance(out, tuple) else out


@torch.inference_mode()
def evaluate(model, cohort, rows, device, batch_size, classes, deviation_path=None):
    model.eval()
    if deviation_path is not None:
        with deviation_path.open('w', newline='', encoding='utf-8') as file:
            writer = csv.writer(file)
            writer.writerow(['subject_id', 'label', 'electrode', 'frequency_hz', 'time_region',
                             'mean_signed_z', 'mean_absolute_z', 'flagged_window_fraction'])
            return evaluate_windows(model, cohort, rows, device, batch_size, classes, writer)
    return evaluate_windows(model, cohort, rows, device, batch_size, classes)


def evaluate_windows(model, cohort, rows, device, batch_size, classes, writer=None):
    predictions = []
    if writer is not None:
        centers = torch.logspace(0, np.log10(45), model.frequency_bins).tolist()
    for row in rows:
        windows = torch.from_numpy(cohort.windows(row))
        probabilities = []
        if writer is not None:
            totals = torch.zeros((3, *model.healthy_mean.shape), device=device)
        for part in windows.split(batch_size):
            inputs = part.to(device)
            if writer is None:
                logits = logits_for(model, inputs)
            else:
                logits, z = model.forward_with_deviation(inputs)
                absolute = z.abs()
                totals[0] += z.sum(0)
                totals[1] += absolute.sum(0)
                totals[2] += (absolute >= model.deviation_threshold).sum(0)
            probabilities.append(logits.softmax(-1).cpu())
        prob = torch.cat(probabilities).mean(0).numpy()
        predictions.append((row['subject_id'], row['label'], prob))
        if writer is not None:
            statistics = (totals / len(windows)).cpu().numpy()
            for c, electrode in enumerate(cohort.channels):
                for f, hz in enumerate(centers):
                    for t in range(model.time_regions):
                        writer.writerow([row['subject_id'], row['label'], electrode, hz, t + 1,
                                         *statistics[:, c, f, t]])
    return score_predictions(predictions, classes), predictions


def score_predictions(predictions, classes):
    truth = np.array([r[1] for r in predictions])
    prob = np.stack([r[2] for r in predictions])
    pred = prob.argmax(1)
    return {'auroc': float(roc_auc_score(truth, prob[:, 1] if classes == 2 else prob,
                                        **({} if classes == 2 else {'multi_class': 'ovr'}))),
            'balanced_accuracy': float(balanced_accuracy_score(truth, pred)),
            'macro_f1': float(f1_score(truth, pred, average='macro', zero_division=0)),
            'confusion_matrix': confusion_matrix(truth, pred, labels=range(classes)).tolist()}


def train_batch(model, optimizer, windows, labels, device, micro_batch_size, weights=None, reference_ids=None):
    """Accumulate the mean loss over one effective batch before updating."""
    optimizer.zero_grad(set_to_none=True)
    batch_size = len(labels)
    total_loss = torch.zeros((), device=device)
    for start in range(0, batch_size, micro_batch_size):
        end = min(start + micro_batch_size, batch_size)
        inputs = torch.from_numpy(np.stack(windows[start:end])).to(device)
        targets = torch.as_tensor(labels[start:end], dtype=torch.long, device=device)
        if reference_ids is None:
            logits = logits_for(model, inputs)
        else:
            indices = torch.as_tensor(reference_ids[start:end], dtype=torch.long, device=device)
            logits, _ = model.forward_with_deviation(inputs, indices)
        if weights is None:
            loss = nn.functional.cross_entropy(logits, targets, reduction='sum') / batch_size
        else:
            weight = torch.as_tensor(weights[start:end], dtype=logits.dtype, device=device)
            per_window = nn.functional.cross_entropy(logits, targets, reduction='none')
            loss = (per_window * weight).sum() / batch_size
        loss.backward()
        total_loss += loss.detach()
    optimizer.step()
    return float(total_loss)


def full_epoch_batches(subject_windows, labels, weights, offsets, rng, batch_size):
    order = rng.permutation(offsets[-1])
    for start in range(0, len(order), batch_size):
        indices = order[start:start + batch_size]
        subjects = np.searchsorted(offsets[1:], indices, side='right')
        windows = [subject_windows[sid][idx - offsets[sid]] for sid, idx in zip(subjects, indices)]
        yield windows, labels[subjects], weights[subjects], subjects


@torch.no_grad()
def healthy_flag_rates(model, cohort, rows, control_ids, device, batch_size):
    rates = {}
    for row in rows:
        if row['label'] != 0:
            continue
        flagged = total = 0
        for part in torch.from_numpy(cohort.windows(row)).split(batch_size):
            image = model.energy_map(part.to(device), normalize=False)
            z = model.regional_deviation(image, control_ids.get(row['subject_id']))
            flagged += int((z.abs() >= model.deviation_threshold).sum())
            total += z.numel()
        rates[row['subject_id']] = flagged / total
    return rates


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=DATASETS, required=True)
    p.add_argument('--model', choices=MODELS, default='matrix_lead')
    p.add_argument('--reference-policy', choices=('global', 'loo', 'loo_gated'),
                   help='Default: loo for the reference CNN, global otherwise.')
    p.add_argument('--deviation-threshold', type=float,
                   help='Absolute Z threshold: defaults to 2 for the reference CNN, 3 otherwise.')
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--fold', type=int, choices=range(5), default=0)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--steps-per-epoch', type=int, default=100,
                   help='Optimizer steps in sampled mode. Full-window epochs traverse the entire training split.')
    p.add_argument('--batch-size', type=int, default=64)
    p.add_argument('--micro-batch-size', type=int,
                   help='Windows per forward pass. Accumulate gradients to --batch-size before updating.')
    p.add_argument('--window-seconds', type=int, choices=(5, 20), default=20)
    p.add_argument('--max-windows', type=int, default=40)
    p.add_argument('--all-windows', action='store_true',
                   help='Use every prepared window once per training epoch and in validation and test.')
    p.add_argument('--data-root', type=Path, default=M.ROOT / 'LEAD-Model/dataset')
    p.add_argument('--output-root', type=Path)
    p.add_argument('--check-data', action='store_true')
    a = p.parse_args()
    cnn_reference = a.model == 'cwt_reference_cnn_lead'
    if a.reference_policy is None:
        a.reference_policy = 'loo' if cnn_reference else 'global'
    if a.deviation_threshold is None:
        a.deviation_threshold = 2.0 if cnn_reference else 3.0
    uses_reference = a.model in REFERENCE_MODELS
    use_loo = a.reference_policy != 'global'
    if use_loo and not uses_reference:
        p.error('--reference-policy loo/loo_gated requires a healthy reference model')
    if not np.isfinite(a.deviation_threshold) or a.deviation_threshold <= 0:
        p.error('--deviation-threshold must be positive and finite')
    micro_batch_size = a.batch_size if a.micro_batch_size is None else a.micro_batch_size
    if not 1 <= micro_batch_size <= a.batch_size:
        p.error('--micro-batch-size must be between 1 and --batch-size')
    if a.window_seconds == 5 and a.dataset != 'APAVA':
        p.error('5-second windows are currently supported for APAVA only')
    if a.output_root is None:
        folder = 'within_dataset_all_windows_bs64' if a.all_windows else f'within_dataset_{a.window_seconds}s_bs64'
        a.output_root = M.ROOT / 'output_Test' / folder
    elif not a.all_windows and a.window_seconds == 5 and a.output_root == M.ROOT / 'output_Test/within_dataset_20s_bs64':
        a.output_root = M.ROOT / 'output_Test/within_dataset_5s_bs64'
    pause_after_fold = M.ROOT / 'output_Test' / f'.pause_{a.dataset}_after_fold'
    if not a.check_data and pause_after_fold.is_file():
        pause_after_fold.unlink()
        p.exit(75, f'{a.dataset} paused after the previous fold.\n')
    if min(a.epochs, a.patience, a.steps_per_epoch, a.batch_size, a.max_windows) < 1:
        p.error('Training counts must be positive')
    cohort = Cohort(a.data_root, a.dataset, None if a.all_windows else a.max_windows, a.window_seconds)
    y = np.array([r['label'] for r in cohort.rows])
    labels, counts = np.unique(y, return_counts=True)
    classes = len(labels)
    if classes < 2 or list(labels) != list(range(classes)) or min(counts) < 5:
        raise ValueError(f'Invalid classes for five folds: {dict(zip(labels, counts))}')
    folds = [test for _, test in StratifiedKFold(5, shuffle=True, random_state=a.seed).split(y, y)]
    parts = {'test': set(folds[a.fold]), 'validation': set(folds[(a.fold + 1) % 5])}
    parts['train'] = set(range(len(y))) - parts['test'] - parts['validation']
    split = {k: [cohort.rows[i] for i in sorted(v)] for k, v in parts.items()}
    print(a.dataset, cohort.seconds, 'seconds', dict(zip(labels, counts)),
          {k: len(v) for k, v in split.items()}, flush=True)
    if a.check_data:
        for rows in split.values():
            cohort.windows(rows[0])
        return
    variant = f'{a.model}_{a.reference_policy}' if use_loo else a.model
    run = a.output_root / a.dataset / variant / f'seed{a.seed}_fold{a.fold}'
    if (run / 'metrics.json').is_file():
        saved = json.loads((run / 'metrics.json').read_text(encoding='utf-8'))
        if saved.get('all_windows', False) != a.all_windows:
            p.error(f'Existing results use a different window policy. Choose a new --output-root: {run}')
        if uses_reference and saved.get('deviation_threshold') != a.deviation_threshold:
            p.error(f'Existing results use a different deviation threshold: {run}')
        print(f'Already completed: {run}')
        return
    run.mkdir(parents=True, exist_ok=True)
    M.core.set_seed(a.seed)
    sys.path.insert(0, str(M.core.LEAD))
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}; effective batch: {a.batch_size}; micro-batch: {micro_batch_size}', flush=True)
    model = make_model(a.model, cohort, classes, a.deviation_threshold, a.reference_policy).to(device)
    reference_ids = None
    if uses_reference:
        controls = [row for row in split['train'] if row['label'] == 0]
        print(f'Building energy reference from {len(controls)} training controls', flush=True)
        model.fit_healthy_reference((cohort.windows(row) for row in controls), min(micro_batch_size, 8))
        if use_loo:
            control_ids = {row['subject_id']: i for i, row in enumerate(controls, start=1)}
            reference_ids = np.array([control_ids.get(row['subject_id'], 0) for row in split['train']])
            healthy_rates = {
                'train': healthy_flag_rates(model, cohort, controls, control_ids, device, min(micro_batch_size, 8)),
                'validation': healthy_flag_rates(model, cohort, split['validation'], {}, device, min(micro_batch_size, 8)),
            }
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    rng = np.random.default_rng(a.seed)
    groups = [[r for r in split['train'] if r['label'] == k] for k in range(classes)]
    if a.all_windows:
        train_windows = [cohort.windows(row) for row in split['train']]
        train_labels = np.array([row['label'] for row in split['train']])
        window_counts = np.array([len(windows) for windows in train_windows])
        offsets = np.r_[0, window_counts.cumsum()]
        total_windows = int(offsets[-1])
        # Match the old sampler's equal class weight and equal subject weight within each class.
        subject_counts = np.bincount(train_labels)[train_labels]
        weights = total_windows / (classes * subject_counts * window_counts)
        steps = (total_windows + a.batch_size - 1) // a.batch_size
        print(f'All-window epoch: {total_windows} training windows, {steps} optimizer steps', flush=True)
    best, best_epoch, history = -1., 0, []
    for epoch in range(1, a.epochs + 1):
        model.train()
        losses = []
        if a.all_windows:
            windows_seen = 0
            for batch, batch_labels, batch_weights, subjects in full_epoch_batches(
                    train_windows, train_labels, weights, offsets, rng, a.batch_size):
                batch_loss = train_batch(model, opt, batch, batch_labels, device,
                                         micro_batch_size, batch_weights,
                                         reference_ids[subjects] if use_loo else None)
                windows_seen += len(batch)
                losses.append(batch_loss * len(batch))
            epoch_log = {'loss': float(sum(losses) / windows_seen), 'train_windows': windows_seen,
                         'optimizer_steps': len(losses)}
        else:
            for step in range(a.steps_per_epoch):
                batch_labels = rng.permutation((np.arange(a.batch_size) + step) % classes)
                batch = []
                batch_ids = []
                for label in batch_labels:
                    group = groups[label]
                    row = group[rng.integers(len(group))]
                    windows = cohort.windows(row)
                    if use_loo:
                        batch_ids.append(control_ids.get(row['subject_id'], 0))
                    batch.append(windows[rng.integers(len(windows))])
                losses.append(train_batch(model, opt, batch, batch_labels, device, micro_batch_size,
                                          reference_ids=batch_ids if use_loo else None))
            epoch_log = {'loss': float(np.mean(losses))}
        val, _ = evaluate(model, cohort, split['validation'], device, micro_batch_size, classes)
        history.append({'epoch': epoch, **epoch_log, **val})
        print(f'Epoch {epoch}: validation AUROC {val["auroc"]:.4f}', flush=True)
        if val['auroc'] > best:
            best, best_epoch = val['auroc'], epoch
            torch.save(model.state_dict(), run / 'checkpoint.pth')
        if epoch - best_epoch >= a.patience:
            break
    model.load_state_dict(torch.load(run / 'checkpoint.pth', map_location=device, weights_only=True))
    deviation_path = run / 'test_regional_deviations.csv' if uses_reference else None
    test, predictions = evaluate(model, cohort, split['test'], device, micro_batch_size, classes,
                                 deviation_path)
    with (run / 'test_subject_predictions.csv').open('w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['subject_id', 'label', *(f'p_{i}' for i in range(classes))])
        writer.writerows([sid, label, *prob] for sid, label, prob in predictions)
    result = {'dataset': a.dataset, 'model': a.model, 'seed': a.seed, 'fold': a.fold,
              'window_seconds': cohort.seconds, 'batch_size': a.batch_size,
              'micro_batch_size': micro_batch_size, 'all_windows': a.all_windows,
              'best_epoch': best_epoch, 'test': test,
              'subjects': {k: [r['subject_id'] for r in rows] for k, rows in split.items()},
              'history': history}
    if uses_reference:
        result['reference_policy'] = a.reference_policy
        if use_loo:
            result['healthy_flagged_region_fraction_by_subject'] = healthy_rates
        if a.reference_policy == 'loo_gated':
            result['reference_gate_at_best_epoch'] = model.reference_gate.item()
        result['deviation_threshold'] = a.deviation_threshold
        result['reference_control_ids'] = [row['subject_id'] for row in controls]
    if a.all_windows:
        result['windows'] = {k: sum(len(cohort.windows(row)) for row in rows) for k, rows in split.items()}
    (run / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f'Test: {test}')


if __name__ == '__main__':
    main()
