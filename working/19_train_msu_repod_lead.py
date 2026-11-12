"""LEADv2 subject-disjoint MSU<->RepOD external evaluation.

No target EEG or target labels are used before final evaluation.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from torch import nn

import lead_sz_generalization_core as core

CHANNELS = ['F7', 'F3', 'F4', 'F8', 'T7', 'C3', 'Cz', 'C4', 'T8',
            'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'O2']
PIPELINE = 'msu_repod_lead_20s_5s_200hz_v1'

FYP = Path(__file__).resolve().parents[1]
SOURCES = ('MSU-SZ', 'RepOD-SZ')


class LEAD16(nn.Module):
    def __init__(self):
        super().__init__()
        from models.LEADv2 import Model
        cfg = SimpleNamespace(task_name='supervised', output_attention=False,
                              patch_len=50, stride=50, enc_in=16, seq_len=400,
                              d_model=128, n_heads=8, e_layers=12, d_ff=256,
                              dropout=0.1, activation='gelu',
                              channel_names=','.join(CHANNELS),
                              montage_name='standard_1005', augmentations='patch', num_class=2)
        base = Model(cfg)
        self.embedding = base.enc_embedding
        self.encoder = base.encoder
        self.dropout = base.dropout
        self.disease_head = nn.Linear(16 * 128, 2)

    def forward(self, x):
        rates = torch.full((len(x),), 200.0, device=x.device)
        tokens = self.embedding(x, rates)
        tokens, _, _ = self.encoder(tokens, attn_mask=None)
        if tokens.shape[1] % 16:
            raise RuntimeError('Unexpected channel token layout')
        cls = tokens.reshape(len(x), 16, -1, tokens.shape[-1])[:, :, -1]
        return self.disease_head(self.dropout(F.gelu(cls)).flatten(1))


def load_subject(path):
    with np.load(path) as stored:
        x = np.asarray(stored['x'], dtype='float32')
        label = int(stored['label'])
    if x.ndim != 3 or x.shape[1:] != (4000, 16) or label not in (0, 1):
        raise ValueError(f'Unexpected data in {path}')
    if not np.isfinite(x).all():
        raise ValueError(f'Nonfinite data in {path}')
    # LEADv2 was pretrained on short windows. Each paper-style 20 s window
    # contains ten 2 s model inputs; aggregation remains at the subject level.
    chunks = x.reshape(len(x), 10, 400, 16)
    mean = chunks.mean(axis=2, keepdims=True)
    std = chunks.std(axis=2, keepdims=True)
    return (chunks - mean) / np.maximum(std, 1e-6), label


def folds(rows, seed):
    rng = np.random.default_rng(seed)
    classes = {label: [r for r in rows if r['label'] == label] for label in (0, 1)}
    chunks = {label: np.array_split(rng.permutation(len(group)), 5)
              for label, group in classes.items()}
    return [[classes[label][i] for label in (0, 1) for i in chunks[label][fold]]
            for fold in range(5)]


def predict(model, rows, root, device, max_windows):
    model.eval()
    result = []
    with torch.no_grad():
        for row in rows:
            x, label = load_subject(root / (row['subject_id'] + '.npz'))
            indices = np.linspace(0, len(x) - 1, min(len(x), max_windows), dtype=int)
            scores = []
            chunks = x[indices].reshape(-1, 400, 16)
            for start in range(0, len(chunks), 32):
                logits = model(torch.from_numpy(chunks[start:start + 32]).to(device))
                scores.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            result.append({'subject_id': row['subject_id'], 'label': label,
                           'p_sz': float(np.mean(scores)), 'windows_evaluated': len(indices),
                           'model_chunks_evaluated': len(chunks)})
    return result


def scores(rows, threshold=0.5):
    y = np.asarray([r['label'] for r in rows])
    p = np.asarray([r['p_sz'] for r in rows])
    return {'subjects': len(rows), 'balanced_accuracy': float(balanced_accuracy_score(y, p >= threshold)),
            'auroc': float(roc_auc_score(y, p)),
            'confusion_matrix_hc_sz': confusion_matrix(y, p >= threshold, labels=[0, 1]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-source', choices=SOURCES, required=True)
    parser.add_argument('--fold', type=int, choices=range(5), required=True)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--steps-per-epoch', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--eval-windows-per-subject', type=int, default=8)
    parser.add_argument('--data-root', type=Path, default=FYP / 'LEAD-Model/dataset/MSU_RepOD_20s')
    parser.add_argument('--output-root', type=Path, default=FYP / 'output_Test/msu_repod_external')
    parser.add_argument('--check-data', action='store_true')
    args = parser.parse_args()
    if args.batch_size % 2 or min(args.batch_size, args.epochs, args.patience,
                                  args.steps_per_epoch, args.eval_windows_per_subject) < 1:
        parser.error('Counts must be positive and batch size even')
    meta = json.loads((args.data_root / 'manifest.json').read_text(encoding='utf-8'))
    if meta['pipeline_id'] != PIPELINE or meta['channels'] != CHANNELS:
        raise ValueError('Unexpected preprocessing manifest')
    target = next(s for s in SOURCES if s != args.train_source)
    source_rows = [r for r in meta['subjects'] if r['source'] == args.train_source]
    target_rows = [r for r in meta['subjects'] if r['source'] == target]
    expected = {'MSU-SZ': (39, 45), 'RepOD-SZ': (14, 14)}
    for source, rows in ((args.train_source, source_rows), (target, target_rows)):
        if tuple(sum(r['label'] == k for r in rows) for k in (0, 1)) != expected[source]:
            raise ValueError(f'Unexpected participant counts: {source}')
    blocks = folds(source_rows, args.seed)
    val_rows = blocks[args.fold]
    train_rows = [r for i, block in enumerate(blocks) if i != args.fold for r in block]
    if set(r['subject_id'] for r in train_rows) & set(r['subject_id'] for r in val_rows):
        raise RuntimeError('Subject leakage')
    print(f'{args.train_source}: train={len(train_rows)}, val={len(val_rows)}; '
          f'unseen {target}: test={len(target_rows)}', flush=True)
    if args.check_data:
        print('Data split checked; no training started.')
        return
    core.set_seed(args.seed)
    sys.path.insert(0, str(core.LEAD))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = LEAD16().to(device)
    loaded = core.initialize_pretrained(model)
    cached = {r['subject_id']: load_subject(args.data_root / (r['subject_id'] + '.npz'))[0]
              for r in train_rows}
    groups = {label: [r for r in train_rows if r['label'] == label] for label in (0, 1)}
    rng = np.random.default_rng(args.seed + 73)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_score, best_state, best_epoch, stale, history = -1., None, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for _ in range(args.steps_per_epoch):
            samples, labels = [], []
            for label in (0, 1):
                selected = rng.choice(groups[label], size=args.batch_size // 2, replace=True)
                for row in selected:
                    x = cached[row['subject_id']]
                    samples.append(x[rng.integers(len(x)), rng.integers(10)])
                    labels.append(label)
            x = torch.from_numpy(np.stack(samples)).to(device)
            y = torch.tensor(labels, device=device)
            loss = F.cross_entropy(model(x), y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.)
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()
        val_predictions = predict(model, val_rows, args.data_root, device, args.eval_windows_per_subject)
        score = scores(val_predictions)['auroc']
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)), 'val_auroc': score})
        print(f'Epoch {epoch}: VAL AUROC={score:.4f}', flush=True)
        if score > best_score + 1e-5:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    val_predictions = predict(model, val_rows, args.data_root, device, args.eval_windows_per_subject)
    test_predictions = predict(model, target_rows, args.data_root, device, args.eval_windows_per_subject)
    run = args.output_root / f'{args.train_source}_to_{target}' / f'seed{args.seed}_fold{args.fold}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    run.mkdir(parents=True, exist_ok=False)
    torch.save(best_state, run / 'checkpoint.pth')
    for name, rows in [('source_val_subject_predictions.csv', val_predictions),
                       ('external_subject_predictions.csv', test_predictions), ('history.csv', history)]:
        with (run / name).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    summary = {'protocol': 'source subject-stratified 5 folds; target entirely unseen',
               'train_source': args.train_source, 'target_source': target, 'seed': args.seed,
               'fold': args.fold, 'pretrained_tensors_loaded': loaded,
               'train_subject_ids': [r['subject_id'] for r in train_rows],
               'val_subject_ids': [r['subject_id'] for r in val_rows],
               'target_subject_ids': [r['subject_id'] for r in target_rows],
               'best_epoch': best_epoch, 'validation': scores(val_predictions),
               'external_fixed_0.5': scores(test_predictions)}
    (run / 'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Saved {run}')


if __name__ == '__main__':
    main()
