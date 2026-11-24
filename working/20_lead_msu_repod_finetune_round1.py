"""Round 1 LEADv2 fine-tuning ablation on MSU-SZ and RepOD-SZ.

The target dataset is used only once, after source validation selects a model.
Runs use the same source folds and preprocessing as 19_train_msu_repod_lead.py.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

import lead_sz_generalization_core as core
from importlib import import_module

previous = import_module('19_train_msu_repod_lead')
FYP = Path(__file__).resolve().parents[1]


def configure(model, mode):
    for p in model.parameters():
        p.requires_grad_(False)
    for p in model.disease_head.parameters():
        p.requires_grad_(True)
    if mode == 'last4':
        for layer in model.encoder.attn_layers[-4:]:
            for p in layer.parameters():
                p.requires_grad_(True)
        if model.encoder.norm is not None:
            for p in model.encoder.norm.parameters():
                p.requires_grad_(True)
    elif mode == 'full':
        for p in model.parameters():
            p.requires_grad_(True)
    elif mode != 'head':
        raise ValueError(mode)
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def save_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-source', choices=previous.SOURCES, required=True)
    parser.add_argument('--fold', type=int, choices=range(5), required=True)
    parser.add_argument('--mode', choices=('head', 'last4', 'full'), required=True)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--steps-per-epoch', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--head-lr', type=float, default=1e-4)
    parser.add_argument('--backbone-lr', type=float, default=1e-5)
    parser.add_argument('--eval-windows-per-subject', type=int, default=8)
    parser.add_argument('--data-root', type=Path, default=FYP / 'LEAD-Model/dataset/MSU_RepOD_20s')
    parser.add_argument('--output-root', type=Path, default=FYP / 'output_Test/msu_repod_finetune_round1')
    parser.add_argument('--check-data', action='store_true')
    args = parser.parse_args()
    if args.seed < 0 or args.batch_size < 2 or args.batch_size % 2 or min(
            args.epochs, args.patience, args.steps_per_epoch, args.eval_windows_per_subject) < 1:
        parser.error('Seed must be nonnegative; counts positive; batch size even')
    if min(args.head_lr, args.backbone_lr) <= 0:
        parser.error('Learning rates must be positive')

    meta = json.loads((args.data_root / 'manifest.json').read_text(encoding='utf-8'))
    if meta['pipeline_id'] not in (previous.PIPELINE, 'msu_repod_lead_20s_5s_200hz_relative_artifact_v1') or meta['channels'] != previous.CHANNELS:
        raise ValueError('Unexpected preprocessing manifest')
    target = next(s for s in previous.SOURCES if s != args.train_source)
    source_rows = [r for r in meta['subjects'] if r['source'] == args.train_source]
    target_rows = [r for r in meta['subjects'] if r['source'] == target]
    expected = {'MSU-SZ': (39, 45), 'RepOD-SZ': (14, 14)}
    for source, rows in ((args.train_source, source_rows), (target, target_rows)):
        if tuple(sum(r['label'] == k for r in rows) for k in (0, 1)) != expected[source]:
            raise ValueError(f'Unexpected participant counts: {source}')
    blocks = previous.folds(source_rows, args.seed)
    val_rows = blocks[args.fold]
    train_rows = [r for i, block in enumerate(blocks) if i != args.fold for r in block]
    if len({r['subject_id'] for r in train_rows + val_rows}) != len(source_rows):
        raise RuntimeError('Duplicate subject or subject leakage')
    print(f'{args.train_source}: train={len(train_rows)}, val={len(val_rows)}; '
          f'unseen {target}: test={len(target_rows)}', flush=True)
    if args.check_data:
        print('Data split checked; no training started.')
        return

    core.set_seed(args.seed)
    sys.path.insert(0, str(core.LEAD))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = previous.LEAD16().to(device)
    loaded = core.initialize_pretrained(model)
    trainable = configure(model, args.mode)
    print(f'Mode={args.mode}; pretrained tensors={loaded}; trainable parameters={trainable}', flush=True)
    cached = {r['subject_id']: previous.load_subject(args.data_root / (r['subject_id'] + '.npz'))[0]
              for r in train_rows}
    groups = {label: [r for r in train_rows if r['label'] == label] for label in (0, 1)}
    rng = np.random.default_rng(args.seed + 73)
    groups_lr = [{'params': list(model.disease_head.parameters()), 'lr': args.head_lr}]
    backbone = [p for name, p in model.named_parameters()
                if not name.startswith('disease_head.') and p.requires_grad]
    if backbone:
        groups_lr.append({'params': backbone, 'lr': args.backbone_lr})
    optimizer = torch.optim.AdamW(groups_lr, weight_decay=0.01)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    best_score, best_state, best_epoch, stale, history = -1., None, 0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        if args.mode == 'head':
            model.embedding.eval()
            model.encoder.eval()
        elif args.mode == 'last4':
            model.embedding.eval()
            for layer in model.encoder.attn_layers[:-4]:
                layer.eval()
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
            nn.utils.clip_grad_norm_((p for p in model.parameters() if p.requires_grad), 4.)
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()
        val_pred = previous.predict(model, val_rows, args.data_root, device, args.eval_windows_per_subject)
        val_score = previous.scores(val_pred)['auroc']
        history.append({'epoch': epoch, 'loss': float(np.mean(losses)), 'val_auroc': val_score})
        print(f'Epoch {epoch}: loss={np.mean(losses):.4f}, source VAL AUROC={val_score:.4f}', flush=True)
        if val_score > best_score + 1e-5:
            best_score, best_epoch, stale = val_score, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= args.patience:
            break

    model.load_state_dict(best_state)
    val_pred = previous.predict(model, val_rows, args.data_root, device, args.eval_windows_per_subject)
    external_pred = previous.predict(model, target_rows, args.data_root, device, args.eval_windows_per_subject)
    run = (args.output_root / args.mode / f'{args.train_source}_to_{target}' /
           f'seed{args.seed}_fold{args.fold}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}')
    run.mkdir(parents=True, exist_ok=False)
    torch.save(best_state, run / 'checkpoint.pth')
    save_csv(run / 'history.csv', history)
    save_csv(run / 'source_val_subject_predictions.csv', val_pred)
    save_csv(run / 'external_subject_predictions.csv', external_pred)
    summary = {'protocol': 'source subject-stratified 5 folds; target entirely unseen',
               'pipeline_id': meta['pipeline_id'], 'data_root': str(args.data_root.resolve()),
               'mode': args.mode, 'train_source': args.train_source, 'target_source': target,
               'seed': args.seed, 'fold': args.fold, 'pretrained_tensors_loaded': loaded,
               'trainable_parameters': trainable, 'head_lr': args.head_lr,
               'backbone_lr': args.backbone_lr, 'train_subject_ids': [r['subject_id'] for r in train_rows],
               'val_subject_ids': [r['subject_id'] for r in val_rows],
               'target_subject_ids': [r['subject_id'] for r in target_rows],
               'best_epoch': best_epoch, 'validation': previous.scores(val_pred),
               'external_fixed_0.5': previous.scores(external_pred)}
    (run / 'metrics.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Saved {run}', flush=True)


if __name__ == '__main__':
    main()
