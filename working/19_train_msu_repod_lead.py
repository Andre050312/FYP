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
    def __init__(self, chunk_seconds=2, channels=CHANNELS):
        super().__init__()
        from models.LEADv2 import Model
        cfg = SimpleNamespace(task_name='supervised', output_attention=False,
                              patch_len=50, stride=50, enc_in=16, seq_len=chunk_seconds * 200,
                              d_model=128, n_heads=8, e_layers=12, d_ff=256,
                              dropout=0.1, activation='gelu',
                              channel_names=','.join(channels),
                              montage_name='standard_1005', augmentations='patch', num_class=2)
        base = Model(cfg)
        self.embedding = base.enc_embedding
        self.encoder = base.encoder
        self.dropout = base.dropout
        self.disease_head = nn.Linear(16 * 128, 2)

    def add_spectral_branch(self):
        self.spectral_head = nn.Sequential(nn.LayerNorm(80), nn.Linear(80, 32),
                                           nn.GELU(), nn.Linear(32, 2))
        nn.init.zeros_(self.spectral_head[-1].weight)
        nn.init.zeros_(self.spectral_head[-1].bias)

    def add_hybrid_gated(self):
        self.band_head = nn.Sequential(nn.LayerNorm(80), nn.Linear(80, 32), nn.GELU(), nn.Linear(32, 2))
        self.stat_head = nn.Sequential(nn.LayerNorm(64), nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 2))
        self.fusion_gate = nn.Sequential(nn.LayerNorm(144), nn.Linear(144, 32),
                                         nn.GELU(), nn.Linear(32, 2))
        # Begin close to the pretrained LEAD path; let training learn how
        # much the two additional representations should contribute.
        nn.init.zeros_(self.fusion_gate[-1].weight)
        nn.init.constant_(self.fusion_gate[-1].bias, -3.0)

    def add_cwt_branch(self):
        # 24 Morlet-like frequency scales x 16 time bins, averaged over the
        # same common electrodes. LEAD keeps the full channel information.
        self.cwt_head = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 64),
                                      nn.GELU(), nn.Linear(64, 2))
        self.cwt_gate = nn.Sequential(nn.LayerNorm(384), nn.Linear(384, 1))
        nn.init.zeros_(self.cwt_gate[-1].weight)
        nn.init.constant_(self.cwt_gate[-1].bias, -3.0)

    @staticmethod
    def cwt_features(x):
        # Complex Morlet CWT via analytic Gaussian response in the frequency
        # domain; 20 s input only. No extra package or precomputed target data.
        freq = torch.fft.fftfreq(x.shape[1], d=1 / 200).to(x.device)
        centers = torch.logspace(0, np.log10(45), 24, device=x.device)
        sigma = (centers / 6).clamp_min(1e-6)
        response = torch.exp(-0.5 * ((freq[None, :] - centers[:, None]) /
                                      sigma[:, None]).square())
        spectrum = torch.fft.fft(x.permute(0, 2, 1), dim=-1)
        coefficients = torch.fft.ifft(spectrum[:, :, None, :] *
                                     response[None, None, :, :], dim=-1)
        energy = coefficients.abs().square().mean(dim=1)  # B, scales, time
        image = F.adaptive_avg_pool1d(torch.log1p(energy), 16)
        image = ((image - image.mean(dim=(1, 2), keepdim=True)) /
                 image.std(dim=(1, 2), keepdim=True, unbiased=False).clamp_min(1e-6))
        return image.flatten(1)

    def forward(self, x):
        rates = torch.full((len(x),), 200.0, device=x.device)
        tokens = self.embedding(x, rates)
        tokens, _, _ = self.encoder(tokens, attn_mask=None)
        if tokens.shape[1] % 16:
            raise RuntimeError('Unexpected channel token layout')
        cls = tokens.reshape(len(x), 16, -1, tokens.shape[-1])[:, :, -1]
        logits = self.disease_head(self.dropout(F.gelu(cls)).flatten(1))
        if hasattr(self, 'spectral_head') or hasattr(self, 'band_head'):
            spectrum = torch.fft.rfft(x, dim=1)
            power = spectrum.real.square() + spectrum.imag.square()
            frequency = torch.fft.rfftfreq(x.shape[1], d=1 / 200).to(x.device)
            total = power[:, (frequency >= 1) & (frequency < 45), :].sum(dim=1).clamp_min(1e-8)
            features = [power[:, (frequency >= low) & (frequency < high), :].sum(dim=1) / total
                        for low, high in MASK_BANDS.values()]
            band_features = torch.cat(features, dim=1)
            if hasattr(self, 'spectral_head'):
                logits = logits + self.spectral_head(band_features)
            if hasattr(self, 'band_head'):
                # Per-channel time-domain descriptors on the normalized signal.
                difference = x[:, 1:, :] - x[:, :-1, :]
                line = difference.abs().mean(dim=1)
                mobility = (difference.square().mean(dim=1) /
                            x.square().mean(dim=1).clamp_min(1e-6)).sqrt()
                skew = x.pow(3).mean(dim=1).clamp(-10, 10)
                kurtosis = x.pow(4).mean(dim=1).clamp(0, 30)
                stat_features = torch.cat((line, mobility, skew, kurtosis), dim=1)
                gate = torch.sigmoid(self.fusion_gate(torch.cat((band_features, stat_features), dim=1)))
                logits = logits + gate[:, :1] * self.band_head(band_features)
                logits = logits + gate[:, 1:] * self.stat_head(stat_features)
        if hasattr(self, 'cwt_head'):
            cwt = self.cwt_features(x)
            logits = logits + torch.sigmoid(self.cwt_gate(cwt)) * self.cwt_head(cwt)
        return logits


MASK_BANDS = {'omit_delta': (1, 4), 'omit_theta': (4, 8),
              'omit_alpha': (8, 13), 'omit_beta': (13, 30),
              'omit_gamma': (30, 45)}


def load_subject(path, mask_band='none', chunk_seconds=2):
    with np.load(path) as stored:
        x = np.asarray(stored['x'], dtype='float32')
        label = int(stored['label'])
    if x.ndim != 3 or x.shape[1:] != (4000, 16) or label not in (0, 1):
        raise ValueError(f'Unexpected data in {path}')
    if not np.isfinite(x).all():
        raise ValueError(f'Nonfinite data in {path}')
    # LEADv2 was pretrained on short windows. Each paper-style 20 s window
    # contains ten 2 s model inputs; aggregation remains at the subject level.
    chunk_samples = chunk_seconds * 200
    chunks = x.reshape(len(x), 20 // chunk_seconds, chunk_samples, 16)
    if mask_band != 'none':
        # Apply the same frequency removal to train, source validation, and
        # unseen target. Normalization follows removal, matching normal flow.
        frequency = np.fft.rfftfreq(chunk_samples, d=1 / 200)
        low, high = MASK_BANDS[mask_band]
        spectrum = np.fft.rfft(chunks, axis=2)
        spectrum[:, :, (frequency >= low) & (frequency < high), :] = 0
        chunks = np.fft.irfft(spectrum, n=chunk_samples, axis=2).astype('float32')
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


def predict(model, rows, root, device, max_windows, mask_band='none', chunk_seconds=2):
    model.eval()
    result = []
    with torch.no_grad():
        for row in rows:
            x, label = load_subject(root / (row['subject_id'] + '.npz'), mask_band, chunk_seconds)
            indices = np.linspace(0, len(x) - 1, min(len(x), max_windows), dtype=int)
            scores = []
            chunks = x[indices].reshape(-1, chunk_seconds * 200, 16)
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


def random_band_mask(x, probability):
    """Mask one random band per selected training chunk; keep evaluation intact."""
    if probability <= 0:
        return x
    chosen = torch.rand(len(x), device=x.device) < probability
    if not chosen.any():
        return x
    bands = list(MASK_BANDS.values())
    band_ids = torch.randint(len(bands), (len(x),), device=x.device)
    frequency = torch.fft.rfftfreq(x.shape[1], d=1 / 200).to(x.device)
    spectrum = torch.fft.rfft(x, dim=1)
    mask = torch.ones((len(x), len(frequency), 1), device=x.device)
    for index, (low, high) in enumerate(bands):
        selected = chosen & (band_ids == index)
        mask[selected] *= (~((frequency >= low) & (frequency < high)))[None, :, None]
    changed = torch.fft.irfft(spectrum * mask, n=x.shape[1], dim=1)
    changed = (changed - changed.mean(dim=1, keepdim=True)) / changed.std(dim=1, keepdim=True, unbiased=False).clamp_min(1e-6)
    return torch.where(chosen[:, None, None], changed, x)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train-source', choices=SOURCES, required=True)
    parser.add_argument('--fold', type=int, choices=range(5), required=True)
    parser.add_argument('--seed', type=int, default=41)
    parser.add_argument('--epochs', type=int, default=30)
    parser.add_argument('--patience', type=int, default=7)
    parser.add_argument('--steps-per-epoch', type=int, default=200)
    parser.add_argument('--batch-size', type=int, default=16)
    parser.add_argument('--subject-level-train', action='store_true')
    parser.add_argument('--subjects-per-class', type=int, default=2)
    parser.add_argument('--chunks-per-subject', type=int, default=4)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--mask-band', choices=('none', *MASK_BANDS), default='none')
    parser.add_argument('--train-random-band-mask-prob', type=float, default=0.0)
    parser.add_argument('--chunk-seconds', type=int, choices=(2, 4, 20), default=2)
    parser.add_argument('--spectral-branch', action='store_true')
    parser.add_argument('--hybrid-gated', action='store_true')
    parser.add_argument('--cwt-branch', action='store_true')
    parser.add_argument('--eval-windows-per-subject', type=int, default=8)
    parser.add_argument('--data-root', type=Path, default=FYP / 'LEAD-Model/dataset/MSU_RepOD_20s')
    parser.add_argument('--output-root', type=Path, default=FYP / 'output_Test/msu_repod_external')
    parser.add_argument('--check-data', action='store_true')
    args = parser.parse_args()
    if not 0 <= args.train_random_band_mask_prob <= 1:
        parser.error('--train-random-band-mask-prob must be between 0 and 1')
    if args.mask_band != 'none' and args.train_random_band_mask_prob:
        parser.error('Fixed removal and random training mask are separate experiments')
    if args.spectral_branch and args.hybrid_gated:
        parser.error('Spectral-only and gated hybrid branches are separate experiments')
    if args.cwt_branch and (args.chunk_seconds != 20 or args.spectral_branch or args.hybrid_gated):
        parser.error('CWT branch requires 20 s input and a separate experiment')
    if args.batch_size % 2 or min(args.batch_size, args.epochs, args.patience,
                                  args.steps_per_epoch, args.eval_windows_per_subject) < 1:
        parser.error('Counts must be positive and batch size even')
    if args.subject_level_train and (args.subjects_per_class < 1 or args.chunks_per_subject < 1):
        parser.error('Subject and chunk counts must be positive')
    meta = json.loads((args.data_root / 'manifest.json').read_text(encoding='utf-8'))
    if meta['pipeline_id'] not in (PIPELINE, 'msu_repod_lead_20s_5s_200hz_relative_artifact_v1') or meta['channels'] != CHANNELS:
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
    model = LEAD16(args.chunk_seconds).to(device)
    loaded = core.initialize_pretrained(model)
    if args.spectral_branch:
        model.add_spectral_branch()
        model.to(device)
    if args.hybrid_gated:
        model.add_hybrid_gated()
        model.to(device)
    if args.cwt_branch:
        model.add_cwt_branch()
        model.to(device)
    cached = {r['subject_id']: load_subject(args.data_root / (r['subject_id'] + '.npz'), args.mask_band, args.chunk_seconds)[0]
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
                count = args.subjects_per_class if args.subject_level_train else args.batch_size // 2
                selected = rng.choice(groups[label], size=count, replace=True)
                for row in selected:
                    x = cached[row['subject_id']]
                    if args.subject_level_train:
                        # Draw distinct chunks where possible; one subject has
                        # one label regardless of recording duration.
                        positions = rng.choice(len(x) * (20 // args.chunk_seconds),
                                               size=args.chunks_per_subject,
                                               replace=len(x) * (20 // args.chunk_seconds) < args.chunks_per_subject)
                        for pos in positions:
                            samples.append(x[pos // (20 // args.chunk_seconds), pos % (20 // args.chunk_seconds)])
                        labels.append(label)
                    else:
                        samples.append(x[rng.integers(len(x)), rng.integers(20 // args.chunk_seconds)])
                        labels.append(label)
            x = torch.from_numpy(np.stack(samples)).to(device)
            x = random_band_mask(x, args.train_random_band_mask_prob)
            y = torch.tensor(labels, device=device)
            logits = model(x)
            if args.subject_level_train:
                logits = logits.reshape(2 * args.subjects_per_class, args.chunks_per_subject, 2).mean(dim=1)
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.)
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()
        val_predictions = predict(model, val_rows, args.data_root, device, args.eval_windows_per_subject, args.mask_band, args.chunk_seconds)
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
    val_predictions = predict(model, val_rows, args.data_root, device, args.eval_windows_per_subject, args.mask_band, args.chunk_seconds)
    test_predictions = predict(model, target_rows, args.data_root, device, args.eval_windows_per_subject, args.mask_band, args.chunk_seconds)
    condition_root = (args.output_root / f'random_mask_p{args.train_random_band_mask_prob:g}'
                      if args.train_random_band_mask_prob else
                      args.output_root if args.mask_band == 'none' else args.output_root / args.mask_band)
    if args.spectral_branch:
        condition_root = condition_root / 'spectral_branch'
    if args.hybrid_gated:
        condition_root = condition_root / 'hybrid_gated'
    if args.cwt_branch:
        condition_root = condition_root / 'cwt_branch'
    if args.subject_level_train:
        condition_root = condition_root / f'subject_train_s{args.subjects_per_class}_c{args.chunks_per_subject}'
    run = condition_root / f'{args.train_source}_to_{target}' / f'seed{args.seed}_fold{args.fold}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}'
    run.mkdir(parents=True, exist_ok=False)
    torch.save(best_state, run / 'checkpoint.pth')
    for name, rows in [('source_val_subject_predictions.csv', val_predictions),
                       ('external_subject_predictions.csv', test_predictions), ('history.csv', history)]:
        with (run / name).open('w', newline='', encoding='utf-8-sig') as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader(); writer.writerows(rows)
    summary = {'protocol': 'source subject-stratified 5 folds; target entirely unseen',
               'pipeline_id': meta['pipeline_id'], 'data_root': str(args.data_root.resolve()),
               'train_source': args.train_source, 'target_source': target, 'seed': args.seed,
               'mask_band': args.mask_band,
               'chunk_seconds': args.chunk_seconds,
               'train_random_band_mask_prob': args.train_random_band_mask_prob,
               'spectral_branch': args.spectral_branch,
               'hybrid_gated': args.hybrid_gated,
               'cwt_branch': args.cwt_branch,
               'subject_level_train': args.subject_level_train,
               'subjects_per_class': args.subjects_per_class if args.subject_level_train else None,
               'chunks_per_subject': args.chunks_per_subject if args.subject_level_train else None,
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
