"""LEADv2 SZ domain generalization: train on two datasets, test on the third.

Three inputs: MSU-SZ and RepOD-SZ 20 s NPZ, Racz-SZ 2 s harmonized memmap.
Inputs use common channels and per-channel window normalization.
Target EEG and labels are not used for training or checkpoint selection.
Do not interpret this as the same protocol as the
earlier 20 s MSU/RepOD experiment.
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
from sklearn.metrics import balanced_accuracy_score, confusion_matrix, roc_auc_score
from torch import nn

import lead_sz_generalization_core as core
from importlib import import_module

BASE = import_module('19_train_msu_repod_lead')
ROOT = Path(__file__).resolve().parents[1]
SOURCES = ('MSU-SZ', 'RepOD-SZ', 'Racz-SZ')
METHODS = ('baseline', 'global_align', 'conditional_align', 'adversarial')
EXPERIMENT_VERSION = 'sz_lodo_v2'


class Data:
    def __init__(self, npz_root: Path, racz_root: Path, max_chunks: int | None, include_racz=True, window_seconds=2):
        self.window_samples = 200 * window_seconds
        manifest = json.loads((npz_root / 'manifest.json').read_text(encoding='utf-8'))
        if manifest['pipeline_id'] != BASE.PIPELINE or manifest['channels'] != BASE.CHANNELS:
            raise ValueError('Unexpected MSU/RepOD preprocessing manifest')
        self.npz_root = npz_root
        self.max_chunks = max_chunks
        self.racz = core.SourceData('Racz-SZ', 2, racz_root) if include_racz else None
        self.racz_channels = [core.CHANNELS.index(name) for name in BASE.CHANNELS]
        self.rows = {name: [] for name in SOURCES}
        for item in manifest['subjects']:
            if item['source'] not in SOURCES or item['label'] not in (0, 1):
                raise ValueError('Invalid subject metadata')
            self.rows[item['source']].append(dict(item))
        for sid, label in (self.racz.subject_labels.items() if include_racz else ()):
            self.rows['Racz-SZ'].append({'source': 'Racz-SZ', 'subject_id': f'Racz_{sid}',
                                          'local_id': sid, 'label': label,
                                          'windows': len(self.racz.subject_windows[sid])})
        expected = {'MSU-SZ': (39, 45), 'RepOD-SZ': (14, 14), 'Racz-SZ': (38, 37)}
        for name, counts in expected.items():
            if name == 'Racz-SZ' and not include_racz:
                continue
            got = tuple(sum(r['label'] == k for r in self.rows[name]) for k in (0, 1))
            if got != counts:
                raise ValueError(f'{name}: expected HC/SZ {counts}, found {got}')
        if len({r['subject_id'] for group in self.rows.values() for r in group}) != sum(map(len, self.rows.values())):
            raise ValueError('Subject IDs are not unique across sources')
        self.cache = {}

    def subject(self, row):
        sid = row['subject_id']
        if sid in self.cache:
            return self.cache[sid]
        if row['source'] == 'Racz-SZ':
            indices = self.racz.subject_windows[row['local_id']]
            # One dataset already supplies 2 s windows, with 1 s overlap.
            x = np.asarray(self.racz.x[indices, :, :][:, :, self.racz_channels], dtype='float32')
            x = x - x.mean(axis=2, keepdims=True)  # common 16-channel reference
        else:
            with np.load(self.npz_root / f'{sid}.npz') as f:
                if int(f['label']) != row['label']:
                    raise ValueError(f'Label mismatch: {sid}')
                x = np.asarray(f['x'], dtype='float32')
                if x.ndim != 3 or x.shape[1:] != (4000, 16):
                    raise ValueError(f'Expected continuous 20 s parent windows: {sid}')
                usable = (x.shape[1] // self.window_samples) * self.window_samples
                x = x[:, :usable].reshape(-1, self.window_samples, 16)
        if x.ndim != 3 or not len(x) or x.shape[1:] != (self.window_samples, 16) or not np.isfinite(x).all():
            raise ValueError(f'Invalid EEG: {sid}')
        # Equal cap by subject keeps long RepOD recordings from dominating
        # memory, training, or the patient-level prediction.
        if self.max_chunks is not None:
            x = x[np.linspace(0, len(x) - 1, min(self.max_chunks, len(x)), dtype=int)]
        mean = x.mean(axis=1, keepdims=True)
        std = x.std(axis=1, keepdims=True)
        x = ((x - mean) / np.maximum(std, 1e-6)).astype('float32')
        self.cache[sid] = x
        return x


def split_source(rows, seed, fold):
    rng = np.random.default_rng(seed)
    blocks = {label: np.array_split(rng.permutation([r for r in rows if r['label'] == label]), 5)
              for label in (0, 1)}
    val = [r for label in (0, 1) for r in blocks[label][fold]]
    train = [r for label in (0, 1) for k in range(5) if k != fold for r in blocks[label][k]]
    if {r['subject_id'] for r in train} & {r['subject_id'] for r in val}:
        raise RuntimeError('Subject leakage')
    return train, val


class Model(BASE.LEAD16):
    def __init__(self, adversarial=False):
        super().__init__(chunk_seconds=2)
        self.domain_head = (nn.Sequential(nn.Linear(128, 64), nn.GELU(), nn.Linear(64, 2))
                            if adversarial else None)

    def forward(self, x, grl=0.0):
        rates = torch.full((len(x),), 200.0, device=x.device)
        tokens = self.embedding(x, rates)
        tokens, _, _ = self.encoder(tokens, attn_mask=None)
        channel_cls = tokens.reshape(len(x), 16, -1, 128)[:, :, -1]
        flat = self.dropout(F.gelu(channel_cls)).flatten(1)
        shared = F.normalize(channel_cls.mean(dim=1), dim=1)
        disease = self.disease_head(flat)
        source = self.domain_head(core.ReverseGradient.apply(shared, grl)) if self.domain_head else None
        return disease, source, shared


class CWTCNN(nn.Module):
    """Input B x 400 x 16; output B x 128 from a 16 x 24 x 16 map."""
    def __init__(self):
        super().__init__()
        self.cnn = nn.Sequential(
            nn.Conv2d(16, 32, 3, padding=1), nn.BatchNorm2d(32), nn.GELU(),
            nn.MaxPool2d(2), nn.Conv2d(32, 64, 3, padding=1),
            nn.BatchNorm2d(64), nn.GELU(), nn.AdaptiveAvgPool2d(1), nn.Flatten(),
            nn.Linear(64, 128), nn.GELU())

    @staticmethod
    def matrix(x, normalize=True):
        if x.shape[1] > 1600 and len(x) > 8:
            return torch.cat([CWTCNN.matrix(batch, normalize) for batch in x.split(8)])
        freq = torch.fft.fftfreq(x.shape[1], d=1 / 200).to(x.device)
        centers = torch.logspace(0, np.log10(45), 24, device=x.device)
        sigma = (centers / 6).clamp_min(1e-6)
        response = torch.exp(-0.5 * ((freq[None] - centers[:, None]) / sigma[:, None]).square())
        spectrum = torch.fft.fft(x.permute(0, 2, 1), dim=-1)
        coefficients = torch.fft.ifft(spectrum[:, :, None] * response[None, None], dim=-1)
        energy = torch.log1p(coefficients.abs().square())
        time_bins = x.shape[1] // 25
        image = F.adaptive_avg_pool1d(energy.flatten(0, 2), time_bins).reshape(len(x), 16, 24, time_bins)
        if not normalize:
            return image
        image = (image - image.mean(dim=(2, 3), keepdim=True)) / image.std(
            dim=(2, 3), keepdim=True, unbiased=False).clamp_min(1e-6)
        return image

    def forward(self, x):
        return self.cnn(self.matrix(x))


class MatrixLEAD(nn.Module):
    """CWT matrix -> per-electrode CNN tokens -> pretrained LEAD encoder."""
    def __init__(self):
        super().__init__()
        self.lead = Model()
        self.patch_cnn = nn.Sequential(
            nn.Conv2d(1, 32, 3, padding=1), nn.GELU(),
            nn.Conv2d(32, 128, 3, padding=1), nn.GELU(),
            nn.AdaptiveAvgPool2d((1, 8)))
        self.token_norm = nn.LayerNorm(128)

    def forward(self, x, grl=0.0):
        image = CWTCNN.matrix(x)  # B, electrode, frequency, time
        b, c, f, t = image.shape
        tokens = self.patch_cnn(image.reshape(b * c, 1, f, t))
        tokens = tokens.squeeze(2).transpose(1, 2).reshape(b, c, 8, 128)
        position = self.lead.embedding.pos_embedding[:, :8].reshape(1, 1, 8, 128)
        coords = torch.as_tensor(self.lead.embedding.coords, dtype=x.dtype, device=x.device)
        channels = self.lead.embedding.channel_embedding(coords).reshape(1, c, 1, 128)
        tokens = self.token_norm(tokens + position + channels).reshape(b, c * 8, 128)
        encoded, _, _ = self.lead.encoder(tokens, attn_mask=None)
        cls = encoded.reshape(b, c, 8, 128)[:, :, -1]
        logits = self.lead.disease_head(self.lead.dropout(F.gelu(cls)).flatten(1))
        return logits, None, F.normalize(cls.mean(dim=1), dim=1)


class AlignedMatrixLEAD(MatrixLEAD):
    """Train CNN tokens toward LEAD waveform tokens; infer through CNN only."""
    def __init__(self):
        super().__init__()
        self.token_alignment_loss = None
        self.use_token_teacher = True

    def forward(self, x, grl=0.0):
        image = CWTCNN.matrix(x)
        b, c, f, t = image.shape
        tokens = self.patch_cnn(image.reshape(b * c, 1, f, t))
        tokens = tokens.squeeze(2).transpose(1, 2).reshape(b, c, 8, 128)
        position = self.lead.embedding.pos_embedding[:, :8].reshape(1, 1, 8, 128)
        coords = torch.as_tensor(self.lead.embedding.coords, dtype=x.dtype, device=x.device)
        channels = self.lead.embedding.channel_embedding(coords).reshape(1, c, 1, 128)
        tokens = self.token_norm(tokens + position + channels).reshape(b, c * 8, 128)
        self.token_alignment_loss = None
        if self.training and self.use_token_teacher:
            # The teacher sees source training EEG only. It is not used for
            # validation or external inference, and its weights stay frozen.
            self.lead.embedding.eval()
            with torch.no_grad():
                rates = torch.full((b,), 200.0, device=x.device)
                teacher = self.lead.embedding(x, rates)
            self.token_alignment_loss = F.mse_loss(
                F.layer_norm(tokens, (128,)), F.layer_norm(teacher, (128,)))
        encoded, _, _ = self.lead.encoder(tokens, attn_mask=None)
        cls = encoded.reshape(b, c, 8, 128)[:, :, -1]
        logits = self.lead.disease_head(self.lead.dropout(F.gelu(cls)).flatten(1))
        return logits, None, F.normalize(cls.mean(dim=1), dim=1)


class FrequencyMatrixLEAD(AlignedMatrixLEAD):
    def __init__(self, frequency_bins):
        super().__init__()
        self.patch_cnn[-1] = nn.AdaptiveAvgPool2d((frequency_bins, 8))
        # Keep eight time positions and fuse frequency regions within each one.
        if frequency_bins > 1:
            self.patch_cnn.append(nn.Conv2d(128, 128, (frequency_bins, 1)))


class CNNOnly(nn.Module):
    def __init__(self):
        super().__init__()
        self.cwt_cnn = CWTCNN()
        self.disease_head = nn.Linear(128, 2)

    def forward(self, x, grl=0.0):
        features = self.cwt_cnn(x)
        return self.disease_head(features), None, F.normalize(features, dim=1)


class LEADCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.lead = Model()
        self.cwt_cnn = CWTCNN()
        self.cnn_head = nn.Linear(128, 2)
        self.gate = nn.Parameter(torch.tensor(-2.0))

    def forward(self, x, grl=0.0):
        lead_logits, _, lead_features = self.lead(x)
        cnn_features = self.cwt_cnn(x)
        logits = lead_logits + torch.sigmoid(self.gate) * self.cnn_head(cnn_features)
        shared = F.normalize(lead_features + F.normalize(cnn_features, dim=1), dim=1)
        return logits, None, shared


def alignment(features, labels, domains, conditional):
    result = features.new_zeros(())
    classes = (0, 1) if conditional else (None,)
    for label in classes:
        left = features[(domains == 0) & ((labels == label) if label is not None else True)]
        right = features[(domains == 1) & ((labels == label) if label is not None else True)]
        if min(len(left), len(right)) < 1:
            raise ValueError('Balanced batch lacks a source/class group')
        # Features have unit norm. Sum over dimensions to keep the alignment
        # loss on a meaningful scale relative to cross-entropy.
        result = result + (left.mean(0) - right.mean(0)).square().sum()
        # A single example per group (batch size 4) has no defined spread.
        if min(len(left), len(right)) >= 2:
            result = result + 0.1 * (left.std(0) - right.std(0)).square().sum()
    return result / len(classes)


def sample_batch(data, train, rng, per_group):
    signals, labels, domains = [], [], []
    for domain, name in enumerate(train):
        for label in (0, 1):
            group = [r for r in train[name] if r['label'] == label]
            if not group:
                raise ValueError(f'No {label} subjects in {name}')
            for row in rng.choice(group, size=per_group, replace=True):
                windows = data.subject(row)
                signals.append(windows[rng.integers(len(windows))])
                labels.append(label)
                domains.append(domain)
    order = rng.permutation(len(signals))
    return (torch.from_numpy(np.stack(signals)[order]),
            torch.tensor(np.asarray(labels)[order], dtype=torch.long),
            torch.tensor(np.asarray(domains)[order], dtype=torch.long))


def predict(model, data, rows, device, max_windows):
    model.eval()
    out = []
    with torch.inference_mode():
        for row in rows:
            windows = data.subject(row)
            chosen = windows[np.linspace(0, len(windows) - 1,
                                         min(max_windows, len(windows)), dtype=int)]
            probs = []
            for start in range(0, len(chosen), 32):
                logits, _, _ = model(torch.from_numpy(chosen[start:start + 32]).to(device))
                probs.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
            out.append({'source': row['source'], 'subject_id': row['subject_id'],
                        'label': row['label'], 'p_sz': float(np.mean(probs)),
                        'windows_evaluated': len(chosen)})
    return out


def score(rows):
    y = np.asarray([r['label'] for r in rows]); p = np.asarray([r['p_sz'] for r in rows])
    if len(np.unique(y)) != 2:
        raise ValueError('Evaluation requires both classes')
    pred = p >= 0.5
    return {'subjects': len(rows), 'balanced_accuracy': float(balanced_accuracy_score(y, pred)),
            'auroc': float(roc_auc_score(y, p)),
            'probability_range': float(np.ptp(p)),
            'sz_minus_hc_mean_probability': float(p[y == 1].mean() - p[y == 0].mean()),
            'confusion_matrix_hc_sz': confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def write_csv(path, rows):
    with path.open('w', newline='', encoding='utf-8-sig') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader(); writer.writerows(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--target', choices=SOURCES, required=True)
    p.add_argument('--method', choices=METHODS, required=True)
    p.add_argument('--architecture', choices=('lead', 'cwt_cnn', 'lead_cwt_cnn',
                                              'cwt_cnn_lead_encoder',
                                              'cwt_cnn_lead_aligned'), default='lead')
    p.add_argument('--seed', type=int, default=41)
    p.add_argument('--fold', type=int, choices=range(5), required=True)
    p.add_argument('--epochs', type=int, default=25)
    p.add_argument('--patience', type=int, default=6)
    p.add_argument('--steps-per-epoch', type=int, default=100)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--learning-rate', type=float, default=1e-4)
    p.add_argument('--aux-weight', type=float, default=0.1)
    p.add_argument('--token-alignment-weight', type=float, default=0.1)
    p.add_argument('--matrix-frequency-bins', type=int, choices=(1, 4), default=1)
    p.add_argument('--matrix-encoder-depth', type=int, choices=(4, 12), default=12)
    p.add_argument('--source-only', action='store_true', help='Skip held-out dataset evaluation')
    p.add_argument('--window-seconds', type=int, choices=(2, 8, 20), default=2)
    p.add_argument('--train-source', choices=SOURCES, help='Use only this labeled training dataset')
    p.add_argument('--eval-windows-per-subject', type=int, default=80)
    p.add_argument('--max-chunks-per-subject', type=int, default=80)
    p.add_argument('--npz-root', type=Path, default=ROOT / 'LEAD-Model/dataset/MSU_RepOD_20s')
    p.add_argument('--racz-root', type=Path, default=ROOT / 'LEAD-Model/dataset/HarmonizedSZ')
    p.add_argument('--output-root', type=Path, default=ROOT / 'output_Test/sz_leave_one_dataset_out_v2')
    p.add_argument('--check-data', action='store_true')
    a = p.parse_args()
    if min(a.epochs, a.patience, a.steps_per_epoch, a.eval_windows_per_subject,
           a.max_chunks_per_subject, a.batch_size) < 1 or a.batch_size % 4:
        p.error('Positive counts required; batch size must be divisible by 4')
    if a.learning_rate <= 0 or a.aux_weight < 0 or a.token_alignment_weight < 0:
        p.error('Invalid learning rate or auxiliary weight')
    if a.architecture != 'lead' and a.method != 'baseline':
        p.error('CNN architectures currently use --method baseline only')
    if a.train_source and (a.train_source == a.target or a.method != 'baseline'):
        p.error('--train-source requires a different target and --method baseline')
    source_names = (a.train_source,) if a.train_source else tuple(name for name in SOURCES if name != a.target)
    if a.window_seconds != 2 and (a.train_source != 'MSU-SZ' or a.target != 'RepOD-SZ'
                                 or a.architecture != 'cwt_cnn_lead_aligned' or a.token_alignment_weight != 0):
        p.error('8 s and 20 s require MSU-SZ -> RepOD-SZ, cwt_cnn_lead_aligned and zero token alignment weight')
    data = Data(a.npz_root, a.racz_root, a.max_chunks_per_subject,
                include_racz='Racz-SZ' in (*source_names, a.target), window_seconds=a.window_seconds)
    train, val = {}, {}
    for i, name in enumerate(source_names):
        train[name], val[name] = split_source(data.rows[name], a.seed + i * 1009, a.fold)
        print(f'{name}: train={len(train[name])}, val={len(val[name])}')
    target_rows = data.rows[a.target]
    print(f'{a.target}: held-out test={len(target_rows)}')
    if a.check_data:
        print('Metadata and splits checked; no model built or training started.')
        return
    core.set_seed(a.seed)
    sys.path.insert(0, str(core.LEAD))
    device = torch.device('cuda:0' if torch.cuda.is_available() else 'cpu')
    model = (Model(adversarial=a.method == 'adversarial') if a.architecture == 'lead' else
             CNNOnly() if a.architecture == 'cwt_cnn' else
             LEADCNN() if a.architecture == 'lead_cwt_cnn' else
             FrequencyMatrixLEAD(a.matrix_frequency_bins) if a.architecture == 'cwt_cnn_lead_aligned' else MatrixLEAD()).to(device)
    loaded = (core.initialize_pretrained(model) if a.architecture == 'lead' else
              core.initialize_pretrained(model.lead) if a.architecture in
              ('lead_cwt_cnn', 'cwt_cnn_lead_aligned') else 0)
    if a.architecture == 'cwt_cnn_lead_aligned':
        model.use_token_teacher = a.window_seconds == 2
        model.lead.encoder.attn_layers = model.lead.encoder.attn_layers[:a.matrix_encoder_depth]
        for parameter in model.lead.embedding.parameters():
            parameter.requires_grad_(False)
    optimizer = torch.optim.AdamW(model.parameters(), lr=a.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=a.epochs)
    rng = np.random.default_rng(a.seed + 73)
    history, best_state, best_epoch, best_auc, stale = [], None, 0, -1.0, 0
    for epoch in range(1, a.epochs + 1):
        model.train(); losses, classification_losses, token_losses = [], [], []
        for step in range(a.steps_per_epoch):
            x, y, domains = sample_batch(data, train, rng, a.batch_size // (2 * len(train)))
            x, y, domains = x.to(device), y.to(device), domains.to(device)
            progress = ((epoch - 1) * a.steps_per_epoch + step + 1) / (a.epochs * a.steps_per_epoch)
            grl = (2 / (1 + np.exp(-10 * progress)) - 1) if a.method == 'adversarial' else 0.0
            disease, source, features = model(x, grl)
            primary = F.cross_entropy(disease, y)
            auxiliary = primary.new_zeros(())
            if a.method in ('global_align', 'conditional_align'):
                auxiliary = alignment(features, y, domains, a.method == 'conditional_align')
            elif a.method == 'adversarial':
                auxiliary = F.cross_entropy(source, domains)
            loss = primary + a.aux_weight * auxiliary
            if a.architecture == 'cwt_cnn_lead_aligned' and model.token_alignment_loss is not None:
                loss = loss + a.token_alignment_weight * model.token_alignment_loss
                token_losses.append(float(model.token_alignment_loss.detach()))
            classification_losses.append(float(primary.detach()))
            if not torch.isfinite(loss):
                raise RuntimeError('Nonfinite loss')
            optimizer.zero_grad(set_to_none=True)
            loss.backward(); nn.utils.clip_grad_norm_(model.parameters(), 4.0); optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()
        val_score = {name: score(predict(model, data, val[name], device, a.eval_windows_per_subject)) for name in val}
        mean_auc = float(np.mean([item['auroc'] for item in val_score.values()]))
        history.append({'epoch': epoch, 'train_loss': float(np.mean(losses)), 'val_mean_auroc': mean_auc,
                        'classification_loss': float(np.mean(classification_losses)),
                        'token_alignment_loss': float(np.mean(token_losses)) if token_losses else None,
                        **{f'val_{name}_probability_range': val_score[name]['probability_range'] for name in val},
                        **{f'val_{name}_class_probability_gap': val_score[name]['sz_minus_hc_mean_probability'] for name in val},
                        **{f'val_{name}_auroc': val_score[name]['auroc'] for name in val}})
        print(f'Epoch {epoch}: source VAL mean AUROC={mean_auc:.4f}', flush=True)
        if mean_auc > best_auc + 1e-5:
            best_auc, best_epoch, stale = mean_auc, epoch, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
        if stale >= a.patience:
            break
    model.load_state_dict(best_state)
    val_predictions = [r for name in val for r in predict(model, data, val[name], device, a.eval_windows_per_subject)]
    # First access to target EEG occurs after checkpoint selection.
    target_predictions = [] if a.source_only else predict(model, data, target_rows, device, a.eval_windows_per_subject)
    run = (a.output_root / a.architecture / a.method / f'target_{a.target}' /
           f'seed{a.seed}_fold{a.fold}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}')
    run.mkdir(parents=True, exist_ok=False)
    torch.save(best_state, run / 'checkpoint.pth')
    write_csv(run / 'history.csv', history)
    write_csv(run / 'source_val_subject_predictions.csv', val_predictions)
    if target_predictions:
        write_csv(run / 'external_subject_predictions.csv', target_predictions)
    result = {'experiment_version': EXPERIMENT_VERSION,
              'protocol': 'source-only checkpoint selection with an independent target dataset',
              'method': a.method, 'architecture': a.architecture,
              'target': a.target, 'sources': list(train), 'seed': a.seed, 'fold': a.fold,
              'pretrained_tensors_loaded': loaded, 'best_epoch': best_epoch,
              'batch_size': a.batch_size, 'steps_per_epoch': a.steps_per_epoch, 'epochs': a.epochs,
              'aux_weight': a.aux_weight, 'eval_windows_per_subject': a.eval_windows_per_subject,
              'token_alignment_weight': (a.token_alignment_weight if
                                         a.architecture == 'cwt_cnn_lead_aligned' else None),
              'matrix_frequency_bins': a.matrix_frequency_bins,
              'matrix_encoder_depth': a.matrix_encoder_depth,
              'source_only': a.source_only,
              'max_chunks_per_subject': a.max_chunks_per_subject,
              'window_seconds': a.window_seconds,
              'preprocessing_note': f'Common 16 channels, 200 Hz, {a.window_seconds} s normalized windows',
              'train_subject_ids': {name: [r['subject_id'] for r in group] for name, group in train.items()},
              'val_subject_ids': {name: [r['subject_id'] for r in group] for name, group in val.items()},
              'target_subject_ids': [r['subject_id'] for r in target_rows],
              'validation': {name: score([r for r in val_predictions if r['source'] == name]) for name in val},
              'external': score(target_predictions) if target_predictions else None}
    (run / 'metrics.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
    print(f"External target {a.target}: {result['external']}")
    print(f'Saved {run}')


if __name__ == '__main__':
    main()
