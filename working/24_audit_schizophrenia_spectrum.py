"""Audit MSU/RepOD spectral differences without training or modifying EEG.

Outputs subject/channel band powers plus a compact JSON summary. Each subject
has equal weight in group summaries. Uses exactly the LEAD 2 s normalization.
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.signal import welch

ROOT = Path(__file__).resolve().parents[1]
BANDS = {'delta': (1, 4), 'theta': (4, 8), 'alpha': (8, 13),
         'beta': (13, 30), 'gamma': (30, 45)}
EXPECTED = {'MSU-SZ': (39, 45), 'RepOD-SZ': (14, 14)}


def write_csv(path, rows):
    with path.open('w', encoding='utf-8-sig', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def median(values):
    return float(np.median(values))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-root', type=Path,
                        default=ROOT / 'LEAD-Model/dataset/MSU_RepOD_20s')
    parser.add_argument('--output-dir', type=Path,
                        default=ROOT / 'output_Test/msu_repod_spectral_audit_v1')
    parser.add_argument('--max-chunks-per-subject', type=int, default=80)
    args = parser.parse_args()
    if args.max_chunks_per_subject < 1:
        parser.error('--max-chunks-per-subject must be positive')
    if args.output_dir.exists():
        raise FileExistsError(f'Refusing to overwrite {args.output_dir}')
    meta = json.loads((args.data_root / 'manifest.json').read_text(encoding='utf-8'))
    channels = meta['channels']
    if meta['pipeline_id'] != 'msu_repod_lead_20s_5s_200hz_v1' or len(channels) != 16:
        raise ValueError('Expected the original 16-channel MSU/RepOD dataset')
    subjects, electrodes = [], []
    for info in meta['subjects']:
        path = args.data_root / (info['subject_id'] + '.npz')
        with np.load(path) as stored:
            x = stored['x']
            label = int(stored['label'])
        if x.shape != (info['windows'], 4000, 16) or label != info['label'] or not np.isfinite(x).all():
            raise ValueError(f'Invalid data: {path}')
        chunks = x.reshape(-1, 400, 16)
        # Evenly sample across the recording so long RepOD sessions do not
        # disproportionately represent only the beginning of a recording.
        index = np.linspace(0, len(chunks) - 1,
                            min(len(chunks), args.max_chunks_per_subject), dtype=int)
        selected = chunks[index]
        raw_std = np.std(selected, axis=1)
        z = (selected - selected.mean(axis=1, keepdims=True)) / np.maximum(
            raw_std[:, None, :], 1e-6)
        freq, psd = welch(z, fs=200, nperseg=400, axis=1)
        # Mean over chunks, leaving one PSD per frequency and electrode.
        power = psd.mean(axis=0)
        total = power[(freq >= 1) & (freq < 45)].sum(axis=0)
        if np.any(total <= 0):
            raise ValueError(f'Zero spectral power: {path}')
        base = {'subject_id': info['subject_id'], 'source': info['source'],
                'label': label, 'windows': len(x), 'chunks_used': len(index)}
        subject = dict(base, median_chunk_std_raw_units=median(raw_std))
        for band, (low, high) in BANDS.items():
            relative = power[(freq >= low) & (freq < high)].sum(axis=0) / total
            subject[band] = float(relative.mean())
            for channel, value in zip(channels, relative):
                electrodes.append(dict(base, electrode=channel, band=band,
                                       relative_power=float(value)))
        subjects.append(subject)
    for source, counts in EXPECTED.items():
        actual = tuple(sum(s['source'] == source and s['label'] == label for s in subjects)
                       for label in (0, 1))
        if actual != counts:
            raise ValueError(f'Unexpected counts for {source}: {actual}')

    summary = {'method': '2 s LEAD-normalized chunks; Welch PSD; each subject weighted once',
               'max_chunks_per_subject': args.max_chunks_per_subject,
               'raw_unit_status': 'MSU .eea physical unit not confirmed; no unit conversion inferred',
               'groups': {}, 'electrode_alpha': [], 'alpha_leave_one_subject_out': {}}
    for source in EXPECTED:
        summary['groups'][source] = {}
        for label in (0, 1):
            group = [s for s in subjects if s['source'] == source and s['label'] == label]
            summary['groups'][source][str(label)] = {band: median([s[band] for s in group])
                                                     for band in BANDS}
        hc = [s for s in subjects if s['source'] == source and s['label'] == 0]
        sz = [s for s in subjects if s['source'] == source and s['label'] == 1]
        diffs = []
        for omitted in subjects:
            if omitted['source'] != source:
                continue
            a = [s['alpha'] for s in hc if s is not omitted]
            b = [s['alpha'] for s in sz if s is not omitted]
            diffs.append(median(b) - median(a))
        summary['alpha_leave_one_subject_out'][source] = {
            'min_sz_minus_hc': min(diffs), 'max_sz_minus_hc': max(diffs),
            'direction_stable': min(diffs) * max(diffs) > 0}
        for channel in channels:
            def values(label):
                return [r['relative_power'] for r in electrodes if
                        r['source'] == source and r['label'] == label and
                        r['electrode'] == channel and r['band'] == 'alpha']
            h, s = values(0), values(1)
            summary['electrode_alpha'].append({'source': source, 'electrode': channel,
                'hc_median': median(h), 'sz_median': median(s),
                'sz_minus_hc': median(s) - median(h)})
    args.output_dir.mkdir(parents=True, exist_ok=False)
    write_csv(args.output_dir / 'subject_bandpower.csv', subjects)
    write_csv(args.output_dir / 'electrode_bandpower.csv', electrodes)
    write_csv(args.output_dir / 'electrode_alpha_summary.csv', summary['electrode_alpha'])
    (args.output_dir / 'summary.json').write_text(json.dumps(summary, indent=2), encoding='utf-8')
    print(f'Saved audit to {args.output_dir}')
    for source in EXPECTED:
        a = summary['alpha_leave_one_subject_out'][source]
        print(source, 'alpha direction stable after removing any one subject:', a['direction_stable'])
    print('MSU .eea physical unit remains unverified; inspect dataset documentation before rescaling.')


if __name__ == '__main__':
    main()
