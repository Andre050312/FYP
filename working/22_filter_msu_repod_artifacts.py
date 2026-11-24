"""Make a stricter, subject-relative artifact-screened dataset from baseline NPZs.

No model training. No labels are used to set thresholds. Existing data stays intact.
The paper describes conservative rejection but gives no numeric threshold; the
ratios here are an experimental choice, not a claimed paper reproduction.
"""
import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BASE_ID = 'msu_repod_lead_20s_5s_200hz_v1'
NEW_ID = 'msu_repod_lead_20s_5s_200hz_relative_artifact_v1'


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--input-root', type=Path, default=ROOT / 'LEAD-Model/dataset/MSU_RepOD_20s')
    p.add_argument('--output-root', type=Path, default=ROOT / 'LEAD-Model/dataset/MSU_RepOD_20s_artifact_v1')
    p.add_argument('--peak-ratio', type=float, default=4.0)
    p.add_argument('--p2p-ratio', type=float, default=4.0)
    p.add_argument('--check-only', action='store_true')
    args = p.parse_args()
    if min(args.peak_ratio, args.p2p_ratio) <= 1:
        p.error('Ratios must exceed 1')
    if args.output_root.exists() and not args.check_only:
        raise FileExistsError(args.output_root)
    meta = json.loads((args.input_root / 'manifest.json').read_text(encoding='utf-8'))
    if meta['pipeline_id'] != BASE_ID:
        raise ValueError('Input must be the original baseline dataset')
    if not args.check_only:
        args.output_root.mkdir(parents=True, exist_ok=False)
    rows = []
    for row in meta['subjects']:
        with np.load(args.input_root / (row['subject_id'] + '.npz')) as f:
            x = f['x']
            label = int(f['label'])
        if label != row['label'] or len(x) != row['windows'] or x.shape[1:] != (4000, 16):
            raise ValueError(f'Invalid subject: {row["subject_id"]}')
        # Max per-channel amplitude and peak-to-peak per 20-second window.
        peak = np.max(np.abs(x), axis=(1, 2))
        p2p = np.max(np.ptp(x, axis=1), axis=1)
        peak_limit = args.peak_ratio * max(float(np.median(peak)), 1e-6)
        p2p_limit = args.p2p_ratio * max(float(np.median(p2p)), 1e-6)
        keep = np.isfinite(x).all(axis=(1, 2)) & (peak <= peak_limit) & (p2p <= p2p_limit)
        if not keep.any():
            raise ValueError(f'No windows remain for {row["subject_id"]}')
        updated = dict(row, windows=int(keep.sum()), original_windows=len(x),
                       rejected_windows=int((~keep).sum()), peak_limit=float(peak_limit),
                       p2p_limit=float(p2p_limit))
        rows.append(updated)
        print(f'{row["subject_id"]}: {int(keep.sum())}/{len(x)} retained')
        if not args.check_only:
            np.savez_compressed(args.output_root / (row['subject_id'] + '.npz'),
                                x=x[keep], label=np.int64(label))
    print('SUMMARY')
    for source in ('MSU-SZ', 'RepOD-SZ'):
        chosen = [r for r in rows if r['source'] == source]
        print(source, 'subjects=', len(chosen), 'retained=', sum(r['windows'] for r in chosen),
              'rejected=', sum(r['rejected_windows'] for r in chosen))
    if not args.check_only:
        meta.update(pipeline_id=NEW_ID, parent_pipeline_id=BASE_ID,
                    artifact_policy={'peak_ratio': args.peak_ratio, 'p2p_ratio': args.p2p_ratio,
                                     'threshold_basis': 'per-subject median of 20-second window metrics',
                                     'note': 'experimental ratios; paper has no numeric cutoff'}, subjects=rows)
        (args.output_root / 'manifest.json').write_text(json.dumps(meta, indent=2), encoding='utf-8')
        print(f'Saved {args.output_root}')


if __name__ == '__main__':
    main()
