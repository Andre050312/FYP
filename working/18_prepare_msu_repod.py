"""Prepare paper-aligned, 16-channel MSU/RepOD windows for LEADv2.

Creates one compressed NPZ per subject. This script never trains a model.
"""
from __future__ import annotations

import argparse
import json
import re
import zipfile
from itertools import chain
from pathlib import Path

import mne
import numpy as np
from scipy.signal import butter, sosfiltfilt, resample_poly

FYP = Path(__file__).resolve().parents[1]
CHANNELS = ['F7', 'F3', 'F4', 'F8', 'T7', 'C3', 'Cz', 'C4', 'T8',
            'P7', 'P3', 'Pz', 'P4', 'P8', 'O1', 'O2']
# Channel positions 1..16 from the original MSU dataset page.
MSU_CHANNELS = CHANNELS
ALIAS = {'T3': 'T7', 'T4': 'T8', 'T5': 'P7', 'T6': 'P8'}
PIPELINE = 'msu_repod_lead_20s_5s_200hz_v1'


def windows(signal, original_rate):
    # Bring different original references to the same 16-channel average reference.
    signal = signal - signal.mean(axis=0, keepdims=True)
    if original_rate == 250:
        signal = resample_poly(signal, 4, 5, axis=1)
    elif original_rate == 128:
        signal = resample_poly(signal, 25, 16, axis=1)
    else:
        raise ValueError(f'Unexpected sampling rate: {original_rate}')
    sos = butter(2, [1, 45], btype='bandpass', fs=200, output='sos')
    signal = sosfiltfilt(sos, signal, axis=1)
    length, step = 20 * 200, 5 * 200
    selected = []
    for start in range(0, signal.shape[1] - length + 1, step):
        part = signal[:, start:start + length]
        # Conservative gross-artifact screen in microvolts.
        if np.isfinite(part).all() and np.max(np.abs(part)) <= 10000 and np.max(np.ptp(part, axis=1)) <= 20000:
            selected.append(part.T.astype('float32'))
    return np.stack(selected) if selected else np.empty((0, length, len(CHANNELS)), dtype='float32')


def msu_records(raw_root):
    for group, label, expected in [('norm.zip', 0, 39), ('sch.zip', 1, 45)]:
        with zipfile.ZipFile(raw_root / group) as archive:
            names = sorted(n for n in archive.namelist() if n.lower().endswith('.eea'))
            if len(names) != expected or archive.testzip() is not None:
                raise ValueError(f'MSU {group} is incomplete')
            for index, name in enumerate(names, 1):
                values = np.fromstring(archive.read(name).decode('ascii'), sep=' ', dtype='float32')
                if values.size != 16 * 7680:
                    raise ValueError(f'Unexpected MSU dimensions: {name}: {values.size}')
                signal = values.reshape(16, 7680)
                signal = signal[[MSU_CHANNELS.index(ch) for ch in CHANNELS]]
                yield f'MSU_{label}_{index:02d}', 'MSU-SZ', label, windows(signal, 128)


def repod_records(raw_root):
    paths = sorted(raw_root.glob('*.edf'))
    if len(paths) != 28:
        raise ValueError(f'Expected 28 RepOD EDFs, found {len(paths)}')
    for path in paths:
        match = re.fullmatch(r'([hs])(\d{2})\.edf', path.name.lower())
        if not match:
            raise ValueError(f'Unexpected RepOD name: {path.name}')
        label = int(match.group(1) == 's')
        raw = mne.io.read_raw_edf(path, preload=False, verbose='ERROR')
        if int(raw.info['sfreq']) != 250:
            raise ValueError(f'Unexpected RepOD sampling rate: {path}')
        found = {ALIAS.get(ch.upper(), ch.upper()).upper(): i for i, ch in enumerate(raw.ch_names)}
        indexes = [found[ch.upper()] for ch in CHANNELS]
        signal = raw.get_data(picks=indexes) * 1e6
        yield f'RepOD_{match.group(1)}{match.group(2)}', 'RepOD-SZ', label, windows(signal, 250)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--msu-root', type=Path, default=FYP / 'downloaded_datasets/MSU_SZ')
    parser.add_argument('--repod-root', type=Path, default=FYP / 'downloaded_datasets/RepOD_raw')
    parser.add_argument('--output-root', type=Path, default=FYP / 'LEAD-Model/dataset/MSU_RepOD_20s')
    parser.add_argument('--check-input', action='store_true')
    args = parser.parse_args()
    if args.output_root.exists():
        raise FileExistsError(f'Refusing to overwrite: {args.output_root}')
    if args.check_input:
        for name in ('norm.zip', 'sch.zip'):
            with zipfile.ZipFile(args.msu_root / name) as archive:
                if archive.testzip() is not None:
                    raise ValueError(f'CRC failure in {name}')
        if len(list(args.repod_root.glob('*.edf'))) != 28:
            raise ValueError('RepOD requires 28 EDF files')
        print('Input files present and MSU ZIP CRC verified; no output written.')
        return
    args.output_root.mkdir(parents=True, exist_ok=False)
    manifest = []
    for sid, source, label, x in chain(msu_records(args.msu_root), repod_records(args.repod_root)):
        if len(x) == 0:
            raise ValueError(f'No retained windows for {sid}')
        np.savez_compressed(args.output_root / f'{sid}.npz', x=x, label=np.int64(label))
        manifest.append({'subject_id': sid, 'source': source, 'label': label, 'windows': len(x)})
        print(f'{sid}: {len(x)} windows', flush=True)
    (args.output_root / 'manifest.json').write_text(json.dumps({
        'pipeline_id': PIPELINE, 'channels': CHANNELS, 'sampling_rate': 200,
        'window_seconds': 20, 'step_seconds': 5, 'filter_hz': [1, 45],
        'reference': '16-channel common average',
        'artifact_max_abs_uv': 10000, 'artifact_max_p2p_uv': 20000,
        'subjects': manifest}, indent=2), encoding='utf-8')
    print(f'Saved {args.output_root}')


if __name__ == '__main__':
    main()
