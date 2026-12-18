"""Prepare consecutive 20-second windows directly from continuous EEG recordings."""

import argparse
import csv
import importlib
import importlib.util
import json
import re
import tempfile
from math import gcd
from pathlib import Path
from zipfile import ZipFile

import mne
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

BASE = importlib.import_module('18_prepare_msu_repod')
RACZ = importlib.import_module('09_preprocess_racz_sz')
ROOT = BASE.FYP
DATASETS = ('MSU-SZ', 'RepOD-SZ', 'Racz-SZ', 'ADFTD-RS', 'ADFTD-PS', 'MDD-Mumtaz', 'APAVA')
CACHE = ROOT / 'LEAD-Model/dataset/FullEEG20s'
RATE = 200
WINDOW = 20 * RATE
ADFTD_LABELS = {'C': 0, 'A': 1, 'F': 2}


def select_channels(names, values):
    names = [re.sub(r'^EEG\s+|-LE$', '', name, flags=re.I).upper() for name in names]
    names = [BASE.ALIAS.get(name, name) for name in names]
    return values[:, [names.index(ch.upper()) for ch in BASE.CHANNELS]]


def read_mne(raw):
    rate = int(round(raw.info['sfreq']))
    if rate != raw.info['sfreq']:
        raise ValueError(f'Noninteger sampling rate: {raw.info["sfreq"]}')
    return select_channels(raw.ch_names, raw.get_data().T), rate


def msu_records():
    for archive, label in (('norm.zip', 0), ('sch.zip', 1)):
        with ZipFile(ROOT / 'downloaded_datasets/MSU_SZ' / archive) as z:
            for i, name in enumerate(sorted(n for n in z.namelist() if n.lower().endswith('.eea')), 1):
                x = np.fromstring(z.read(name).decode('ascii'), sep=' ', dtype='float32')
                if x.size != 16 * 7680:
                    raise ValueError(f'Unexpected MSU record size: {name}')
                yield f'MSU_{label}_{i:02d}', label, x.reshape(16, 7680).T, 128


def repod_records():
    for file in sorted((ROOT / 'downloaded_datasets/RepOD_raw').glob('*.edf')):
        match = re.fullmatch(r'([hs])\d{2}\.edf', file.name.lower())
        if match is None:
            raise ValueError(f'Unexpected RepOD file: {file}')
        yield f'RepOD_{file.stem.lower()}', int(match[1] == 's'), *read_mne(
            mne.io.read_raw_edf(file, preload=False, verbose='ERROR'))


def racz_records():
    with ZipFile(RACZ.ARCHIVE) as z:
        for name in sorted(n for n in z.namelist() if n.endswith('.dat')):
            sid = int(re.search(r'sch_(\d+)_ec\.dat$', name)[1])
            if sid in (21, 110):  # Known duplicate subjects in this archive.
                continue
            stem = name[:-4]
            meta = RACZ.properties(z.read(stem + '.dap').decode('utf-8-sig'))
            names = RACZ.labels_from_rs3(z.read(stem + '.rs3').decode('utf-8-sig'))
            x = np.frombuffer(z.read(name), dtype='<f4').reshape(meta['NumSamples'], meta['NumChannels'])
            yield str(sid), int(sid < 100), select_channels(names, x), meta['SampleFreqHz']


def adftd_records(dataset, rs_root, ps_archive):
    if dataset == 'ADFTD-RS':
        with (rs_root / 'participants.tsv').open(encoding='utf-8-sig', newline='') as stream:
            for row in csv.DictReader(stream, delimiter='\t'):
                sid = row['participant_id']
                path = rs_root / sid / 'eeg' / f'{sid}_task-eyesclosed_eeg.set'
                yield sid, ADFTD_LABELS[row['Group'].strip()], *read_mne(
                    mne.io.read_raw_eeglab(path, preload=False, verbose='ERROR'))
        return
    with ZipFile(ps_archive) as z, tempfile.TemporaryDirectory() as tmp:
        entries = set(z.namelist())
        participants = z.read('participants.tsv').decode('utf-8-sig').splitlines()
        for row in csv.DictReader(participants, delimiter='\t'):
            sid = row['participant_id']
            entry = f'{sid}/eeg/{sid}_task-photomark_eeg.set'
            path = Path(tmp) / Path(entry).name
            path.write_bytes(z.read(entry))
            sidecar = entry[:-4] + '.fdt'
            if sidecar in entries:
                path.with_suffix('.fdt').write_bytes(z.read(sidecar))
            yield sid, ADFTD_LABELS[row['Group'].strip()], *read_mne(
                mne.io.read_raw_eeglab(path, preload=False, verbose='ERROR'))
            path.unlink()
            path.with_suffix('.fdt').unlink(missing_ok=True)


def mdd_records():
    source = ROOT / 'LEAD-Model/data_preprocessing/MDD-Mumtaz/preprocess_mdd_mumtaz.py'
    spec = importlib.util.spec_from_file_location('mdd_preprocessing', source)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    for path, _, label, sid in module.discover(ROOT / 'LEAD-Model/raw_data/MDD-Mumtaz'):
        yield str(sid), label, *read_mne(mne.io.read_raw_edf(path, preload=False, verbose='ERROR'))


def cut_windows(signal, rate, window=WINDOW, stride=None):
    stride = window if stride is None else stride
    if not 0 < stride <= window:
        raise ValueError('Expected 0 < stride <= window')
    if signal.ndim != 2 or signal.shape[1] != len(BASE.CHANNELS) or not np.isfinite(signal).all():
        raise ValueError('Expected a finite continuous EEG signal with 16 channels')
    signal = signal - signal.mean(axis=1, keepdims=True)
    div = gcd(rate, RATE)
    signal = resample_poly(signal, RATE // div, rate // div, axis=0)
    signal = sosfiltfilt(butter(2, [1, 45], btype='bandpass', fs=RATE, output='sos'), signal, axis=0)
    count = 1 + (max(0, len(signal) - window) + stride - 1) // stride
    output = np.zeros((count, window, signal.shape[1]), dtype='float32')
    for i in range(count):
        start = i * stride
        part = signal[start:start + window]
        std = part.std(axis=0, keepdims=True)
        # Normalize only observed samples. The padded suffix stays exactly zero.
        output[i, :len(part)] = (part - part.mean(axis=0, keepdims=True)) / np.where(std > 0, std, 1)
    return output, len(signal)


def apava_epochs():
    folder = ROOT / 'LEAD-Model/dataset/L1000/APAVA'
    meta = json.loads((folder / 'meta.json').read_text(encoding='utf-8-sig'))
    if (meta['T'], meta['C'], meta['SAMPLE_RATE_LIST']) != (1000, 16, [200]):
        raise ValueError('Expected original APAVA 5 s epochs from 39_prepare_apava_5s.py')
    x = np.memmap(folder / 'X.dat', mode='r', dtype='float32', shape=(meta['N'], 1000, 16))
    y = np.memmap(folder / 'y.dat', mode='r', dtype='float32', shape=(meta['N'], 3))
    for sid in np.unique(y[:, 1]):
        ix = y[:, 1] == sid
        labels = np.unique(y[ix, 0])
        if len(labels) != 1 or not np.all(y[ix, 2] == RATE):
            raise ValueError(f'Invalid APAVA metadata for participant {sid}')
        part = x[ix]
        if not np.isfinite(part).all():
            raise ValueError(f'Nonfinite APAVA EEG for participant {sid}')
        part = (part - part.mean(1, keepdims=True)) / part.std(1, keepdims=True).clip(1e-8)
        yield str(int(sid)), int(labels[0]), part, len(part) * 1000


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset', choices=DATASETS, required=True)
    p.add_argument('--output-root', type=Path)
    p.add_argument('--window-seconds', type=int, choices=(5, 20), default=20)
    p.add_argument('--stride-seconds', type=int)
    p.add_argument('--rs-root', type=Path, default=ROOT.parent / 'OpenN')
    p.add_argument('--ps-archive', type=Path, default=ROOT / 'downloaded_datasets/ds006036/on006036_v1.0.0.zip')
    a = p.parse_args()
    stride_seconds = a.window_seconds if a.stride_seconds is None else a.stride_seconds
    if not 0 < stride_seconds <= a.window_seconds:
        p.error('Stride must be positive and not exceed window length')
    if a.dataset == 'APAVA' and (a.window_seconds, stride_seconds) != (5, 5):
        p.error('APAVA supports original 5 s epochs only')
    if a.output_root is None:
        suffix = f'_stride{stride_seconds}s' if stride_seconds != a.window_seconds else ''
        a.output_root = CACHE.with_name(f'FullEEG{a.window_seconds}s{suffix}')
    window = a.window_seconds * RATE
    output = a.output_root / a.dataset
    if output.exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    records = {'MSU-SZ': msu_records, 'RepOD-SZ': repod_records, 'Racz-SZ': racz_records,
               'MDD-Mumtaz': mdd_records}
    if a.dataset == 'APAVA':
        prepared = apava_epochs()
        channels = 'C3,C4,F3,F4,F7,F8,Fp1,Fp2,O1,O2,P3,P4,T7,T8,P7,P8'.split(',')
    else:
        source = records[a.dataset]() if a.dataset in records else adftd_records(a.dataset, a.rs_root, a.ps_archive)
        prepared = ((sid, label, *cut_windows(signal, rate, window, stride_seconds * RATE))
                    for sid, label, signal, rate in source)
        channels = BASE.CHANNELS
    a.output_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=a.output_root, prefix=f'.{a.dataset}-') as tmp:
        staging = Path(tmp) / a.dataset
        staging.mkdir()
        rows = []
        seen = set()
        for sid, label, windows, samples in prepared:
            if sid in seen:
                raise ValueError(f'Duplicate subject ID: {sid}')
            seen.add(sid)
            np.save(staging / f'{sid}.npy', windows, allow_pickle=False)
            rows.append({'subject_id': sid, 'label': label, 'windows': len(windows),
                         'samples': samples, 'padded_samples': (len(windows) - 1) * stride_seconds * RATE + window - samples})
            print(f'{sid}: {samples / RATE:.2f}s, {len(windows)} windows', flush=True)
        expected = {'MSU-SZ': 84, 'RepOD-SZ': 28, 'Racz-SZ': 75, 'ADFTD-RS': 88, 'ADFTD-PS': 88,
                    'MDD-Mumtaz': 58, 'APAVA': 23}
        if len(rows) != expected[a.dataset]:
            raise ValueError(f'Expected {expected[a.dataset]} subjects, found {len(rows)}')
        manifest = {'dataset': a.dataset, 'sampling_rate': RATE, 'channels': channels,
                    'window_seconds': a.window_seconds, 'stride_seconds': stride_seconds,
                    'source_kind': 'original_epochs' if a.dataset == 'APAVA' else 'continuous',
                    'subjects': rows}
        (staging / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        staging.rename(output)
    print(f'Saved {output}')


if __name__ == '__main__':
    main()
