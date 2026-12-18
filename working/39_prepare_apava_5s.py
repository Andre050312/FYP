"""Restore original 5 s epochs from the overlapping APAVA L200 export."""
import argparse
import json
from pathlib import Path

import numpy as np


def main():
    root = Path(__file__).resolve().parents[1] / 'LEAD-Model/dataset'
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input-root', type=Path, default=root / 'L200/APAVA')
    parser.add_argument('--output-root', type=Path, default=root / 'L1000/APAVA')
    args = parser.parse_args()
    source = args.input_root
    meta = json.loads((source / 'meta.json').read_text(encoding='utf-8-sig'))
    n = meta['N']
    rates = np.repeat([200, 100, 50], [9, 4, 1])
    if (meta['T'], meta['C'], meta['STEP']) != (200, 16, 100) or n % len(rates):
        raise ValueError('Unexpected APAVA window layout')
    x = np.memmap(source / 'X.dat', dtype='float32', mode='r', shape=(n, 200, 16))
    y = np.memmap(source / 'y.dat', dtype='float32', mode='r', shape=(n, 3))
    labels = y.reshape(-1, len(rates), 3)
    if not np.all(labels[:, :, 2] == rates) or not np.all(labels[:, :, :2] == labels[:, :1, :2]):
        raise ValueError('Sampling-rate order or participant boundaries do not match the original export')

    epochs = np.empty((len(labels), 1000, 16), dtype='float32')
    for i in range(len(labels)):
        windows = x[i * len(rates): i * len(rates) + 9]
        if not np.isfinite(windows).all() or not np.array_equal(windows[:-1, 100:], windows[1:, :100]):
            raise ValueError(f'Overlapping samples do not match in epoch {i}')
        epochs[i, :200] = windows[0]
        epochs[i, 200:] = windows[1:, 100:].reshape(800, 16)

    output = args.output_root
    output.mkdir(parents=True, exist_ok=False)
    epochs.tofile(output / 'X.dat')
    np.ascontiguousarray(labels[:, 0]).tofile(output / 'y.dat')
    (output / 'meta.json').write_text(json.dumps({
        'N': len(epochs), 'T': 1000, 'C': 16, 'SAMPLE_RATE_LIST': [200],
        'source': str(source), 'window_seconds': 5,
    }, indent=2), encoding='utf-8')
    print(f'Saved {len(epochs)} original 5 s epochs to {output}')


if __name__ == '__main__':
    main()
