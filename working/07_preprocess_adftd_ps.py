"""Convert ds006036 denoised EEGLAB recordings into LEAD 200-Hz windows."""

from __future__ import annotations

import argparse
import csv
import json
import zipfile
from pathlib import Path

import mne
import numpy as np
from scipy.signal import resample_poly


FYP = Path(__file__).resolve().parents[1]
ARCHIVE = FYP / "downloaded_datasets/ds006036/on006036_v1.0.0.zip"
OUTPUT = FYP / "LEAD-Model/dataset/L400/ADFTD-PS"
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
            "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
RENAME = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}
LABEL = {"C": 0, "A": 1, "F": 2}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    parser.add_argument("--window-seconds", type=int, choices=(2, 20), default=2)
    args = parser.parse_args()
    output = args.output_root
    samples = args.window_seconds * 200
    step = 200 if samples == 400 else 1000
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite {output}")
    with zipfile.ZipFile(ARCHIVE) as archive:
        if archive.testzip() is not None:
            raise RuntimeError("Archive CRC failed")
        raw_rows = archive.read("participants.tsv").decode("utf-8-sig").splitlines()
        subjects = []
        for row in csv.DictReader(raw_rows, delimiter="\t"):
            name, group = row["participant_id"], row["Group"]
            sid = int(name.split("-")[1])
            if group not in LABEL:
                raise ValueError((name, group))
            entry = f"derivatives/eeglab/{name}/eeg/{name}_task-photomark_eeg.set"
            if entry not in archive.namelist():
                raise FileNotFoundError(entry)
            subjects.append((sid, LABEL[group], entry))
        if len(subjects) != 88 or len({sid for sid, _, _ in subjects}) != 88:
            raise ValueError("Expected 88 distinct subjects")
        output.mkdir(parents=True)
        data_file = output / "X.dat"
        label_file = output / "y.dat"
        counts = {}
        total = 0
        with data_file.open("wb") as x_out, label_file.open("wb") as y_out:
            for i, (sid, label, entry) in enumerate(subjects, 1):
                temp_path = output / "_current.set"
                temp_path.write_bytes(archive.read(entry))
                try:
                    raw = mne.io.read_raw_eeglab(temp_path, preload=True, verbose="ERROR")
                    if round(raw.info["sfreq"]) != 500:
                        raise ValueError(f"{entry}: expected 500 Hz")
                    raw.rename_channels({a: b for a, b in RENAME.items() if a in raw.ch_names})
                    if set(raw.ch_names) != set(CHANNELS):
                        raise ValueError(f"{entry}: channel mismatch {raw.ch_names}")
                    raw.pick(CHANNELS)
                    raw.reorder_channels(CHANNELS)
                    signal = resample_poly(raw.get_data().T, 2, 5, axis=0).astype("float32")
                    if not np.isfinite(signal).all():
                        raise ValueError(f"{entry}: nonfinite values")
                    windows = np.lib.stride_tricks.sliding_window_view(signal, samples, axis=0)[::step]
                    windows = np.transpose(windows, (0, 2, 1))
                    for window in windows:
                        x_out.write(np.ascontiguousarray(window).tobytes())
                    labels = np.tile(np.array([label, sid, 200], dtype="float32"), (len(windows), 1))
                    y_out.write(labels.tobytes())
                    counts[sid] = len(windows)
                    total += len(windows)
                    print(f"[{i:02d}/88] subject {sid:03d}: {len(windows)} windows", flush=True)
                finally:
                    temp_path.unlink(missing_ok=True)
        meta = {"N": total, "T": samples, "C": 19, "channels": CHANNELS,
                "SAMPLE_RATE_LIST": [200], "label_map": {"CN": 0, "AD": 1, "FTD": 2},
                "source": "OpenNeuro ds006036 via NEMAR on006036 v1.0.0",
                "source_variant": "dataset-provided EEGLAB derivatives, photostimulation",
                "subject_window_counts": counts, "X_path": "X.dat", "y_path": "y.dat"}
        (output / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        print(f"Saved {total} windows to {output}")


if __name__ == "__main__":
    main()
