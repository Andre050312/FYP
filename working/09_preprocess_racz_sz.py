"""Convert the Racz SZ/HC Neuroscan recordings to LEAD 200-Hz windows."""

from __future__ import annotations

import argparse
import json
import re
import zipfile
from pathlib import Path

import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt


FYP = Path(__file__).resolve().parents[1]
ARCHIVE = FYP / "downloaded_datasets/Racz_SZ/sch_resting_64ch_ec.zip"
OUTPUT = FYP / "LEAD-Model/dataset/L400/Racz-SZ"
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
            "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]


def properties(text: str) -> dict:
    return {key: int(value) for key, value in re.findall(
        r"^\s*(NumSamples|NumChannels|SampleFreqHz)\s*=\s*(\d+)\s*$",
        text.replace("\r", ""), flags=re.MULTILINE)}


def labels_from_rs3(text: str) -> list[str]:
    match = re.search(r"LABELS START_LIST[^\n]*\n(.*?)LABELS END_LIST",
                      text.replace("\r", ""), flags=re.DOTALL)
    if not match:
        raise ValueError("No channel labels in .rs3")
    return [line.strip().upper() for line in match.group(1).splitlines() if line.strip()]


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
        dats = sorted(n for n in archive.namelist() if n.endswith(".dat"))
        ids = [int(re.search(r"sch_(\d+)_ec\.dat$", n).group(1)) for n in dats]
        if len(dats) != 77 or len(set(ids)) != 77 or sum(x < 100 for x in ids) != 38 or sum(x >= 100 for x in ids) != 39:
            raise ValueError("Racz participant counts differ from data descriptor")
        output.mkdir(parents=True)
        band = butter(4, [0.5, 45], btype="bandpass", fs=1000, output="sos")
        n_total = 0
        counts = {}
        with (output / "X.dat").open("wb") as x_file, (output / "y.dat").open("wb") as y_file:
            for j, (name, sid) in enumerate(zip(dats, ids), 1):
                stem = name[:-4]
                params = properties(archive.read(stem + ".dap").decode("utf-8-sig"))
                channels = labels_from_rs3(archive.read(stem + ".rs3").decode("utf-8-sig"))
                if params["SampleFreqHz"] != 1000 or params["NumChannels"] != 69 or len(channels) != 64:
                    raise ValueError(f"Unexpected recording properties for {name}: {params}")
                if len(set(channels)) != len(channels) or any(c.upper() not in channels for c in CHANNELS):
                    raise ValueError(f"Missing/duplicate channels in {name}")
                data = np.frombuffer(archive.read(name), dtype="<f4")
                if data.size != params["NumSamples"] * 69:
                    raise ValueError(f"Incorrect DAT size for {name}")
                data = data.reshape(-1, 69)[:, [channels.index(c.upper()) for c in CHANNELS]]
                if not np.isfinite(data).all():
                    raise ValueError(f"Nonfinite raw data in {name}")
                # The DAT values are in microvolts with large DC offsets.
                data = sosfiltfilt(band, data, axis=0)
                data -= data.mean(axis=1, keepdims=True)
                data = resample_poly(data, 1, 5, axis=0).astype("float32")
                data = data[400:-400]  # discard 2 s at each edge after filtering
                windows = np.lib.stride_tricks.sliding_window_view(data, samples, axis=0)[::step]
                windows = np.transpose(windows, (0, 2, 1))
                good = np.isfinite(windows).all(axis=(1, 2)) & (np.max(np.abs(windows), axis=(1, 2)) <= 500)
                good &= (np.ptp(windows, axis=1).max(axis=1) <= 500)
                good &= (np.std(windows, axis=1).min(axis=1) >= 0.1)
                windows = windows[good]
                if len(windows) == 0 and samples == 400:
                    raise ValueError(f"No usable windows for {name}")
                for window in windows:
                    x_file.write(np.ascontiguousarray(window).tobytes())
                label = 1 if sid < 100 else 0
                target = np.tile(np.array([label, sid, 200], dtype="float32"), (len(windows), 1))
                y_file.write(target.tobytes())
                counts[sid] = len(windows)
                n_total += len(windows)
                print(f"[{j:02d}/77] {sid:03d}: {len(windows)} windows", flush=True)
    if n_total == 0:
        raise ValueError("No usable windows retained")
    meta = {"N": n_total, "T": samples, "C": 19, "channels": CHANNELS,
            "sampling_rate_list": [200], "label_mapping": {"HC": 0, "SZ": 1},
            "source": "Racz et al. Zenodo 14808296", "source_variant": "raw DAT; 0.5-45 Hz, 19-channel average reference",
            "subject_window_counts": counts, "X_path": "X.dat", "y_path": "y.dat"}
    (output / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"Saved {n_total} windows to {output}")


if __name__ == "__main__":
    main()
