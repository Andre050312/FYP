"""Check ASEEG EC/EO MAT files without assuming an electrode column order."""

from __future__ import annotations

import json
from pathlib import Path

import h5py
import numpy as np


ROOT = Path(__file__).resolve().parents[1] / "downloaded_datasets/ASEEG/extracted"
OUTPUT = Path(__file__).resolve().parents[1] / "output_Test/aseeg_data_check.json"


def main() -> None:
    summary = {}
    for condition in ("EC", "EO"):
        groups = {}
        for group, expected in (("normal", 50), ("sz", 51 if condition == "EC" else 47)):
            files = sorted((ROOT / condition / group).glob("*.mat"))
            if len(files) != expected:
                raise ValueError(f"{condition}/{group}: expected {expected}, got {len(files)}")
            ids = set()
            sample_lengths = []
            for file in files:
                ids.add(file.stem)
                with h5py.File(file) as h5:
                    if list(h5.keys()) != ["preprocessed_data"]:
                        raise ValueError(f"Unexpected keys: {file}")
                    data = h5["preprocessed_data"]
                    if len(data.shape) != 2 or data.shape[1] != 19 or data.shape[0] < 400 or data.dtype != np.dtype("float32"):
                        raise ValueError(f"Unexpected shape/dtype: {file}, {data.shape}, {data.dtype}")
                    sample_lengths.append(data.shape[0])
                    if not np.isfinite(data[:]).all():
                        raise ValueError(f"Nonfinite EEG: {file}")
            groups[group] = {"subjects": len(ids), "file_ids": sorted(ids),
                             "sample_length_min": min(sample_lengths),
                             "sample_length_max": max(sample_lengths),
                             "nonstandard_lengths": sum(n != 38400 for n in sample_lengths)}
        summary[condition] = groups
    if not set(summary["EO"]["normal"]["file_ids"]).issubset(summary["EC"]["normal"]["file_ids"]):
        raise ValueError("Normal IDs do not match across paradigms")
    if not set(summary["EO"]["sz"]["file_ids"]).issubset(summary["EC"]["sz"]["file_ids"]):
        raise ValueError("SZ IDs do not match across paradigms")
    summary["status"] = "shape, labels and finite-value checks passed"
    summary["model_ready"] = False
    summary["reason"] = "The published MAT files do not provide a verified 19-column electrode order."
    OUTPUT.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("ASEEG checks passed: EC 50 HC + 51 SZ; EO 50 HC + 47 SZ")
    print("LEAD evaluation pending verified electrode column order")
    print(f"Saved {OUTPUT}")


if __name__ == "__main__":
    main()
