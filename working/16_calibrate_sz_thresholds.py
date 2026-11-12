"""Choose one subject-level threshold per fold from validation predictions only.

Reads completed harmonized five-fold runs. It never changes model weights.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import balanced_accuracy_score, confusion_matrix


FYP = Path(__file__).resolve().parents[1]
METHODS = ("balanced", "adversarial", "consistency", "conditional")
SOURCES = ("RepOD", "Racz-SZ")


def read_rows(path):
    with path.open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if not rows or {row["source"] for row in rows} != set(SOURCES):
        raise ValueError(f"Missing source predictions: {path}")
    return rows


def source_ba(rows, source, threshold):
    selected = [row for row in rows if row["source"] == source]
    y = np.asarray([int(row["label"]) for row in selected])
    p = np.asarray([float(row["p_sz"]) for row in selected])
    if set(y) != {0, 1}:
        raise ValueError(f"Missing class for {source}")
    return float(balanced_accuracy_score(y, p >= threshold))


def choose_threshold(validation):
    values = sorted({float(row["p_sz"]) for row in validation})
    candidates = [0.0, *[(a + b) / 2 for a, b in zip(values, values[1:])], 1.0]
    return max(candidates, key=lambda t: (
        np.mean([source_ba(validation, source, t) for source in SOURCES]),
        -abs(t - 0.5)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-root", type=Path,
                        default=FYP / "output_Test/generalization_harmonized")
    parser.add_argument("--output", type=Path,
                        default=FYP / "output_Test/generalization_harmonized/threshold_summary.csv")
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(f"Refusing to overwrite {args.output}")
    output = []
    for method in METHODS:
        for fold in range(5):
            files = list((args.input_root / method).glob(
                f"cv5_harmonized_demo_seed41_fold{fold}_*/metrics.json"))
            if len(files) != 1:
                raise ValueError(f"Expected one completed run for {method}/fold{fold}; found {len(files)}")
            run = files[0].parent
            meta = json.loads(files[0].read_text(encoding="utf-8"))
            if (meta.get("fold") != fold or meta.get("method") != method
                    or meta.get("pipeline_id") != "harmonized_sz_v1"):
                raise ValueError(f"Run metadata mismatch: {run}")
            val = read_rows(run / "val_subject_predictions.csv")
            test = read_rows(run / "test_subject_predictions.csv")
            if {(r["source"], r["subject_id"]) for r in val} & {
                    (r["source"], r["subject_id"]) for r in test}:
                raise ValueError(f"Validation/test subject overlap: {run}")
            threshold = choose_threshold(val)
            for source in SOURCES:
                selected = [r for r in test if r["source"] == source]
                y = np.asarray([int(r["label"]) for r in selected])
                p = np.asarray([float(r["p_sz"]) for r in selected])
                for label, t in (("fixed_0.5", 0.5), ("validation_selected", threshold)):
                    output.append({"method": method, "fold": fold, "source": source,
                                   "threshold_rule": label, "threshold": t,
                                   "val_macro_source_ba": float(np.mean([
                                       source_ba(val, name, t) for name in SOURCES])),
                                   "test_balanced_accuracy": float(balanced_accuracy_score(y, p >= t)),
                                   "test_confusion_hc_sz": json.dumps(
                                       confusion_matrix(y, p >= t, labels=[0, 1]).tolist()),
                                   "run": str(run)})
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(output[0]))
        writer.writeheader()
        writer.writerows(output)
    print(f"Saved {args.output}; {len(output)} rows")


if __name__ == "__main__":
    main()
