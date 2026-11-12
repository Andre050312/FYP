"""Audit RepOD/Racz SZ domain shift and run subject-level classical baselines.

Uses 200-Hz EEG, up to 80 evenly spaced windows per subject. A subject is one
independent example: no window from one person can appear on both sides of a
validation split. No target-dataset labels are used to tune a source model.
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
from scipy.signal import welch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


FYP = Path(__file__).resolve().parents[1]
DATA_ROOT = FYP / "LEAD-Model/dataset/L400"
OUTPUT_ROOT = FYP / "output_Test/sz_domain_audit"
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
            "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13),
         "beta": (13, 30), "gamma": (30, 45)}
SOURCES = ("RepOD", "Racz-SZ")


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--windows-per-subject", type=int, default=80)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    return parser.parse_args()


def load_dataset(name: str):
    root = DATA_ROOT / name
    meta = json.loads((root / "meta.json").read_text(encoding="utf-8"))
    if (int(meta["T"]), int(meta["C"]), list(meta["channels"])) != (400, 19, CHANNELS):
        raise ValueError(f"Shape or channel mismatch in {root}")
    n = int(meta["N"])
    if (root / "X.dat").stat().st_size != n * 400 * 19 * 4:
        raise ValueError(f"X.dat size mismatch in {root}")
    if (root / "y.dat").stat().st_size != n * 3 * 4:
        raise ValueError(f"y.dat size mismatch in {root}")
    x = np.memmap(root / "X.dat", dtype="float32", mode="r", shape=(n, 400, 19))
    y = np.memmap(root / "y.dat", dtype="float32", mode="r", shape=(n, 3))
    if not np.isfinite(y).all():
        raise ValueError(f"Nonfinite labels in {root}")
    ids = np.unique(y[y[:, 2] == 200, 1].astype(int))
    if len(ids) != (28 if name == "RepOD" else 77):
        raise ValueError(f"Unexpected subject count in {root}: {len(ids)}")
    labels = {}
    for sid in ids:
        values = np.unique(y[(y[:, 1] == sid) & (y[:, 2] == 200), 0].astype(int))
        if len(values) != 1 or values[0] not in (0, 1):
            raise ValueError(f"Inconsistent disease label: {name} subject {sid}")
        labels[sid] = int(values[0])
    counts = {key: sum(label == key for label in labels.values()) for key in (0, 1)}
    expected = {0: 14, 1: 14} if name == "RepOD" else {0: 39, 1: 38}
    if counts != expected:
        raise ValueError(f"Unexpected label distribution for {name}: {counts}")
    return x, y, labels


def one_window_features(window: np.ndarray):
    # Relative power avoids a false source signal from volts vs microvolts.
    f, psd = welch(window.astype("float64"), fs=200, nperseg=400, axis=0)
    total = np.trapz(psd[(f >= 1) & (f <= 45)], f[(f >= 1) & (f <= 45)], axis=0)
    if not np.isfinite(total).all() or (total <= 0).any():
        raise ValueError("Invalid EEG power")
    features = []
    summaries = {}
    for name, (lo, hi) in BANDS.items():
        selected = (f >= lo) & (f <= hi)
        band_power = np.trapz(psd[selected], f[selected], axis=0)
        relative = np.maximum(band_power / total, 1e-12)
        features.extend(np.log10(relative).tolist())
        summaries[name] = float(np.median(relative))
    return np.asarray(features), summaries


def extract_subjects(name, x, y, labels, max_windows):
    rows = []
    for sid, label in labels.items():
        indices = np.flatnonzero((y[:, 1] == sid) & (y[:, 2] == 200))
        chosen = indices[np.linspace(0, len(indices) - 1, min(max_windows, len(indices)), dtype=int)]
        vectors, band_values = [], {band: [] for band in BANDS}
        for index in chosen:
            window = np.asarray(x[index])
            if not np.isfinite(window).all():
                raise ValueError(f"Nonfinite EEG: {name}/{sid}/{index}")
            vector, bands = one_window_features(window)
            vectors.append(vector)
            for band, value in bands.items():
                band_values[band].append(value)
        rows.append({"source": name, "subject_id": int(sid), "label": int(label),
                     "available_windows": len(indices), "sampled_windows": len(chosen),
                     "features": np.median(vectors, axis=0),
                     **{f"relative_{band}": float(np.median(values)) for band, values in band_values.items()}})
    return rows


def classifier():
    return make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))


def score(y, probability):
    pred = (probability >= 0.5).astype(int)
    return {"subjects": len(y), "accuracy": float(accuracy_score(y, pred)),
            "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "auroc": float(roc_auc_score(y, probability)),
            "confusion_matrix_hc_sz": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def main():
    args = arguments()
    if args.windows_per_subject < 1:
        raise ValueError("--windows-per-subject must be positive")
    datasets = {name: load_dataset(name) for name in SOURCES}
    print("Data checks:", {name: {"subjects": len(v[2]),
                                  "HC": sum(x == 0 for x in v[2].values()),
                                  "SZ": sum(x == 1 for x in v[2].values())}
                           for name, v in datasets.items()})
    if args.check_data:
        print("No features extracted or model trained.")
        return
    run = args.output_root / (datetime.now().strftime("%Y%m%d_%H%M%S") + "_" + uuid4().hex[:8])
    run.mkdir(parents=True, exist_ok=False)
    rows = []
    for name, (x, y, labels) in datasets.items():
        rows.extend(extract_subjects(name, x, y, labels, args.windows_per_subject))
        print(f"Extracted subject features: {name}", flush=True)
    columns = ["source", "subject_id", "label", "available_windows", "sampled_windows"] + [f"relative_{b}" for b in BANDS]
    columns += [f"log_relative_{band}_{channel}" for band in BANDS for channel in CHANNELS]
    with (run / "subject_features.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        for row in rows:
            writer.writerow([row.get(k) for k in columns[:10]] + row["features"].tolist())
    summary = []
    for source in SOURCES:
        for label in (0, 1):
            group = [r for r in rows if r["source"] == source and r["label"] == label]
            summary.append({"source": source, "label": label, "subjects": len(group),
                            **{f"median_relative_{band}": float(np.median([r[f"relative_{band}"] for r in group]))
                               for band in BANDS}})
    with (run / "band_summary.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    external = []
    for source, target in (("RepOD", "Racz-SZ"), ("Racz-SZ", "RepOD")):
        train = [r for r in rows if r["source"] == source]
        test = [r for r in rows if r["source"] == target]
        x_train = np.stack([r["features"] for r in train])
        y_train = np.asarray([r["label"] for r in train])
        x_test = np.stack([r["features"] for r in test])
        y_test = np.asarray([r["label"] for r in test])
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
        p_cv = cross_val_predict(classifier(), x_train, y_train, cv=cv, method="predict_proba")[:, 1]
        fitted = classifier().fit(x_train, y_train)
        p_test = fitted.predict_proba(x_test)[:, 1]
        external.append({"train_source": source, "test_source": target,
                         "source_cv": score(y_train, p_cv), "external": score(y_test, p_test)})
        with (run / f"{source}_to_{target}_predictions.csv").open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=["subject_id", "true_label", "p_sz", "predicted_label"])
            writer.writeheader()
            writer.writerows({"subject_id": r["subject_id"], "true_label": r["label"],
                              "p_sz": float(p), "predicted_label": int(p >= 0.5)}
                             for r, p in zip(test, p_test))
        print(f"{source} -> {target}: external subject accuracy {external[-1]['external']['accuracy']:.3f}", flush=True)
    hc = [r for r in rows if r["label"] == 0]
    hc_x = np.stack([r["features"] for r in hc])
    hc_y = np.asarray([int(r["source"] == "Racz-SZ") for r in hc])
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=args.seed)
    source_p = cross_val_predict(classifier(), hc_x, hc_y, cv=cv, method="predict_proba")[:, 1]
    report = {"method": "subject-median relative band power (5 bands x 19 channels), L2 logistic regression",
              "seed": args.seed, "windows_per_subject": args.windows_per_subject,
              "source_to_target": external, "healthy_source_predictability": score(hc_y, source_p),
              "band_summary": summary}
    (run / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Healthy-source AUROC: {report['healthy_source_predictability']['auroc']:.3f}")
    print(f"Saved {run}")


if __name__ == "__main__":
    main()
