"""Five source-validation folds with a completely unseen target EEG dataset.

For each direction, use four source folds for training and one for validation.
The entire target dataset is evaluated only after checkpoint and threshold
selection. Target labels never affect training or model selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from datetime import datetime
from pathlib import Path
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from torch import nn

import lead_sz_generalization_core as core


def source_folds(dataset, seed):
    if dataset.name == "Racz-SZ":
        return core.demographic_folds(dataset, seed)
    rng = np.random.default_rng(seed + 1009 * dataset.source_id)
    groups = {label: np.array(sorted(s for s, y in dataset.subject_labels.items() if y == label))
              for label in (0, 1)}
    blocks = {label: np.array_split(rng.permutation(ids), 5) for label, ids in groups.items()}
    return [sorted([int(s) for label in (0, 1) for s in blocks[label][fold]])
            for fold in range(5)]


def source_batch(dataset, train_ids, rng, batch_size):
    windows, labels = [], []
    for label in (0, 1):
        subjects = [sid for sid in train_ids if dataset.subject_labels[sid] == label]
        chosen = rng.choice(subjects, size=batch_size // 2,
                            replace=len(subjects) < batch_size // 2)
        indices = [int(rng.choice(dataset.subject_windows[int(sid)])) for sid in chosen]
        windows.append(dataset.windows(indices))
        labels.extend([label] * (batch_size // 2))
    order = rng.permutation(batch_size)
    return (torch.from_numpy(np.concatenate(windows)[order]),
            torch.tensor(np.asarray(labels)[order], dtype=torch.long))


def calibrated_threshold(rows):
    values = sorted({float(row["p_sz"]) for row in rows})
    candidates = [0.0, *[(a + b) / 2 for a, b in zip(values, values[1:])], 1.0]
    y = np.asarray([int(row["label"]) for row in rows])
    p = np.asarray([float(row["p_sz"]) for row in rows])
    return max(candidates, key=lambda t: (balanced_accuracy_score(y, p >= t), -abs(t - 0.5)))


def threshold_result(rows, threshold):
    y = np.asarray([int(row["label"]) for row in rows])
    p = np.asarray([float(row["p_sz"]) for row in rows])
    pred = p >= threshold
    return {"balanced_accuracy": float(balanced_accuracy_score(y, pred)),
            "confusion_matrix_hc_sz": confusion_matrix(y, pred, labels=[0, 1]).tolist()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-source", choices=core.SOURCES, required=True)
    parser.add_argument("--fold", type=int, choices=range(5), required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--eval-windows-per-subject", type=int, default=80)
    parser.add_argument("--data-root", type=Path,
                        default=core.FYP / "LEAD-Model/dataset/HarmonizedSZ")
    parser.add_argument("--output-root", type=Path,
                        default=core.FYP / "output_Test/sz_external_harmonized")
    parser.add_argument("--check-data", action="store_true")
    args = parser.parse_args()
    if (args.batch_size < 2 or args.batch_size % 2 or args.seed < 0
            or min(args.epochs, args.patience, args.steps_per_epoch,
                   args.eval_windows_per_subject) < 1 or args.learning_rate <= 0):
        parser.error("Invalid positive counts, seed, batch size, or learning rate")
    target = next(name for name in core.SOURCES if name != args.train_source)
    core.set_seed(args.seed)
    data = {name: core.SourceData(name, i, args.data_root)
            for i, name in enumerate(core.SOURCES)}
    if {ds.pipeline_id for ds in data.values()} != {"harmonized_sz_v1"}:
        raise ValueError("External evaluation requires both harmonized datasets")
    blocks = source_folds(data[args.train_source], args.seed)
    train_ids = sorted(s for fold, block in enumerate(blocks) if fold != args.fold for s in block)
    val_ids = blocks[args.fold]
    target_ids = sorted(data[target].subject_labels)
    if set(train_ids) & set(val_ids) or len(train_ids) + len(val_ids) != len(data[args.train_source].subject_labels):
        raise RuntimeError("Source split overlap or missing subjects")
    splits = {args.train_source: {"TRAIN": train_ids, "VAL": val_ids, "TEST": []},
              target: {"TRAIN": [], "VAL": [], "TEST": target_ids}}
    print(f"Source={args.train_source}: TRAIN={len(train_ids)}, VAL={len(val_ids)}; "
          f"unseen target={target}: TEST={len(target_ids)}", flush=True)
    if args.check_data:
        print("External split checked. No model built or training started.")
        return
    sys.path.insert(0, str(core.LEAD))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = core.GeneralizationLEAD("balanced").to(device)
    loaded = core.initialize_pretrained(model)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    rng = np.random.default_rng(args.seed + 73)
    history, best_score, best_epoch, best_state, stale = [], -float("inf"), 0, None, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for _ in range(args.steps_per_epoch):
            x, y = source_batch(data[args.train_source], train_ids, rng, args.batch_size)
            x, y = x.to(device), y.to(device)
            logits, _, _ = model(x, torch.full((len(x),), 200.0))
            loss = F.cross_entropy(logits, y)
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()
        validation, _, _ = core.evaluate(model, data, splits, "VAL", device,
                                          args.eval_windows_per_subject,
                                          sources=(args.train_source,))
        score = validation[args.train_source]["auroc"]
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)),
                        "source_val_auroc": score})
        print(f"Epoch {epoch}: source VAL AUROC={score:.4f}", flush=True)
        if score > best_score + 1e-5:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {key: value.detach().cpu().clone()
                          for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= args.patience:
            break
    model.load_state_dict(best_state)
    validation, val_rows, _ = core.evaluate(model, data, splits, "VAL", device,
                                              args.eval_windows_per_subject,
                                              sources=(args.train_source,))
    threshold = calibrated_threshold(val_rows)
    external, test_rows, _ = core.evaluate(model, data, splits, "TEST", device,
                                            args.eval_windows_per_subject,
                                            sources=(target,))
    run = (args.output_root / f"{args.train_source}_to_{target}" /
           f"seed{args.seed}_fold{args.fold}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}")
    run.mkdir(parents=True, exist_ok=False)
    torch.save(best_state, run / "checkpoint.pth")
    with (run / "history.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    core.save_predictions(run / "source_val_subject_predictions.csv", val_rows)
    core.save_predictions(run / "external_subject_predictions.csv", test_rows)
    summary = {"protocol": "four source folds train, one source fold validation; "
                            "entire target dataset unseen until final evaluation",
               "train_source": args.train_source, "test_source": target,
               "seed": args.seed, "fold": args.fold, "data_root": str(args.data_root.resolve()),
               "pretrained_tensors_loaded": loaded,
               "train_subject_ids": train_ids, "val_subject_ids": val_ids,
               "external_subject_ids": target_ids,
               "best_epoch": best_epoch, "epochs_completed": len(history),
               "validation": validation[args.train_source],
               "validation_selected_threshold": threshold,
               "external_fixed_0.5": external[target],
               "external_validation_threshold": threshold_result(test_rows, threshold)}
    (run / "metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Saved {run}")


if __name__ == "__main__":
    main()
