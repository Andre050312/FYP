"""Four controlled LEADv2 experiments for SZ cross-dataset generalization.

Methods: balanced, adversarial, consistency, conditional.
Each run uses identical subject-stratified splits of RepOD and Racz-SZ.
Val selects the checkpoint; TEST is evaluated only after selection.
"""

from __future__ import annotations

import argparse
import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from uuid import uuid4

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.autograd import Function


FYP = Path(__file__).resolve().parents[1]
LEAD = FYP / "LEAD-Model"
DATA_ROOT = LEAD / "dataset/L400"
OUTPUT_ROOT = FYP / "output_Test/generalization"
PRETRAIN = LEAD / "checkpoints/LEADv2/pretrain_lead/LEADv2/P-Base/nh8_el12_dm128_df256_seed41/checkpoint.pth"
RACZ_DEMOGRAPHICS = FYP / "working/racz_demographics.csv"
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
            "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
SOURCES = ("RepOD", "Racz-SZ")
METHODS = ("balanced", "adversarial", "consistency", "conditional")
# Exact duplicate raw .dat recordings in the downloaded Racz archive.
# Keep the lower subject ID of each pair. Check the converted arrays again
# before excluding anything, so a changed dataset cannot be silently altered.
RACZ_DUPLICATES = {21: 2, 110: 108}


def arguments(fixed_method=None):
    parser = argparse.ArgumentParser(description=__doc__)
    if fixed_method is None:
        parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--seed", type=int, default=41)
    parser.add_argument("--fold", type=int, choices=range(5), default=None,
                        help="Subject-stratified five-fold CV; use 0, 1, 2, 3, or 4")
    parser.add_argument("--demographic-balanced", action="store_true",
                        help="Balance Racz-SZ fold age and sex within each disease class")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=32, help="Must be divisible by four")
    parser.add_argument("--steps-per-epoch", type=int, default=200)
    parser.add_argument("--eval-windows-per-subject", type=int, default=80)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--aux-weight", type=float, default=0.1)
    parser.add_argument("--check-data", action="store_true")
    parser.add_argument("--data-root", type=Path, default=DATA_ROOT,
                        help="Parent directory containing RepOD and Racz-SZ memmaps")
    parser.add_argument("--output-root", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    if fixed_method is not None:
        args.method = fixed_method
    if args.seed < 0 or min(args.epochs, args.patience, args.steps_per_epoch, args.eval_windows_per_subject) < 1:
        parser.error("Seed must be nonnegative and training/evaluation counts positive")
    if args.batch_size < 4 or args.batch_size % 4:
        parser.error("--batch-size must be divisible by four")
    if args.learning_rate <= 0 or args.aux_weight < 0:
        parser.error("Invalid learning rate or auxiliary weight")
    if args.demographic_balanced and args.fold is None:
        parser.error("--demographic-balanced requires --fold")
    return args


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


class SourceData:
    def __init__(self, name, source_id, data_root=DATA_ROOT):
        folder = data_root / name
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if int(meta["T"]) != 400 or int(meta["C"]) != 19 or meta["channels"] != CHANNELS:
            raise ValueError(f"Incompatible data in {folder}")
        n = int(meta["N"])
        if (folder / "X.dat").stat().st_size != n * 400 * 19 * 4 or (folder / "y.dat").stat().st_size != n * 3 * 4:
            raise ValueError(f"Broken memmap files in {folder}")
        self.name = name
        self.source_id = source_id
        self.pipeline_id = meta.get("pipeline_id")
        self.x = np.memmap(folder / "X.dat", dtype="float32", mode="r", shape=(n, 400, 19))
        self.y = np.memmap(folder / "y.dat", dtype="float32", mode="r", shape=(n, 3))
        self.subject_windows = {}
        self.subject_labels = {}
        selected = np.flatnonzero(self.y[:, 2] == 200)
        for sid in np.unique(self.y[selected, 1].astype(int)):
            indices = selected[self.y[selected, 1].astype(int) == sid]
            labels = np.unique(self.y[indices, 0].astype(int))
            if len(labels) != 1 or int(labels[0]) not in (0, 1):
                raise ValueError(f"Conflicting labels for {name}/{sid}")
            self.subject_windows[int(sid)] = indices
            self.subject_labels[int(sid)] = int(labels[0])
        expected = (14, 14) if name == "RepOD" else (39, 38)
        observed = tuple(sum(v == k for v in self.subject_labels.values()) for k in (0, 1))
        if observed != expected:
            raise ValueError(f"Unexpected HC/SZ counts in {name}: {observed}")
        self.excluded_duplicate_subjects = {}
        self.demographics = {}
        if name == "Racz-SZ":
            for duplicate, retained in RACZ_DUPLICATES.items():
                a, b = self.subject_windows[duplicate], self.subject_windows[retained]
                if (self.subject_labels[duplicate] != self.subject_labels[retained]
                        or len(a) != len(b) or not np.array_equal(self.x[a], self.x[b])):
                    raise ValueError(f"Expected exact duplicate Racz recordings {duplicate}/{retained}")
                del self.subject_windows[duplicate]
                del self.subject_labels[duplicate]
                self.excluded_duplicate_subjects[duplicate] = retained
            with RACZ_DEMOGRAPHICS.open(newline="", encoding="utf-8") as stream:
                for row in csv.DictReader(stream):
                    sid = int(row["subject_id"])
                    self.demographics[sid] = (int(row["age_years"]), row["sex"].lower())
            if (not set(self.subject_labels).issubset(self.demographics)
                    or any(self.demographics[sid][1] not in ("m", "f") for sid in self.subject_labels)):
                raise ValueError("Racz-SZ demographics missing age or sex")

    def windows(self, indices):
        x = np.array(self.x[indices], copy=True)
        if not np.isfinite(x).all():
            raise ValueError(f"Nonfinite EEG in {self.name}")
        mean = x.mean(axis=1, keepdims=True)
        std = x.std(axis=1, keepdims=True)
        std[std == 0] = 1.0
        return (x - mean) / std


def demographic_folds(data, seed):
    """Choose five class-stratified folds using demographics only, never EEG or scores."""
    rng = np.random.default_rng(seed + 1009 * data.source_id)
    classes = {label: np.array(sorted(s for s, y in data.subject_labels.items() if y == label))
               for label in (0, 1)}
    global_age = {label: np.mean([data.demographics[s][0] for s in ids]) for label, ids in classes.items()}
    global_female = {label: np.mean([data.demographics[s][1] == "f" for s in ids])
                     for label, ids in classes.items()}
    expected_gap = global_age[1] - global_age[0]
    best_score, best = float("inf"), None
    for _ in range(5000):
        candidate = {label: np.array_split(rng.permutation(ids), 5) for label, ids in classes.items()}
        age = {label: np.array([np.mean([data.demographics[s][0] for s in block])
                                for block in candidate[label]]) for label in (0, 1)}
        female = {label: np.array([np.mean([data.demographics[s][1] == "f" for s in block])
                                   for block in candidate[label]]) for label in (0, 1)}
        gap = age[1] - age[0]
        score = (sum(np.mean(((age[label] - global_age[label]) / 10) ** 2)
                     + 0.5 * np.mean(((female[label] - global_female[label]) / 0.25) ** 2)
                     for label in (0, 1))
                 + np.mean(((gap - expected_gap) / 10) ** 2)
                 + 0.5 * (np.max(np.abs(gap - expected_gap)) / 10) ** 2)
        if score < best_score:
            best_score, best = score, candidate
    return [np.concatenate((best[0][i], best[1][i])).tolist() for i in range(5)]


def demographic_summary(data, split):
    if not data.demographics:
        return None
    result = {}
    for part, ids in split.items():
        result[part] = {}
        for label, name in ((0, "HC"), (1, "SZ")):
            selected = [s for s in ids if data.subject_labels[s] == label]
            result[part][name] = {
                "subjects": len(selected),
                "mean_age": float(np.mean([data.demographics[s][0] for s in selected])),
                "female": sum(data.demographics[s][1] == "f" for s in selected),
            }
    return result


def subject_split(data, seed, fold=None, demographic_balanced=False):
    rng = np.random.default_rng(seed + 1009 * data.source_id)
    split = {"TRAIN": [], "VAL": [], "TEST": []}
    if fold is not None and demographic_balanced and data.name == "Racz-SZ":
        blocks = demographic_folds(data, seed)
        split["TEST"] = blocks[fold]
        split["VAL"] = blocks[(fold + 1) % 5]
        split["TRAIN"] = [s for i in range(5) if i not in (fold, (fold + 1) % 5) for s in blocks[i]]
        for key in split:
            split[key].sort()
        return validate_subject_split(data, split)
    for label in (0, 1):
        ids = np.array(sorted(s for s, y in data.subject_labels.items() if y == label))
        rng.shuffle(ids)
        if fold is None:
            n_train = int(np.floor(0.6 * len(ids)))
            n_val = int(np.floor(0.2 * len(ids)))
            split["TRAIN"].extend(ids[:n_train].tolist())
            split["VAL"].extend(ids[n_train:n_train + n_val].tolist())
            split["TEST"].extend(ids[n_train + n_val:].tolist())
        else:
            blocks = np.array_split(ids, 5)
            split["TEST"].extend(blocks[fold].tolist())
            split["VAL"].extend(blocks[(fold + 1) % 5].tolist())
            split["TRAIN"].extend(np.concatenate(
                [blocks[i] for i in range(5) if i not in (fold, (fold + 1) % 5)]).tolist())
    for key in split:
        split[key].sort()
        if not {0, 1}.issubset({data.subject_labels[s] for s in split[key]}):
            raise ValueError(f"{data.name}/{key} lacks a class")
    return validate_subject_split(data, split)


def validate_subject_split(data, split):
    groups = [set(split[key]) for key in ("TRAIN", "VAL", "TEST")]
    for part in split:
        if not {0, 1}.issubset({data.subject_labels[s] for s in split[part]}):
            raise ValueError(f"{data.name}/{part} lacks a class")
    if (len(set.union(*groups)) != len(data.subject_labels)
            or any(groups[i] & groups[j] for i in range(3) for j in range(i + 1, 3))):
        raise RuntimeError("Subject split lost a participant")
    return split


def balanced_batch(data, splits, rng, batch_size):
    per_group = batch_size // 4
    signals, labels, domains = [], [], []
    for source in SOURCES:
        ds = data[source]
        for label in (0, 1):
            subjects = [sid for sid in splits[source]["TRAIN"] if ds.subject_labels[sid] == label]
            chosen = rng.choice(subjects, size=per_group, replace=len(subjects) < per_group)
            indices = [int(rng.choice(ds.subject_windows[int(sid)])) for sid in chosen]
            signals.append(ds.windows(indices))
            labels.extend([label] * per_group)
            domains.extend([ds.source_id] * per_group)
    order = rng.permutation(batch_size)
    return (torch.from_numpy(np.concatenate(signals)[order]),
            torch.tensor(np.asarray(labels)[order], dtype=torch.long),
            torch.tensor(np.asarray(domains)[order], dtype=torch.long))


class ReverseGradient(Function):
    @staticmethod
    def forward(ctx, x, factor):
        ctx.factor = factor
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad):
        return -ctx.factor * grad, None


class GeneralizationLEAD(nn.Module):
    def __init__(self, method):
        super().__init__()
        from models.LEADv2 import Model
        cfg = SimpleNamespace(task_name="supervised", output_attention=False,
                              patch_len=50, stride=50, enc_in=19, seq_len=400,
                              d_model=128, n_heads=8, e_layers=12, d_ff=256,
                              dropout=0.1, activation="gelu", channel_names=",".join(CHANNELS),
                              montage_name="standard_1005", augmentations="patch", num_class=2)
        base = Model(cfg)
        self.embedding = base.enc_embedding
        self.encoder = base.encoder
        self.dropout = base.dropout
        self.disease_head = nn.Linear(base.input_dim, 2)
        self.method = method
        if method == "adversarial":
            self.domain_head = nn.Sequential(nn.Linear(base.input_dim, 128), nn.GELU(), nn.Linear(128, 2))

    def forward(self, x, rates, grl=0.0):
        tokens = self.embedding(x, rates)
        tokens, _, _ = self.encoder(tokens, attn_mask=None)
        if tokens.shape[1] % 19:
            raise RuntimeError("Unexpected LEAD token layout")
        channel_cls = tokens.reshape(len(x), 19, -1, tokens.shape[-1])[:, :, -1]
        features = self.dropout(F.gelu(channel_cls)).flatten(1)
        disease = self.disease_head(features)
        domain = self.domain_head(ReverseGradient.apply(features, grl)) if self.method == "adversarial" else None
        return disease, domain, channel_cls.mean(dim=1)


def initialize_pretrained(model):
    state = torch.load(PRETRAIN, map_location="cpu", weights_only=True)
    source = {key.removeprefix("module.module."): value for key, value in state.items()
              if key.startswith(("module.module.enc_embedding.", "module.module.encoder."))}
    translated = {key.replace("enc_embedding.", "embedding.", 1): value for key, value in source.items()}
    result = model.load_state_dict(translated, strict=False)
    if result.unexpected_keys or not translated or not all(key.startswith(("disease_head.", "domain_head.")) for key in result.missing_keys):
        raise RuntimeError(f"Pretrain load mismatch: {result}")
    return len(translated)


def augment(x):
    # Mild band gain and one masked electrode per window. No label information used.
    frequency = torch.fft.rfftfreq(x.shape[1], 1 / 200).to(x.device)
    bands = ((1, 4), (4, 8), (8, 13), (13, 30), (30, 45))
    spectrum = torch.fft.rfft(x, dim=1)
    gain = torch.ones((len(x), len(frequency), 1), device=x.device)
    for low, high in bands:
        chosen = (frequency >= low) & (frequency < high)
        gain[:, chosen, :] *= 0.9 + 0.2 * torch.rand((len(x), 1, 1), device=x.device)
    changed = torch.fft.irfft(spectrum * gain, n=x.shape[1], dim=1)
    channel = torch.randint(0, x.shape[2], (len(x),), device=x.device)
    changed[torch.arange(len(x), device=x.device), :, channel] = 0
    return changed


def conditional_alignment(features, labels, domains):
    loss = features.new_zeros(())
    for label in (0, 1):
        left = features[(labels == label) & (domains == 0)]
        right = features[(labels == label) & (domains == 1)]
        if len(left) < 2 or len(right) < 2:
            raise ValueError("Balanced batch lacks a class/source group")
        loss = loss + F.mse_loss(left.mean(0), right.mean(0))
        loss = loss + 0.1 * F.mse_loss(left.std(0), right.std(0))
    return loss / 2


def evaluate(model, data, splits, split, device, max_windows, sources=SOURCES):
    model.eval()
    result, rows, hc_features = {}, [], []
    with torch.no_grad():
        for name in sources:
            dataset = data[name]
            for sid in splits[name][split]:
                indices = dataset.subject_windows[sid]
                chosen = indices[np.linspace(0, len(indices) - 1, min(len(indices), max_windows), dtype=int)]
                probabilities, vectors = [], []
                for start in range(0, len(chosen), 64):
                    x = torch.from_numpy(dataset.windows(chosen[start:start + 64])).to(device)
                    rates = torch.full((len(x),), 200.0)
                    logits, _, feature = model(x, rates)
                    probabilities.extend(torch.softmax(logits, 1)[:, 1].cpu().numpy())
                    vectors.append(feature.cpu().numpy())
                label = dataset.subject_labels[sid]
                rows.append({"source": name, "subject_id": sid, "label": label,
                             "p_sz": float(np.mean(probabilities)), "windows": len(chosen)})
                if label == 0:
                    hc_features.append((name, np.mean(np.concatenate(vectors), axis=0)))
    for name in sources:
        selected = [row for row in rows if row["source"] == name]
        y = np.asarray([row["label"] for row in selected])
        p = np.asarray([row["p_sz"] for row in selected])
        pred = (p >= 0.5).astype(int)
        result[name] = {"subjects": len(y), "accuracy": float(accuracy_score(y, pred)),
                        "balanced_accuracy": float(balanced_accuracy_score(y, pred)),
                        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
                        "auroc": float(roc_auc_score(y, p)),
                        "confusion_matrix_hc_sz": confusion_matrix(y, pred, labels=[0, 1]).tolist()}
    return result, rows, hc_features


def source_probe(train_features, val_features):
    x_train = np.stack([vector for _, vector in train_features])
    y_train = np.asarray([int(name == "Racz-SZ") for name, _ in train_features])
    x_val = np.stack([vector for _, vector in val_features])
    y_val = np.asarray([int(name == "Racz-SZ") for name, _ in val_features])
    probe = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))
    probe.fit(x_train, y_train)
    return float(roc_auc_score(y_val, probe.predict_proba(x_val)[:, 1]))


def save_predictions(path, rows):
    with path.open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(fixed_method=None):
    args = arguments(fixed_method)
    set_seed(args.seed)
    data = {name: SourceData(name, i, args.data_root) for i, name in enumerate(SOURCES)}
    if args.data_root.resolve() != DATA_ROOT.resolve():
        pipelines = {ds.pipeline_id for ds in data.values()}
        if pipelines != {"harmonized_sz_v1"}:
            raise ValueError(f"Expected matching harmonized preprocessing metadata, got {pipelines}")
    splits = {name: subject_split(ds, args.seed, args.fold, args.demographic_balanced)
              for name, ds in data.items()}
    print(json.dumps({name: {part: {"HC": sum(data[name].subject_labels[s] == 0 for s in ids),
                                          "SZ": sum(data[name].subject_labels[s] == 1 for s in ids)}
                                   for part, ids in split.items()} for name, split in splits.items()}, indent=2))
    if args.demographic_balanced:
        print("Racz-SZ demographics:")
        print(json.dumps(demographic_summary(data["Racz-SZ"], splits["Racz-SZ"]), indent=2))
    if args.check_data:
        print("Subject splits checked. No model built or training started.")
        return
    sys.path.insert(0, str(LEAD))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = GeneralizationLEAD(args.method).to(device)
    loaded = initialize_pretrained(model)
    print(f"Loaded {loaded} LEADv2 pretrained tensors; device={device}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    rng = np.random.default_rng(args.seed + 73)
    history, best_state, best_score, best_epoch, stale = [], None, -float("inf"), 0, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for step in range(args.steps_per_epoch):
            signals, labels, domains = balanced_batch(data, splits, rng, args.batch_size)
            signals, labels, domains = signals.to(device), labels.to(device), domains.to(device)
            rates = torch.full((len(signals),), 200.0)
            progress = ((epoch - 1) * args.steps_per_epoch + step + 1) / (args.epochs * args.steps_per_epoch)
            grl = 2 / (1 + np.exp(-10 * progress)) - 1 if args.method == "adversarial" else 0.0
            logits, source_logits, features = model(signals, rates, grl)
            disease_loss = F.cross_entropy(logits, labels)
            auxiliary = disease_loss.new_zeros(())
            if args.method == "adversarial":
                auxiliary = F.cross_entropy(source_logits, domains)
            elif args.method == "consistency":
                other_logits, _, _ = model(augment(signals), rates)
                mean_prob = ((torch.softmax(logits, 1) + torch.softmax(other_logits, 1)) / 2).detach()
                auxiliary = F.cross_entropy(other_logits, labels)
                auxiliary = auxiliary + 0.5 * (F.kl_div(F.log_softmax(logits, 1), mean_prob, reduction="batchmean") +
                                               F.kl_div(F.log_softmax(other_logits, 1), mean_prob, reduction="batchmean"))
            elif args.method == "conditional":
                auxiliary = conditional_alignment(features, labels, domains)
            loss = disease_loss + args.aux_weight * auxiliary
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite loss")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 4.0)
            optimizer.step()
            losses.append(float(loss.item()))
        scheduler.step()
        validation, _, _ = evaluate(model, data, splits, "VAL", device, args.eval_windows_per_subject)
        score = float(np.mean([validation[name]["auroc"] for name in SOURCES]))
        history.append({"epoch": epoch, "train_loss": float(np.mean(losses)), "val_mean_auroc": score,
                        **{f"val_{name}_auroc": validation[name]["auroc"] for name in SOURCES},
                        **{f"val_{name}_accuracy": validation[name]["accuracy"] for name in SOURCES}})
        print(f"Epoch {epoch}: loss={np.mean(losses):.4f}, VAL AUROC " +
              ", ".join(f"{name}={validation[name]['auroc']:.3f}" for name in SOURCES), flush=True)
        if score > best_score + 1e-5:
            best_score, best_epoch, stale = score, epoch, 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= args.patience:
            break
    if best_state is None:
        raise RuntimeError("No checkpoint selected")
    model.load_state_dict(best_state)
    validation, val_rows, val_hc = evaluate(model, data, splits, "VAL", device, args.eval_windows_per_subject)
    _, _, train_hc = evaluate(model, data, splits, "TRAIN", device, args.eval_windows_per_subject)
    probe_auc = source_probe(train_hc, val_hc)
    test, test_rows, _ = evaluate(model, data, splits, "TEST", device, args.eval_windows_per_subject)
    data_tag = "harmonized_" if args.data_root.resolve() != DATA_ROOT.resolve() else ""
    design = (f"cv5_{data_tag}demo_seed{args.seed}_fold{args.fold}" if args.demographic_balanced else
              f"cv5_{data_tag}seed{args.seed}_fold{args.fold}" if args.fold is not None else
              f"{data_tag}holdout_seed{args.seed}")
    run = args.output_root / args.method / f"{design}_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
    run.mkdir(parents=True, exist_ok=False)
    torch.save(best_state, run / "checkpoint.pth")
    with (run / "history.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(history[0]))
        writer.writeheader()
        writer.writerows(history)
    save_predictions(run / "val_subject_predictions.csv", val_rows)
    save_predictions(run / "test_subject_predictions.csv", test_rows)
    summary = {"method": args.method, "seed": args.seed, "fold": args.fold,
               "split_design": ("subject-stratified five-fold with Racz-SZ age/sex balance"
                                if args.demographic_balanced else
                                "subject-stratified five-fold" if args.fold is not None else
                                "subject-stratified holdout"),
               "pretrained_checkpoint": str(PRETRAIN),
               "data_root": str(args.data_root.resolve()),
               "pipeline_id": data["RepOD"].pipeline_id,
               "racz_demographics_source": "schizophrenia_EI_dynamics_table.xlsx / Demographic",
               "racz_demographics_csv": str(RACZ_DEMOGRAPHICS),
               "pretrained_tensors_loaded": loaded, "subject_splits": splits,
               "excluded_duplicate_subjects": {name: ds.excluded_duplicate_subjects for name, ds in data.items()},
               "racz_demographic_summary": demographic_summary(data["Racz-SZ"], splits["Racz-SZ"]),
               "best_epoch": best_epoch, "epochs_completed": len(history),
               "hyperparameters": {key: value for key, value in vars(args).items()
                                   if key not in ("output_root", "data_root", "check_data")},
               "validation": validation, "validation_hc_source_probe_auroc": probe_auc,
               "test": test, "evaluation": "within-source subject-disjoint; both sources seen during training"}
    (run / "metrics.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {run}")


if __name__ == "__main__":
    main()
