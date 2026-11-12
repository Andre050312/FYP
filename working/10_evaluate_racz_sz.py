"""Evaluate the five existing RepOD LEADv2 checkpoints on independent Racz SZ EEG."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from sklearn.metrics import accuracy_score, balanced_accuracy_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader, Dataset


FYP = Path(__file__).resolve().parents[1]
LEAD = FYP / "LEAD-Model"
DATA = LEAD / "dataset/L400/Racz-SZ"
CHECKPOINTS = LEAD / "checkpoints/LEADv2/finetune/LEADv2/P-Base-F-RepOD-200Hz-MCCV"
OUTPUT = FYP / "output_Test/external_racz_sz"
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
            "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
sys.path.insert(0, str(LEAD))
from data_provider.uea import collate_fn, normalize_batch_ts  # noqa: E402
from models.LEADv2 import Model  # noqa: E402


class Windows(Dataset):
    def __init__(self):
        meta = json.loads((DATA / "meta.json").read_text(encoding="utf-8"))
        if meta["T"] != 400 or meta["C"] != 19 or meta["channels"] != CHANNELS:
            raise ValueError("Incompatible data metadata")
        self.x = np.memmap(DATA / "X.dat", "float32", mode="r", shape=(meta["N"], 400, 19))
        self.y = np.memmap(DATA / "y.dat", "float32", mode="r", shape=(meta["N"], 3))

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        x = normalize_batch_ts(np.array(self.x[i], copy=True)[None])[0].astype("float32")
        return torch.from_numpy(x), torch.tensor(np.array(self.y[i], copy=True))


def model() -> Model:
    cfg = SimpleNamespace(task_name="supervised", output_attention=False,
                          patch_len=50, stride=50, enc_in=19, seq_len=400,
                          d_model=128, n_heads=8, e_layers=12, d_ff=256,
                          dropout=0.1, activation="gelu", channel_names=",".join(CHANNELS),
                          montage_name="standard_1005", augmentations="patch", num_class=2)
    return Model(cfg)


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    dataset = Windows()
    loader = DataLoader(dataset, batch_size=64, num_workers=0,
                        collate_fn=lambda items: collate_fn(items, max_len=400))
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    results = []
    for seed in range(41, 46):
        checkpoint = CHECKPOINTS / f"nh8_el12_dm128_df256_seed{seed}/checkpoint.pth"
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        weights = {key.removeprefix("module.module."): value for key, value in state.items()
                   if key != "n_averaged"}
        net = model().to(device)
        net.load_state_dict(weights, strict=True)
        net.eval()
        ys, ps, sids = [], [], []
        with torch.no_grad():
            for signals, target, padding_mask in loader:
                logits = net(signals.to(device), padding_mask, None, None, target[:, 2], None)
                ps.extend(torch.softmax(logits, dim=1)[:, 1].cpu().tolist())
                ys.extend(target[:, 0].int().tolist())
                sids.extend(target[:, 1].int().tolist())
        y, p, sid = np.asarray(ys), np.asarray(ps), np.asarray(sids)
        subjects = []
        for person in np.unique(sid):
            selected = sid == person
            unique_labels = np.unique(y[selected])
            if len(unique_labels) != 1:
                raise ValueError(f"Inconsistent label for {person}")
            subjects.append({"subject_id": int(person), "true_label": int(unique_labels[0]),
                             "mean_probability_sz": float(p[selected].mean()),
                             "majority_vote_sz": int(np.mean(p[selected] >= 0.5) >= 0.5),
                             "window_count": int(selected.sum())})
        sy = np.array([r["true_label"] for r in subjects])
        sp = np.array([r["mean_probability_sz"] for r in subjects])
        sv = np.array([r["majority_vote_sz"] for r in subjects])
        if len(subjects) != 77 or sum(sy) != 38:
            raise RuntimeError("Subject count/labels changed")
        metrics = {"seed": seed, "test_source": "Racz-SZ", "train_source": "RepOD",
                   "window_count": len(y), "subject_count": len(subjects),
                   "window_accuracy": float(accuracy_score(y, p >= 0.5)),
                   "window_f1": float(f1_score(y, p >= 0.5)),
                   "window_auroc": float(roc_auc_score(y, p)),
                   "subject_accuracy_mean_probability": float(accuracy_score(sy, sp >= 0.5)),
                   "subject_accuracy_majority_vote": float(accuracy_score(sy, sv)),
                   "subject_balanced_accuracy_majority_vote": float(balanced_accuracy_score(sy, sv)),
                   "subject_f1_majority_vote": float(f1_score(sy, sv)),
                   "subject_auroc_mean_probability": float(roc_auc_score(sy, sp))}
        results.append(metrics)
        with (OUTPUT / f"seed{seed}_subjects.csv").open("w", newline="", encoding="utf-8-sig") as f:
            writer = csv.DictWriter(f, fieldnames=list(subjects[0]))
            writer.writeheader()
            writer.writerows(subjects)
        print(f"Seed {seed}: subject acc={metrics['subject_accuracy_majority_vote']:.3f}, "
              f"subject AUC={metrics['subject_auroc_mean_probability']:.3f}", flush=True)
    (OUTPUT / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"Saved {OUTPUT / 'metrics.json'}")


if __name__ == "__main__":
    main()
