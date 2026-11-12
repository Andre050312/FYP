"""Compare LEAD disease3 checkpoints on held-out REST and photostimulation subjects."""

from __future__ import annotations

import csv
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset


FYP = Path(__file__).resolve().parents[1]
LEAD = FYP / "LEAD-Model"
RUNS = FYP / "output_Test/disease_separation/disease3"
OUTPUT = FYP / "output_Test/external_adftd_ps"
sys.path.insert(0, str(LEAD))
from data_provider.uea import collate_fn, normalize_batch_ts  # noqa: E402


def experiment_module():
    path = FYP / "working/06_lead_disease_separation.py"
    spec = importlib.util.spec_from_file_location("lead_disease3", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class HeldoutWindows(Dataset):
    def __init__(self, folder: Path, ids: set[int]):
        meta = json.loads((folder / "meta.json").read_text(encoding="utf-8"))
        if meta["T"] != 400 or meta["C"] != 19:
            raise ValueError(f"Incompatible data: {folder}")
        n = int(meta["N"])
        self.X = np.memmap(folder / "X.dat", dtype="float32", mode="r", shape=(n, 400, 19))
        self.y = np.memmap(folder / "y.dat", dtype="float32", mode="r", shape=(n, 3))
        self.indices = np.flatnonzero(np.isin(self.y[:, 1].astype(int), list(ids)) & (self.y[:, 2] == 200))
        if len(self.indices) == 0:
            raise RuntimeError(f"No held-out 200-Hz windows in {folder}")
        seen = set(self.y[self.indices, 1].astype(int))
        if seen != ids:
            raise ValueError(f"Missing test subjects in {folder}: {sorted(ids - seen)}")

    def __len__(self):
        return len(self.indices)

    def __getitem__(self, index):
        i = int(self.indices[index])
        x = normalize_batch_ts(np.array(self.X[i], copy=True)[None])[0].astype("float32")
        y = np.r_[self.y[i], np.float32(1)]
        return torch.from_numpy(x), torch.from_numpy(y.astype("float32"))


def main() -> None:
    module = experiment_module()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    rows = []
    for seed in range(41, 46):
        candidates = []
        for folder in RUNS.glob(f"seed{seed}_*"):
            path = folder / "metrics.json"
            if path.is_file():
                info = json.loads(path.read_text(encoding="utf-8"))
                if info.get("epochs_completed", 0) > 1 and (folder / "checkpoint.pth").is_file():
                    candidates.append((folder, info))
        if len(candidates) != 1:
            raise RuntimeError(f"Expected one full run for seed {seed}, got {len(candidates)}")
        folder, info = candidates[0]
        splits = info["subject_ids"]["ADFTD-RS"]
        ids = set(map(int, splits["TEST"]))
        if ids & set(map(int, splits["TRAIN"])) or ids & set(map(int, splits["VAL"])):
            raise RuntimeError(f"Subject leakage in seed {seed}")
        model = module.make_model(LEAD).to(device)
        state = torch.load(folder / "checkpoint.pth", map_location="cpu", weights_only=True)
        model.load_state_dict(state)
        for condition, data_folder in [
            ("rest", LEAD / "dataset/L400/ADFTD-RS"),
            ("photostimulation", LEAD / "dataset/L400/ADFTD-PS"),
        ]:
            dataset = HeldoutWindows(data_folder, ids)
            loader = DataLoader(dataset, batch_size=64, num_workers=0,
                                collate_fn=lambda items: collate_fn(items, max_len=400))
            metrics, subjects = module.evaluate(model, loader, device, ("HC", "AD", "FTD"))
            row = {"seed": seed, "condition": condition, "checkpoint": str(folder), **metrics}
            rows.append(row)
            out = OUTPUT / f"seed{seed}_{condition}_subjects.csv"
            with out.open("w", newline="", encoding="utf-8-sig") as f:
                writer = csv.DictWriter(f, fieldnames=list(subjects[0]))
                writer.writeheader()
                writer.writerows(subjects)
            print(f"seed {seed} {condition}: {metrics['subject_accuracy']:.3f} subject accuracy, "
                  f"{metrics['window_macro_f1']:.3f} window macro-F1", flush=True)
    (OUTPUT / "metrics.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    print(f"Saved {OUTPUT / 'metrics.json'}")


if __name__ == "__main__":
    main()
