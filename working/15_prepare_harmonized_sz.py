"""Download RepOD raw EDFs, then preprocess RepOD and Racz-SZ identically.

Run --download-repod first, then --preprocess. Neither action is implicit.
Writes new LEAD-compatible memmaps under dataset/HarmonizedSZ; old data stay intact.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import re
import zipfile
from pathlib import Path

import mne
import numpy as np
import requests


FYP = Path(__file__).resolve().parents[1]
RAW_REPOD = FYP / "downloaded_datasets/RepOD_raw"
RAW_RACZ = FYP / "downloaded_datasets/Racz_SZ/sch_resting_64ch_ec.zip"
OUTPUT = FYP / "LEAD-Model/dataset/HarmonizedSZ"
DATASET_API = "https://repod.icm.edu.pl/api/datasets/:persistentId/versions/1.0"
DATASET_DOI = "doi:10.18150/repod.0107441"
PIPELINE_ID = "harmonized_sz_v1"
CHANNELS = ["Fp1", "Fp2", "F7", "F3", "Fz", "F4", "F8", "T7", "C3", "Cz",
            "C4", "T8", "P7", "P3", "Pz", "P4", "P8", "O1", "O2"]
RENAME = {"T3": "T7", "T4": "T8", "T5": "P7", "T6": "P8"}


def args_parser():
    parser = argparse.ArgumentParser(description=__doc__)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--download-repod", action="store_true")
    group.add_argument("--preprocess", action="store_true")
    group.add_argument("--check-input", action="store_true")
    parser.add_argument("--repod-root", type=Path, default=RAW_REPOD)
    parser.add_argument("--racz-archive", type=Path, default=RAW_RACZ)
    parser.add_argument("--output-root", type=Path, default=OUTPUT)
    return parser.parse_args()


def repod_manifest():
    response = requests.get(DATASET_API, params={"persistentId": DATASET_DOI}, timeout=30)
    response.raise_for_status()
    files = response.json()["data"]["files"]
    manifest = {}
    for entry in files:
        name = entry["dataFile"]["filename"].lower()
        if not re.fullmatch(r"[hs]\d{2}\.edf", name):
            raise ValueError(f"Unexpected RepOD file: {name}")
        data_file = entry["dataFile"]
        manifest[name] = (int(data_file["id"]), data_file["md5"].lower(), int(data_file["filesize"]))
    if set(manifest) != {f"{group}{i:02d}.edf" for group in "hs" for i in range(1, 15)}:
        raise ValueError("RepOD API did not return all 28 expected EDF files")
    return manifest


def md5_file(path):
    digest = hashlib.md5()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def download_repod(folder):
    manifest = repod_manifest()
    folder.mkdir(parents=True, exist_ok=True)
    for index, (name, (file_id, md5, size)) in enumerate(sorted(manifest.items()), 1):
        target = folder / name
        if target.exists():
            if target.stat().st_size != size or md5_file(target) != md5:
                raise ValueError(f"Existing RepOD EDF failed checksum: {target}")
            print(f"[{index:02d}/28] verified {name}", flush=True)
            continue
        temporary = folder / (name + ".part")
        with requests.get(f"https://repod.icm.edu.pl/api/access/datafile/{file_id}",
                          stream=True, timeout=(30, 120)) as response:
            response.raise_for_status()
            with temporary.open("wb") as stream:
                for chunk in response.iter_content(1 << 20):
                    if chunk:
                        stream.write(chunk)
        if temporary.stat().st_size != size or md5_file(temporary) != md5:
            raise ValueError(f"Downloaded RepOD EDF failed checksum: {temporary}")
        temporary.replace(target)
        print(f"[{index:02d}/28] downloaded and verified {name}", flush=True)


def racz_entries(archive):
    names = sorted(name for name in archive.namelist() if re.search(r"sch_\d+_ec\.dat$", name))
    ids = [int(re.search(r"sch_(\d+)_ec\.dat$", name).group(1)) for name in names]
    if len(names) != 77 or len(set(ids)) != 77 or sum(s < 100 for s in ids) != 38:
        raise ValueError("Racz archive participant counts differ from metadata")
    return list(zip(names, ids))


def check_input(repod, racz):
    files = [repod / f"{group}{i:02d}.edf" for group in "hs" for i in range(1, 15)]
    missing = [str(path) for path in files if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing {len(missing)} RepOD EDF files; run --download-repod first")
    with zipfile.ZipFile(racz) as archive:
        entries = racz_entries(archive)
    print(f"Input check passed: {len(files)} RepOD EDFs, {len(entries)} Racz recordings")


def raw_repod(path):
    raw = mne.io.read_raw_edf(path, preload=True, verbose="ERROR")
    if not np.isclose(raw.info["sfreq"], 250):
        raise ValueError(f"Unexpected RepOD sampling rate: {path}")
    raw.rename_channels({old: new for old, new in RENAME.items() if old in raw.ch_names})
    if set(raw.ch_names) != set(CHANNELS) or len(raw.ch_names) != 19:
        raise ValueError(f"RepOD channel mismatch: {path}")
    raw.pick(CHANNELS)
    raw.reorder_channels(CHANNELS)
    return raw


def raw_racz(archive, name):
    stem = name[:-4]
    dap = archive.read(stem + ".dap").decode("utf-8-sig").replace("\r", "")
    params = {key: int(value) for key, value in re.findall(
        r"^\s*(NumSamples|NumChannels|SampleFreqHz)\s*=\s*(\d+)\s*$", dap, re.MULTILINE)}
    rs3 = archive.read(stem + ".rs3").decode("utf-8-sig").replace("\r", "")
    match = re.search(r"LABELS START_LIST[^\n]*\n(.*?)LABELS END_LIST", rs3, re.DOTALL)
    if not match or params.get("SampleFreqHz") != 1000 or params.get("NumChannels") != 69:
        raise ValueError(f"Racz recording metadata mismatch: {name}")
    labels = [line.strip().upper() for line in match.group(1).splitlines() if line.strip()]
    if len(labels) != 64 or len(set(labels)) != 64 or any(ch.upper() not in labels for ch in CHANNELS):
        raise ValueError(f"Racz channel mismatch: {name}")
    flat = np.frombuffer(archive.read(name), dtype="<f4")
    if flat.size != params["NumSamples"] * 69:
        raise ValueError(f"Racz DAT size mismatch: {name}")
    # Racz DAT is in microvolts. MNE RawArray expects volts.
    signal_v = flat.reshape(-1, 69)[:, [labels.index(ch.upper()) for ch in CHANNELS]].T / 1e6
    if not np.isfinite(signal_v).all():
        raise ValueError(f"Nonfinite Racz recording: {name}")
    info = mne.create_info(CHANNELS, 1000, ch_types="eeg")
    return mne.io.RawArray(signal_v, info, verbose="ERROR")


def standardized_windows(raw):
    # Same operation order and parameters for both sources at native sampling rate.
    raw.notch_filter(50, verbose="ERROR")
    raw.filter(0.5, 45, method="fir", fir_design="firwin", verbose="ERROR")
    raw.set_eeg_reference("average", projection=False, verbose="ERROR")
    edge = int(round(2 * raw.info["sfreq"]))
    raw.crop(tmin=edge / raw.info["sfreq"],
             tmax=(raw.n_times - edge - 1) / raw.info["sfreq"], include_tmax=True)
    raw.resample(200, verbose="ERROR")
    data = raw.get_data().T
    possible = max(0, 1 + (len(data) - 400) // 200)
    kept = rejected = 0
    for start in range(0, len(data) - 399, 200):
        window = data[start:start + 400]
        uv = window * 1e6
        clean = (np.isfinite(uv).all() and np.max(np.abs(uv)) <= 500
                 and np.max(np.ptp(uv, axis=0)) <= 500
                 and np.min(np.std(uv, axis=0)) >= 0.1)
        if clean:
            kept += 1
            yield np.ascontiguousarray(window, dtype=np.float32), possible
        else:
            rejected += 1
    if kept + rejected != possible or kept == 0:
        raise ValueError("No usable windows or window accounting mismatch")


def write_source(source, records, output):
    if output.exists():
        meta_path = output / "meta.json"
        if not meta_path.is_file():
            raise FileExistsError(f"Incomplete existing dataset: {output}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        n = int(meta["N"])
        if (meta.get("pipeline_id") != PIPELINE_ID
                or (output / "X.dat").stat().st_size != n * 400 * 19 * 4
                or (output / "y.dat").stat().st_size != n * 3 * 4):
            raise ValueError(f"Existing dataset failed verification: {output}")
        print(f"Verified existing {source}: {n} windows", flush=True)
        return
    building = output.with_name(output.name + ".building")
    if building.exists():
        raise FileExistsError(f"Incomplete previous build requires inspection: {building}")
    building.mkdir(parents=True)
    counts, qc = {}, []
    with (building / "X.dat").open("wb") as xf, (building / "y.dat").open("wb") as yf:
        for index, (filename, sid, label, raw) in enumerate(records, 1):
            kept = possible = 0
            for window, possible in standardized_windows(raw):
                window.tofile(xf)
                np.asarray((label, sid, 200), dtype=np.float32).tofile(yf)
                kept += 1
            counts[sid] = kept
            qc.append({"source": source, "filename": filename, "subject_id": sid,
                       "label": label, "possible_windows": possible,
                       "retained_windows": kept, "rejected_windows": possible - kept})
            print(f"{source} [{index:02d}] {filename}: {kept}/{possible} windows", flush=True)
    total = sum(counts.values())
    if (building / "X.dat").stat().st_size != total * 400 * 19 * 4:
        raise RuntimeError("X.dat size check failed")
    if (building / "y.dat").stat().st_size != total * 3 * 4:
        raise RuntimeError("y.dat size check failed")
    with (building / "qc_report.csv").open("w", newline="", encoding="utf-8-sig") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(qc[0]))
        writer.writeheader()
        writer.writerows(qc)
    metadata = {"N": total, "T": 400, "C": 19, "channels": CHANNELS,
                "sampling_rate_list": [200], "label_mapping": {"HC": 0, "SZ": 1},
                "pipeline_id": PIPELINE_ID, "units": "volts",
                "preprocessing": {"notch_hz": 50, "bandpass_hz": [0.5, 45],
                                  "filter": "MNE FIR firwin at native sample rate",
                                  "reference": "average", "edge_crop_seconds": 2,
                                  "sampling_rate_hz": 200, "window_samples": 400,
                                  "window_step_samples": 200,
                                  "max_abs_uv": 500, "max_p2p_uv": 500,
                                  "min_std_uv": 0.1},
                "subject_window_counts": counts, "X_path": "X.dat", "y_path": "y.dat"}
    (building / "meta.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    building.rename(output)


def preprocess(repod, racz, output):
    check_input(repod, racz)
    repod_records = ((path.name, i if group == "h" else i + 14, int(group == "s"), raw_repod(path))
                     for group in "hs" for i in range(1, 15)
                     for path in [repod / f"{group}{i:02d}.edf"])
    write_source("RepOD", repod_records, output / "RepOD")
    with zipfile.ZipFile(racz) as archive:
        entries = racz_entries(archive)
        racz_records = ((name, sid, int(sid < 100), raw_racz(archive, name)) for name, sid in entries)
        write_source("Racz-SZ", racz_records, output / "Racz-SZ")
    print(f"Harmonized datasets saved under {output}")


if __name__ == "__main__":
    args = args_parser()
    if args.download_repod:
        download_repod(args.repod_root)
    elif args.check_input:
        check_input(args.repod_root, args.racz_archive)
    else:
        preprocess(args.repod_root, args.racz_archive, args.output_root)
