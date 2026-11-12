"""Download the publicly accessible EEG datasets listed in the FYP survey.

Files are saved outside Git tracking. Existing complete files are left intact;
partial files use HTTP Range requests when the server supports them.
"""

from __future__ import annotations

import hashlib
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1] / "downloaded_datasets"
FILES = [
    ("ASEEG/EC.rar", "https://zenodo.org/records/18029536/files/EC.rar?download=1", 269461049, "327f855a27593985f35e8a4a1643a2fc"),
    ("ASEEG/EO.rar", "https://zenodo.org/records/18029536/files/EO.rar?download=1", 259905941, "019f81936e8272c339285540239a5f12"),
    ("ASEEG/participants info.xlsx", "https://zenodo.org/records/18029536/files/participants%20info.xlsx?download=1", 13558, "cc6191896fd6713e23657e06a0e060ae"),
    ("Racz_SZ/sch_resting_64ch_ec.zip", "https://zenodo.org/records/14808296/files/sch_resting_64ch_ec.zip?download=1", 2433923374, "72ee823927bf2de20faa298664e9d160"),
    ("Racz_SZ/schizophrenia_EI_dynamics_table.xlsx", "https://zenodo.org/records/14808296/files/schizophrenia_EI_dynamics_table.xlsx?download=1", 35771, "c50c01d570bf969c3fc2f7760de7ba5d"),
    ("ds006036/on006036_v1.0.0.zip", "https://data.nemar.org/on006036/v1.0.0.zip", 1750265917, None),
]


def checksum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as src:
        for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def download(relative: str, url: str, expected: int, expected_md5: str | None) -> dict:
    path = ROOT / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.stat().st_size == expected:
        print(f"Existing: {relative}", flush=True)
    elif expected >= 100_000_000:
        prefix = path.stat().st_size if path.exists() else 0
        part_root = path.parent / (path.name + ".parts")
        part_root.mkdir(exist_ok=True)
        chunk_size = 32 * 1024 * 1024
        spans = [(i, start, min(start + chunk_size, expected) - 1)
                 for i, start in enumerate(range(prefix, expected, chunk_size))]

        def get_part(span):
            index, start, end = span
            part = part_root / f"{index:04d}.part"
            needed = end - start + 1
            if part.exists() and part.stat().st_size == needed:
                return part
            for attempt in range(1, 5):
                try:
                    with requests.get(url, headers={"Range": f"bytes={start}-{end}"},
                                      stream=True, timeout=(30, 120)) as response:
                        response.raise_for_status()
                        if response.status_code != 206:
                            raise RuntimeError(f"Range unsupported: {relative}")
                        with part.open("wb") as target:
                            for block in response.iter_content(chunk_size=4 * 1024 * 1024):
                                if block:
                                    target.write(block)
                    if part.stat().st_size != needed:
                        raise RuntimeError(f"Short chunk {relative} {index}")
                    return part
                except (requests.RequestException, OSError, RuntimeError):
                    if attempt == 4:
                        raise
                    time.sleep(attempt * 3)

        with ThreadPoolExecutor(max_workers=10) as pool:
            futures = [pool.submit(get_part, span) for span in spans]
            done = 0
            for future in as_completed(futures):
                future.result()
                done += 1
                if done % 5 == 0 or done == len(spans):
                    print(f"{relative}: {done}/{len(spans)} chunks", flush=True)
        with path.open("ab") as target:
            for index, _, _ in spans:
                part = part_root / f"{index:04d}.part"
                with part.open("rb") as src:
                    for block in iter(lambda: src.read(8 * 1024 * 1024), b""):
                        target.write(block)
                part.unlink()
        part_root.rmdir()
        if path.stat().st_size != expected:
            raise RuntimeError(f"Incomplete {relative}: {path.stat().st_size}/{expected}")
        print(f"Downloaded: {relative} ({expected / 1e6:.1f} MB)", flush=True)
    else:
        for attempt in range(1, 7):
            offset = path.stat().st_size if path.exists() else 0
            if offset > expected:
                raise RuntimeError(f"File larger than source: {path}")
            headers = {"Range": f"bytes={offset}-"} if offset else {}
            try:
                with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as response:
                    response.raise_for_status()
                    if offset and response.status_code != 206:
                        raise RuntimeError(f"Server did not honor Range for {relative}")
                    mode = "ab" if offset else "wb"
                    started = time.monotonic()
                    last = started
                    with path.open(mode) as target:
                        for block in response.iter_content(chunk_size=4 * 1024 * 1024):
                            if block:
                                target.write(block)
                            now = time.monotonic()
                            if now - last >= 15:
                                print(f"{relative}: {path.stat().st_size / 1e6:.0f}/{expected / 1e6:.0f} MB", flush=True)
                                last = now
                if path.stat().st_size == expected:
                    break
                raise RuntimeError(f"Incomplete {relative}: {path.stat().st_size}/{expected}")
            except (requests.RequestException, OSError, RuntimeError) as exc:
                if attempt == 6:
                    raise
                print(f"Retry {attempt} for {relative}: {exc}", flush=True)
                time.sleep(5 * attempt)
        print(f"Downloaded: {relative} ({expected / 1e6:.1f} MB)", flush=True)
    actual_md5 = checksum(path) if expected_md5 else None
    if expected_md5 and actual_md5 != expected_md5:
        raise RuntimeError(f"MD5 mismatch for {path}: {actual_md5}")
    return {"path": str(path), "size": path.stat().st_size, "md5": actual_md5, "source": url}


def main() -> None:
    ROOT.mkdir(parents=True, exist_ok=True)
    manifest = ROOT / "download_manifest.json"
    records = []
    for args in FILES:
        records.append(download(*args))
        manifest.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Completed {len(records)} public files; manifest: {manifest}", flush=True)


if __name__ == "__main__":
    main()
