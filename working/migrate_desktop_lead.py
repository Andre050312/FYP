"""Copy and verify the old Desktop/LEAD checkout into FYP/LEAD-Model.

Existing FYP code wins. Different legacy files are archived under
LEAD-Model/desktop_source_conflicts, so no source content is overwritten.
The source directory is never deleted by this script.
"""

from __future__ import annotations

import hashlib
import json
import shutil
from pathlib import Path


SOURCE = Path(r"C:\Users\ROG\Desktop\LEAD").resolve(strict=True)
TARGET = (Path(__file__).resolve().parents[1] / "LEAD-Model").resolve(strict=True)
CONFLICTS = TARGET / "desktop_source_conflicts"
MANIFEST = TARGET / "desktop_lead_migration_manifest.json"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def main() -> None:
    if SOURCE == TARGET or SOURCE in TARGET.parents or TARGET in SOURCE.parents:
        raise RuntimeError("Source and target must be separate directories")
    records = []
    source_files = [p for p in SOURCE.rglob("*") if p.is_file() and ".git" not in p.relative_to(SOURCE).parts
                    and "__pycache__" not in p.relative_to(SOURCE).parts]
    print(f"Migrating {len(source_files)} files", flush=True)
    for index, src in enumerate(source_files, 1):
        rel = src.relative_to(SOURCE)
        dest = TARGET / rel
        original_hash = digest(src)
        if dest.is_file() and digest(dest) != original_hash:
            dest = CONFLICTS / rel
            category = "archived_conflict"
        elif dest.is_file():
            category = "already_identical"
        else:
            category = "copied"
        if not dest.is_file() or digest(dest) != original_hash:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dest)
        if dest.stat().st_size != src.stat().st_size or digest(dest) != original_hash:
            raise RuntimeError(f"Verification failed: {rel}")
        records.append({"source_relative": str(rel), "destination_relative": str(dest.relative_to(TARGET)),
                        "size": src.stat().st_size, "sha256": original_hash, "status": category})
        if index % 25 == 0 or index == len(source_files):
            print(f"Verified {index}/{len(source_files)}", flush=True)
    MANIFEST.write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"All files verified; manifest: {MANIFEST}", flush=True)


if __name__ == "__main__":
    main()
