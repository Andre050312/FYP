# LEADv2 model and data for the FYP

This directory contains the LEADv2 code, locally downloaded data, pretrained checkpoints, and prior experiment results migrated from the old Desktop/LEAD checkout. The source checkout was verified file by file before removal. See `desktop_lead_migration_manifest.json` for file sizes, SHA-256 hashes, and destinations.

## Layout

- `dataset/L200/APAVA` and `dataset/L400/{ADFTD-RS,MDD-Mumtaz,RepOD}`: prepared datasets.
- `raw_data/`: original MDD-Mumtaz and RepOD EEG files.
- `checkpoints/`, `downloads/`: model weights.
- `results/`: prior LEAD experiment outputs.
- `data_provider/`, `data_preprocessing/`, `models/`, `layers/`, `exp/`, `utils/`, `run.py`: code.
- `desktop_source_conflicts/`: old versions of files that differed from FYP-specific code. Active code remains at the normal paths.

The FYP scripts under `../working/` now default to paths in this directory. The existing `E:\LEAD` Python environment is separate from this checkout. Run experiments from this folder or pass its path as `--lead-root`. Raw data, datasets, checkpoints, and results are excluded from Git by the FYP `.gitignore`.

The upstream license remains in `LICENSE`; review its terms before redistribution.
