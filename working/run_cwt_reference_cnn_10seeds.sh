#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

for dataset in MSU-SZ RepOD-SZ Racz-SZ ADFTD-RS ADFTD-PS MDD-Mumtaz APAVA; do
    seconds=20
    if [[ "$dataset" == "APAVA" ]]; then
        seconds=5
    fi
    for seed in {41..50}; do
        for fold in {0..4}; do
            echo "Dataset=$dataset seed=$seed fold=$fold window=${seconds}s"
            python -u working/38_train_within_dataset.py \
                --dataset "$dataset" --model cwt_reference_cnn_lead \
                --reference-policy loo --deviation-threshold 2.0 \
                --seed "$seed" --fold "$fold" --window-seconds "$seconds" \
                --all-windows --batch-size 128 --epochs 25 --patience 6 \
                --output-root output_Test/cwt_reference_cnn_z2_10seeds_bs128
        done
    done
done
