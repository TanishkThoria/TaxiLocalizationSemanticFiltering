#!/usr/bin/env bash
# Step 3: Cache predicted segmentation masks for the trajectory sequences.
# Common flags: --device cpu, --batch-size N (see python -m data_generation.predict_segmentation_masks --help)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m data_generation.predict_segmentation_masks --config "${CONFIG:-scripts/config.json}" "$@"
