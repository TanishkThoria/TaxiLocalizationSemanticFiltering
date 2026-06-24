#!/usr/bin/env bash
# Step 2: Train the taxiway segmentation model (quick smoke run by default).
# Common flags: --full-train, --batch-size N (see python -m training.model --help)
# W&B logging is off unless you export WANDB_DISABLED=0.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_DISABLED="${WANDB_DISABLED:-1}"
exec "${PYTHON:-python}" -m training.model --config "${CONFIG:-scripts/config.json}" "$@"
