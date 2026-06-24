#!/usr/bin/env bash
# Step 6: UKF evaluation on trajectory sequences (first 3 trajectories by default).
# Common flags: --full_eval, --split test, --best_config PATH (see python -m ukf.run_ukf --help)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m ukf.run_ukf --config "${CONFIG:-scripts/config.json}" "$@"
