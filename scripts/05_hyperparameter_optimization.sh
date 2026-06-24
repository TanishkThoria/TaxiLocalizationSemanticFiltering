#!/usr/bin/env bash
# Step 5: Optuna search over UKF + PCA hyperparameters (quick 2-trial run by default).
# Common flags: --full_opt, --n_trials N, --print_config (see python -m ukf.optuna_search --help)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m ukf.optuna_search --config "${CONFIG:-scripts/config.json}" "$@"
