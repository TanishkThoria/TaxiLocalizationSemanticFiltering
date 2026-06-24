#!/usr/bin/env bash
# Step 4: Train the PCA mask-embedding artifact used by UKF evaluation.
# Common flags: --split test, --force (see python -m ukf.train_pca --help)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m ukf.train_pca --config "${CONFIG:-scripts/config.json}" "$@"
