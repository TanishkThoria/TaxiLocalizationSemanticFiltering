#!/usr/bin/env bash
# Step 7: Pooled multi-trajectory recalibration over a Step 6 UKF batch.
# Common flags: --batch-dir PATH, --split test (see python -m calibration.workflow_aggregate_recalibration --help)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m calibration.workflow_aggregate_recalibration --config "${CONFIG:-scripts/config.json}" "$@"
