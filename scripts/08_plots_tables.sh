#!/usr/bin/env bash
# Step 8: Generate the non-calibration publication plots and tables.
# Common flags: --batch-dir PATH, --force, --device cpu (see python -m publication.generate_outputs --help)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m publication.generate_outputs --config "${CONFIG:-scripts/config.json}" "$@"
