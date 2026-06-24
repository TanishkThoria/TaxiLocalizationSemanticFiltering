#!/usr/bin/env bash
# Step 0: Download the airport's X-Plane data and build the parsed map pickle
# (data/airport_map/<ICAO>.pkl) that the rest of the pipeline reads.
# Requires X-Plane running with the aircraft placed at the airport.
# Common flags: --force, --yes, --icao XXXX (see python -m data_generation.parse_apt --help)
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" -m data_generation.parse_apt --config "${CONFIG:-scripts/config.json}" "$@"
