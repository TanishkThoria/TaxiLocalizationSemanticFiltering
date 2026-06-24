#!/usr/bin/env bash
# Step 1: Generate both datasets into data/dataset/:
#   - static       -> static_dataset/{train,validation}
#                     (generate a flat pool, then deterministic seed-42 split)
#   - trajectories -> trajectories/{test,validation}
#                     (controller-driven taxi sequences)
# Requires X-Plane running with the aircraft placed at the airport and the
# PI_taxi_localization plugin loaded (see README).
#
# Usage: ./scripts/01_generate_dataset.sh [--mode static|trajectories|all] [--full]
#   --full uses the paper-scale counts below; the default is a quick smoke run.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"
CONFIG="${CONFIG:-scripts/config.json}"

MODE="all"
FULL=0
while [[ $# -gt 0 ]]; do
  case "$1" in
    --mode) MODE="$2"; shift 2 ;;
    --full) FULL=1; shift ;;
    *) echo "Unknown flag: $1 (use --mode static|trajectories|all, --full)" >&2; exit 1 ;;
  esac
done
case "${MODE}" in
  static|trajectories|all) ;;
  *) echo "Unknown --mode '${MODE}' (use static|trajectories|all)." >&2; exit 1 ;;
esac

if [[ "${FULL}" == "1" ]]; then
  N_POSITIONS=2000      # 2000 x (4+1) = 10000 static frames -> 9000/1000 split (paper scale)
  PER_CANONICAL=4
  N_TRAJ_TEST=28
  N_TRAJ_VAL=100
else
  N_POSITIONS=1         # quick smoke counts
  PER_CANONICAL=1
  N_TRAJ_TEST=1
  N_TRAJ_VAL=1
fi
TOTAL=$(( N_POSITIONS * (PER_CANONICAL + 1) ))
TRAIN=$(( TOTAL - TOTAL / 10 ))   # 90/10 split (== 9000/1000 at paper scale)

cfg_path() { "${PYTHON}" -c "import sys, pipeline_config as pc; print(pc.load_config(sys.argv[1])['paths'][sys.argv[2]])" "${CONFIG}" "$1"; }
STATIC_POOL_DIR="$(cfg_path dataset_generation_root)/static_pool"
TRAJ_TEST_DIR="$(cfg_path trajectories_test)"
TRAJ_VAL_DIR="$(cfg_path trajectories_validation)"

echo "Step 1: Generate dataset(s).   mode=${MODE}  full=${FULL}  config=${CONFIG}"
if [[ -t 0 ]]; then
  read -r -p "Have you manually placed the aircraft at the airport in X-Plane? [y/N] " confirm
  [[ "${confirm}" == [yY] ]] || { echo "Aborting." >&2; exit 1; }
fi

run_static() {
  echo ">> Static: flat pool (${N_POSITIONS} positions x $((PER_CANONICAL + 1)) imgs = ${TOTAL}) at ${STATIC_POOL_DIR}"
  "${PYTHON}" -m data_generation.generate_dataset --config "${CONFIG}" \
    --n-positions "${N_POSITIONS}" --per-canonical "${PER_CANONICAL}" \
    --output-dir "${STATIC_POOL_DIR}"

  echo ">> Static: seed-42 split ${TOTAL} frames -> train ${TRAIN} / validation $(( TOTAL - TRAIN ))"
  "${PYTHON}" -m data_generation.split_static_dataset --config "${CONFIG}" \
    --source_dir "${STATIC_POOL_DIR}" \
    --prefix_len "${TOTAL}" --train_size "${TRAIN}" --seed 42 --mode copy
}

run_trajectories() {
  echo ">> Trajectories: test (${N_TRAJ_TEST}) -> ${TRAJ_TEST_DIR}"
  "${PYTHON}" -m data_generation.get_trajectory_sequences --config "${CONFIG}" \
    --n-trajectories "${N_TRAJ_TEST}" --output-dir "${TRAJ_TEST_DIR}"

  echo ">> Trajectories: validation (${N_TRAJ_VAL}) -> ${TRAJ_VAL_DIR}"
  "${PYTHON}" -m data_generation.get_trajectory_sequences --config "${CONFIG}" \
    --n-trajectories "${N_TRAJ_VAL}" --output-dir "${TRAJ_VAL_DIR}"
}

case "${MODE}" in
  static)       run_static ;;
  trajectories) run_trajectories ;;
  all)          run_static; run_trajectories ;;
esac

echo "Step 1 complete (mode=${MODE})."
