#!/usr/bin/env bash
# Run every augmentation arm back to back, unattended.
#
#   ./run_all_ablations.sh                  # all arms, 20 epochs
#   EPOCHS=30 ./run_all_ablations.sh        # longer
#   ARMS="none desat" ./run_all_ablations.sh   # subset
#   POOLING_ABLATION=1 ./run_all_ablations.sh  # also run the nearest-pool arm
#
# Deliberately NOT using `set -e`: if one arm crashes at 3am, the remaining
# arms should still run. Failures are recorded in the manifest instead.
set -uo pipefail
cd "$(dirname "$0")"

EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-32}"
WORKERS="${WORKERS:-8}"
GPU="${GPU:-0}"
POOL="${POOL:-max}"
SIZE="${SIZE:-224}"
POOLING_ABLATION="${POOLING_ABLATION:-0}"

# Ordered by evidence: strongest axis first, so if you run out of time the
# arms you got are the informative ones.
ARMS="${ARMS:-none contrast gamma gamma_ctr desat plus_hue wide}"

mkdir -p logs
MANIFEST="logs/ablation_manifest.csv"
if [[ ! -f "${MANIFEST}" ]]; then
  echo "run_id,arm,pool,epochs,batch,started,seconds,exit_code,log" > "${MANIFEST}"
fi

echo "=============================================="
echo " segmentation ablation sweep"
echo "=============================================="
echo " arms    : ${ARMS}"
echo " epochs  : ${EPOCHS}   batch: ${BATCH}   workers: ${WORKERS}"
echo " gpu     : ${GPU}      pool: ${POOL}"
echo " manifest: ${MANIFEST}"
echo "=============================================="
echo

SWEEP_START=$(date +%s)

run_one () {
  local arm="$1" pool="$2"
  local run_id="seg_${SIZE}_${pool}_${arm}"
  local started
  started=$(date +%Y-%m-%dT%H:%M:%S)
  local t0
  t0=$(date +%s)

  echo ">>> [$(date +%H:%M:%S)] starting ${run_id}"

  GPU="${GPU}" ARM="${arm}" POOL="${pool}" SIZE="${SIZE}" \
    EPOCHS="${EPOCHS}" BATCH="${BATCH}" WORKERS="${WORKERS}" \
    ./run_seg_train.sh
  local code=$?

  local t1 elapsed log
  t1=$(date +%s)
  elapsed=$(( t1 - t0 ))
  log=$(ls -t logs/${run_id}_*.log 2>/dev/null | head -1)

  echo "${run_id},${arm},${pool},${EPOCHS},${BATCH},${started},${elapsed},${code},${log}" \
    >> "${MANIFEST}"

  if [[ ${code} -eq 0 ]]; then
    printf '<<< %s finished OK in %dm %ds\n\n' "${run_id}" $((elapsed/60)) $((elapsed%60))
  else
    printf '<<< %s FAILED (exit %d) after %dm %ds -- continuing\n\n' \
      "${run_id}" "${code}" $((elapsed/60)) $((elapsed%60))
  fi
}

for arm in ${ARMS}; do
  run_one "${arm}" "${POOL}"
done

# Optional: does mask pooling matter? Same 'none' arm, nearest-downsampled
# labels. Requires the nearest dataset to have been prepared first.
if [[ "${POOLING_ABLATION}" == "1" ]]; then
  if [[ -d "data/dataset/static_${SIZE}_nearest" ]]; then
    run_one "none" "nearest"
  else
    echo "!!! skipping pooling ablation: data/dataset/static_${SIZE}_nearest not built"
    echo "    build it with: PYTHONPATH=src python prepare_seg_224.py --pool nearest"
  fi
fi

TOTAL=$(( $(date +%s) - SWEEP_START ))
echo "=============================================="
printf ' sweep complete in %dh %dm\n' $((TOTAL/3600)) $(((TOTAL%3600)/60))
echo " manifest: ${MANIFEST}"
echo " summarise with: PYTHONPATH=src python summarize_runs.py"
echo "=============================================="
