#!/usr/bin/env bash
# Segmentation retraining runner. One named arm per invocation.
#
#   ARM=none ./run_seg_train.sh                    # baseline
#   ARM=full EPOCHS=20 ./run_seg_train.sh          # augmentation arm
#   POOL=nearest ARM=none ./run_seg_train.sh       # pooling ablation
#
# Each arm gets its own checkpoint dir and timestamped log, so nothing
# overwrites anything and the comparison table can be rebuilt from disk.
set -euo pipefail
cd "$(dirname "$0")"

export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export WANDB_DISABLED="${WANDB_DISABLED:-1}"

# Pin the GPU explicitly. The img2img-turbo runner failed to do this and it cost
# a misdiagnosed OOM -- do not repeat that here.
export CUDA_VISIBLE_DEVICES="${GPU:-0}"

ARM="${ARM:-none}"
POOL="${POOL:-max}"
SIZE="${SIZE:-224}"
EPOCHS="${EPOCHS:-20}"
BATCH="${BATCH:-32}"
WORKERS="${WORKERS:-8}"

DATA="${DATA:-data/dataset/static_${SIZE}_${POOL}}"
if [[ ! -d "${DATA}" ]]; then
  echo "Prepared dataset not found: ${DATA}" >&2
  echo "Build it first:  PYTHONPATH=src python prepare_seg_224.py --pool ${POOL}" >&2
  exit 1
fi

RUN_ID="seg_${SIZE}_${POOL}_${ARM}"
CKPT_DIR="data/segmentation_model/${RUN_ID}"
mkdir -p "${CKPT_DIR}" logs
LOG="logs/${RUN_ID}_$(date +%Y%m%d_%H%M%S).log"

echo "run id      : ${RUN_ID}"
echo "gpu         : ${CUDA_VISIBLE_DEVICES}"
echo "data        : ${DATA}"
echo "arm         : ${ARM}"
echo "mask pool   : ${POOL}   (baked into the prepared dataset)"
echo "epochs      : ${EPOCHS}   batch: ${BATCH}   workers: ${WORKERS}"
echo "checkpoints : ${CKPT_DIR}"
echo "log         : ${LOG}"
echo

python -m training.model \
  --config scripts/config.json \
  --full-train \
  --data-prefix "${DATA}" \
  --checkpoint-dir "${CKPT_DIR}" \
  --aug-arm "${ARM}" \
  --epochs "${EPOCHS}" \
  --batch-size "${BATCH}" \
  --num-workers "${WORKERS}" \
  2>&1 | tee "${LOG}"
