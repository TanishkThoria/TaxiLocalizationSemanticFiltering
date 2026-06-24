#!/usr/bin/env bash
# Shortcut to download the published KUNI taxiing dataset from the Stanford Digital
# Repository (https://purl.stanford.edu/zr063zq9238) and unpack it into the
# data/dataset/ layout the pipeline expects:
#
#   <dataset_root>/static_dataset/{train,validation}/{rgb,segmentation,overlay,metadata.csv}
#   <dataset_root>/trajectories/{test,validation}/trajectory_XXXXXXXX/{rgb,segmentation,...}
#
# This mirrors the segmentation-model "shortcut" (hf download ...) in the README.
#
# WARNING: this is a large download.
#   static_dataset.zip  ~ 83.6 GB
#   trajectories.zip    ~193.2 GB
#
# Environment overrides:
#   SUBSET=static|trajectories|all   which archive(s) to fetch (default: all)
#   DATASET_ROOT=<dir>               where to unpack (default: config paths.dataset_root)
#   KEEP_ZIP=1                       keep the .zip after extracting (default: delete)
#   FORCE=1                          re-download/re-extract even if a subset looks present
set -euo pipefail

cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
PYTHON="${PYTHON:-python}"
CONFIG="${CONFIG:-scripts/config.json}"

DRUID="$("${PYTHON}" -c "import pipeline_config as pc; print(pc.load_config('${CONFIG}').get('dataset', {}).get('druid', ''))" 2>/dev/null || true)"
DRUID="${DRUID:-zr063zq9238}"
BASE_URL="https://stacks.stanford.edu/file/${DRUID}"
SUBSET="${SUBSET:-all}"
DATASET_ROOT="${DATASET_ROOT:-$("${PYTHON}" -c "import pipeline_config as pc; print(pc.load_config('${CONFIG}')['paths']['dataset_root'])" 2>/dev/null || echo "${PWD}/data/dataset")}"

# Published-version filenames and md5 digests (from the SDR cocina manifest).
STATIC_ZIP="static_dataset.zip"
STATIC_MD5="2b608d28308d2c21dac42cb75ac669b0"
TRAJ_ZIP="trajectories.zip"
TRAJ_MD5="a7aaed9bcc72daef2dd6c23a8c2baf72"

for tool in curl unzip md5sum; do
  if ! command -v "${tool}" >/dev/null 2>&1; then
    echo "Required tool not found: ${tool}" >&2
    exit 1
  fi
done

mkdir -p "${DATASET_ROOT}"

echo "Dataset download (Stanford SDR ${DRUID})"
echo "  purl:         https://purl.stanford.edu/${DRUID}"
echo "  subset:       ${SUBSET}"
echo "  dataset_root: ${DATASET_ROOT}"
echo

# Download (resumable), verify md5, then unpack into DATASET_ROOT.
download_and_extract() {
  local fname="$1" md5="$2" marker="$3"
  local dest="${DATASET_ROOT}/${fname}"

  if [[ -d "${DATASET_ROOT}/${marker}" && "${FORCE:-0}" != "1" ]]; then
    echo ">> ${fname}: ${marker}/ already present; skipping (FORCE=1 to redo)."
    return 0
  fi

  echo ">> ${fname}: downloading from ${BASE_URL}/${fname}"
  curl -L -C - --fail --retry 3 --retry-delay 5 -o "${dest}" "${BASE_URL}/${fname}"

  echo "   verifying md5 (${md5})..."
  echo "${md5}  ${dest}" | md5sum -c -

  echo "   extracting into ${DATASET_ROOT} ..."
  unzip -q -o "${dest}" -d "${DATASET_ROOT}"

  if [[ "${KEEP_ZIP:-0}" != "1" ]]; then
    echo "   removing ${dest}"
    rm -f "${dest}"
  fi
  echo "   done: ${fname}"
}

case "${SUBSET}" in
  static)
    download_and_extract "${STATIC_ZIP}" "${STATIC_MD5}" "static_dataset"
    ;;
  trajectories)
    download_and_extract "${TRAJ_ZIP}" "${TRAJ_MD5}" "trajectories"
    ;;
  all)
    download_and_extract "${STATIC_ZIP}" "${STATIC_MD5}" "static_dataset"
    download_and_extract "${TRAJ_ZIP}" "${TRAJ_MD5}" "trajectories"
    ;;
  *)
    echo "Unknown SUBSET='${SUBSET}' (use static|trajectories|all)." >&2
    exit 1
    ;;
esac

echo
echo "Dataset ready under: ${DATASET_ROOT}"
