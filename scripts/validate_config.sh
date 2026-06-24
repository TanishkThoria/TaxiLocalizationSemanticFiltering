#!/usr/bin/env bash
# Pre-flight check: confirm configured paths exist on this machine.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
exec "${PYTHON:-python}" - "${CONFIG:-scripts/config.json}" <<'PY'
import sys
from pathlib import Path

from pipeline_config import load_config

config = load_config(sys.argv[1])
paths = config["paths"]
training = config.get("training", {})
print(f"TLSF config validation ({sys.argv[1]})\n")

CHECKS = [
    ("airport_pkl", "file", "Step 0 (a precomputed copy ships with the repo)"),
    ("segmentation_model_checkpoint", "file", "Step 2, or the Hugging Face download in the README"),
    ("best_config", "file", "committed at configs/best_config.json"),
    ("pca_artifact", "file", "Step 4 (a committed copy ships with the repo)"),
    ("static_dataset_train", "dir", "Step 1, or scripts/download_dataset.sh"),
    ("static_dataset_validation", "dir", "Step 1, or scripts/download_dataset.sh"),
    ("trajectories_validation", "dir", "Step 1, or scripts/download_dataset.sh"),
    ("trajectories_test", "dir", "Step 1, or scripts/download_dataset.sh"),
]
missing = []
for key, kind, provided_by in CHECKS:
    path = Path(paths[key])
    ok = path.is_file() if kind == "file" else path.is_dir()
    print(f"{'OK  ' if ok else 'MISS'} {key}: {path}")
    if not ok:
        missing.append(f"  - {key} ({path})\n    provided by: {provided_by}")

for label, key, expected_key in (
    ("train_rgb_count", "static_dataset_train", "split_train_size"),
    ("validation_rgb_count", "static_dataset_validation", "split_validation_size"),
):
    rgb_dir = Path(paths[key]) / "rgb"
    if rgb_dir.is_dir():
        count = len(list(rgb_dir.glob("*.png")))
        expected = int(training.get(expected_key, 0))
        print(f"{'OK  ' if count == expected else 'WARN'} {label}: {count} (expected {expected})")

if missing:
    print("\nMissing artifacts:")
    print("\n".join(missing))
    raise SystemExit(1)
print("\nConfig validation passed.")
PY
