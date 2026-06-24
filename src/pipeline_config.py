"""One place for pipeline config loading, path resolution, and step handoffs.

Every step script passes ``--config scripts/config.json`` (the default); a
git-ignored sibling ``config.local.json`` deep-merges over it for
machine-specific overrides. All ``paths.*`` entries are returned absolute,
anchored at the repo root.
"""

from __future__ import annotations

import json
import random
import subprocess
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CONFIG = REPO_ROOT / "scripts" / "config.json"
DEFAULT_ICAO = "KUNI"


def resolve_path(value: str | Path) -> Path:
    """Expand ``~`` and anchor relative paths at the repo root."""
    path = Path(value).expanduser()
    return path if path.is_absolute() else REPO_ROOT / path


def deep_merge(base: dict, override: dict) -> dict:
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            deep_merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(config_path: str | Path | None = None) -> dict[str, Any]:
    """Load config.json (+ sibling config.local.json); paths.* become absolute."""
    config_path = Path(config_path) if config_path else DEFAULT_CONFIG
    with config_path.open(encoding="utf-8") as handle:
        config = json.load(handle)

    local_path = config_path.with_name("config.local.json")
    if local_path.is_file():
        with local_path.open(encoding="utf-8") as handle:
            deep_merge(config, json.load(handle))

    config["paths"] = {
        key: str(resolve_path(value)) for key, value in config.get("paths", {}).items()
    }
    return config


def load_best_config(best_config_path: str | Path) -> dict[str, Any]:
    """Filter hyperparameters from best_config.json (Optuna trial or hand-written)."""
    with Path(best_config_path).open(encoding="utf-8") as handle:
        data = json.load(handle)

    params = data.get("params", data)
    pca = data.get("pca", {})
    return {
        "k": params.get("k"),
        "on": params.get("on"),
        "pn": params.get("pn"),
        "ds": params.get("ds", pca.get("downsample_factor")),
        "pooling": params.get("pooling", params.get("pool", pca.get("pooling", "soft"))),
    }


def write_latest_run(runs_root: str | Path, batch_dir: str | Path) -> Path:
    """Record ``batch_dir`` as the most recent Step 6 batch (read by Steps 7/8)."""
    pointer = Path(runs_root) / "latest_run.txt"
    pointer.parent.mkdir(parents=True, exist_ok=True)
    pointer.write_text(str(batch_dir) + "\n", encoding="utf-8")
    return pointer


def resolve_latest_batch(runs_root: str | Path, explicit: str | Path | None = None) -> Path:
    """The Step 6 batch to use: ``explicit`` if given, else the latest_run.txt pointer."""
    if explicit:
        batch_dir = Path(explicit).expanduser().resolve()
    else:
        pointer = Path(runs_root) / "latest_run.txt"
        if not pointer.is_file():
            raise FileNotFoundError(
                f"No batch dir given and no {pointer} found. "
                "Run ./scripts/06_filter_eval.sh first, or pass --batch-dir."
            )
        batch_dir = Path(pointer.read_text(encoding="utf-8").strip())
    if not batch_dir.is_dir():
        raise FileNotFoundError(f"Step 6 batch dir does not exist: {batch_dir}")
    return batch_dir


def seed_rngs(seed: int, offset: int = 0) -> int:
    """Seed NumPy and Python ``random``; returns the effective seed."""
    import numpy as np

    effective = int(seed) + int(offset)
    np.random.seed(effective)
    random.seed(effective)
    return effective


def make_run_output_dir(root: str | Path, dataset_family: str) -> Path:
    """Create ``<root>/<dataset_family>/run_<timestamp>/`` and return its path."""
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = Path(root) / dataset_family / f"run_{timestamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    return run_dir


def try_git_revision() -> str | None:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL, text=True
        ).strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def write_run_manifest(run_dir: str | Path, **fields: Any) -> Path:
    """Write ``run_manifest.json`` under ``run_dir`` with run metadata."""
    payload = {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": try_git_revision(),
        **fields,
    }
    manifest_path = Path(run_dir) / "run_manifest.json"
    with manifest_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)
        handle.write("\n")
    return manifest_path
