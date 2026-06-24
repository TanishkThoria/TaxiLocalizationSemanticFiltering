"""Train the PCA mask-embedding artifact used by UKF evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.sparse.linalg import svds

from pipeline_config import load_best_config, load_config, resolve_path
from ukf.ukf_utils import reduce_to_predicted_channels


DEFAULTS = {
    "data_dir": None,
    "root_dir": None,
    "mask_subdir": None,
    "output_path": None,
    "output_dir": "pca/pca_models",
    "k": 100,
    "downsample_factor": 10,
    "num_samples": 1000,
    "seed": 42,
    "pooling": "soft",
    "whiten": False,
    "force": False,
}


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def merge_training_config(config: dict[str, Any], source: str) -> SimpleNamespace:
    unknown = set(config) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"Unknown key(s) in {source}: {sorted(unknown)}")
    merged = {**DEFAULTS, **config}
    return SimpleNamespace(**merged)


def normalize_list(value: Any, *, key: str) -> list[str]:
    if value is None:
        raise ValueError(f"{key} must be set")
    if isinstance(value, str):
        return [value]
    return [str(item) for item in value]


def build_config_from_pipeline(args: argparse.Namespace) -> SimpleNamespace:
    pipeline_config = load_config(args.config)
    paths = pipeline_config["paths"]

    split = args.split or "validation"

    data_dir = resolve_path(args.data_dir or paths[f"trajectories_{split}"])
    best_config_path = resolve_path(args.best_config or paths["best_config"])
    output_path = resolve_path(args.output_path or paths["pca_artifact"])
    training_config_out = resolve_path(
        args.training_config_out or output_path.parent / "pca_training_config.json"
    )

    best = read_json(best_config_path)
    pca = best.get("pca", {})
    hyperparams = load_best_config(best_config_path)
    if hyperparams["ds"] is None:
        raise ValueError("best_config must define params.ds or pca.downsample_factor")

    training_config = {
        "root_dir": [str(data_dir)],
        "mask_subdir": pca.get(
            "mask_subdirs",
            ["segmentation", "segmentation_predicted_best_model_avg"],
        ),
        "output_path": str(output_path),
        "k": int(pca.get("k_max", pca.get("k", 100))),
        "downsample_factor": int(hyperparams["ds"]),
        "num_samples": int(pca.get("num_samples", 9000)),
        "seed": int(pca.get("seed", 42)),
        "pooling": str(hyperparams["pooling"]),
        "whiten": bool(pca.get("whiten", False)),
        "force": bool(args.force),
    }
    write_json(training_config_out, training_config)

    print("Step 4: Train PCA artifact")
    print(f"  split:       {split}")
    print(f"  data_dir:    {data_dir}")
    print(f"  best_config: {best_config_path}")
    print(f"  pca_config:  {training_config_out}")
    print(f"  output:      {output_path}")
    print(f"  force:       {training_config['force']}")
    print()

    return merge_training_config(training_config, str(training_config_out))


def load_training_config(path: Path) -> SimpleNamespace:
    return merge_training_config(read_json(path), str(path))


def load_mask_vector(path: Path, *, downsample_factor: int, pooling: str) -> np.ndarray:
    mask = torch.load(path, map_location="cpu", weights_only=True)
    if mask.shape[0] == 5:
        mask = reduce_to_predicted_channels(mask)
    if mask.shape[0] != 3:
        raise ValueError(f"Expected a 3-channel or 5-channel mask at {path}, got {tuple(mask.shape)}")

    mask = mask > 0.5
    if downsample_factor > 1:
        mask = downsample_mask(mask, downsample_factor=downsample_factor, pooling=pooling)
    return mask.cpu().numpy().flatten().astype(np.float64)


def downsample_mask(mask: torch.Tensor, *, downsample_factor: int, pooling: str) -> torch.Tensor:
    if pooling == "soft":
        _, height, width = mask.shape
        target_h = height // downsample_factor
        target_w = width // downsample_factor
        return F.adaptive_avg_pool2d(mask.float().unsqueeze(0), (target_h, target_w)).squeeze(0)
    if pooling == "max":
        return F.max_pool2d(
            mask.float(),
            kernel_size=downsample_factor,
            stride=downsample_factor,
        )
    raise ValueError(f"Unknown pooling: {pooling!r} (expected 'soft' or 'max')")


def compute_principal_components(X: np.ndarray, k: int):
    X = X.astype(np.float32, copy=False)
    if not 0 < k < min(X.shape):
        raise ValueError(f"k must be between 1 and {min(X.shape) - 1}; got k={k} for X.shape={X.shape}")

    mean = X.mean(axis=0)
    centered = X - mean
    total_variance = float(np.sum(centered * centered))
    if total_variance <= 0:
        raise ValueError("PCA input has zero variance")

    U, s, Vt = svds(centered, k=k)
    U = U[:, ::-1]
    s = s[::-1]
    Vt = Vt[::-1, :]
    explained_variance_ratio = (s ** 2) / total_variance
    return U, s, Vt, explained_variance_ratio, mean


def discover_mask_paths(
    data_dir: Path | None,
    root_dirs: list[Path] | None,
    mask_subdirs: list[str] | None,
) -> tuple[list[Path], str]:
    if data_dir is not None:
        if not data_dir.is_dir():
            raise FileNotFoundError(f"data_dir does not exist: {data_dir}")
        return sorted(data_dir.glob("*.pt")), dataset_name_for_flat_dir(data_dir)

    if not root_dirs or not mask_subdirs:
        raise ValueError("Either data_dir or root_dir + mask_subdir must be set")

    paths: list[Path] = []
    for root_dir in root_dirs:
        if not root_dir.is_dir():
            raise FileNotFoundError(f"root_dir does not exist: {root_dir}")
        for mask_subdir in mask_subdirs:
            pair_paths = mask_paths_for_subdir(root_dir, mask_subdir)
            if not pair_paths:
                raise FileNotFoundError(
                    f"No .pt files for mask_subdir={mask_subdir!r} under {root_dir}"
                )
            paths.extend(pair_paths)

    dataset_name = f"{'+'.join(path.name for path in root_dirs)}_{'+'.join(mask_subdirs)}"
    return paths, dataset_name


def dataset_name_for_flat_dir(data_dir: Path) -> str:
    return data_dir.parent.name if data_dir.name == "segmentation" else data_dir.name


def mask_paths_for_subdir(root_dir: Path, mask_subdir: str) -> list[Path]:
    flat_dir = root_dir / mask_subdir
    if flat_dir.is_dir():
        return sorted(flat_dir.glob("*.pt"))

    paths: list[Path] = []
    for child in sorted(path for path in root_dir.iterdir() if path.is_dir()):
        nested_dir = child / mask_subdir
        if nested_dir.is_dir():
            paths.extend(sorted(nested_dir.glob("*.pt")))
    return paths


def output_path_for_config(cfg: SimpleNamespace, dataset_name: str) -> Path:
    if cfg.output_path:
        return Path(cfg.output_path)

    whiten_tag = "T" if cfg.whiten else "F"
    filename = (
        f"pca_{dataset_name}_n{cfg.num_samples}_k{cfg.k}"
        f"_ds{cfg.downsample_factor}_pool{cfg.pooling}_whiten{whiten_tag}.npz"
    )
    return Path(cfg.output_dir) / filename


def sampled_paths(mask_paths: list[Path], *, num_samples: int, seed: int) -> list[Path]:
    if num_samples >= len(mask_paths):
        return mask_paths

    rng = np.random.default_rng(seed=seed)
    indices = rng.choice(len(mask_paths), size=num_samples, replace=False)
    indices.sort()
    return [mask_paths[index] for index in indices]


def reduced_mask_shape(path: Path) -> tuple[int, int, int]:
    mask = torch.load(path, map_location="cpu", weights_only=True)
    if mask.shape[0] == 5:
        mask = reduce_to_predicted_channels(mask)
    if mask.shape[0] != 3:
        raise ValueError(f"Expected a 3-channel or 5-channel mask at {path}, got {tuple(mask.shape)}")
    return int(mask.shape[0]), int(mask.shape[1]), int(mask.shape[2])


def train_pca(cfg: SimpleNamespace) -> Path:
    data_dir = Path(cfg.data_dir) if cfg.data_dir else None
    root_dirs = [Path(path) for path in normalize_list(cfg.root_dir, key="root_dir")] if cfg.root_dir else None
    mask_subdirs = normalize_list(cfg.mask_subdir, key="mask_subdir") if cfg.mask_subdir else None

    output_path = Path(cfg.output_path) if cfg.output_path else None
    if output_path is not None and output_path.exists() and not cfg.force:
        print(f"Artifact already exists at {output_path} (pass --force or set force=true in the training config to retrain). Skipping.")
        return output_path

    mask_paths, dataset_name = discover_mask_paths(data_dir, root_dirs, mask_subdirs)
    if not mask_paths:
        raise FileNotFoundError("No .pt masks found for PCA training")

    output_path = output_path or output_path_for_config(cfg, dataset_name)
    if output_path.exists() and not cfg.force:
        print(f"Artifact already exists at {output_path} (pass --force or set force=true in the training config to retrain). Skipping.")
        return output_path
    output_path.parent.mkdir(parents=True, exist_ok=True)

    selected_paths = sampled_paths(mask_paths, num_samples=int(cfg.num_samples), seed=int(cfg.seed))
    print(f"Found {len(mask_paths)} masks")
    print(f"Using {len(selected_paths)} masks for PCA training")
    print(f"Loading masks with downsample_factor={cfg.downsample_factor}, pooling={cfg.pooling}")

    X = np.vstack([
        load_mask_vector(
            path,
            downsample_factor=int(cfg.downsample_factor),
            pooling=str(cfg.pooling),
        )
        for path in selected_paths
    ])
    print(f"Data matrix shape: {X.shape}")

    num_classes, height, width = reduced_mask_shape(selected_paths[0])
    height_small = height // int(cfg.downsample_factor)
    width_small = width // int(cfg.downsample_factor)

    print(f"Computing SVD with k={cfg.k}")
    _U, s, Vt, evr, mean = compute_principal_components(X, k=int(cfg.k))
    cum_evr = np.cumsum(evr)
    print(f"Cumulative explained variance: {cum_evr[-1]:.4f} ({cfg.k} components)")
    for milestone in [0.75, 0.90, 0.95]:
        index = int(np.searchsorted(cum_evr, milestone))
        if index >= len(cum_evr):
            print(f"  k for {milestone:.0%} variance: >{len(cum_evr)}")
        else:
            print(f"  k for {milestone:.0%} variance: {index + 1}")

    projected = (X.astype(np.float32) - mean) @ Vt.T
    component_std = projected.std(axis=0, ddof=1)
    if cfg.whiten:
        Vt = Vt / component_std[:, None]
        print(
            "Whitened Vt by per-component std "
            f"(min={component_std.min():.3f}, max={component_std.max():.3f})"
        )

    np.savez(
        output_path,
        mean=mean,
        Vt=Vt,
        s=s,
        evr=evr,
        component_std=component_std,
        downsample_factor=int(cfg.downsample_factor),
        num_classes=num_classes,
        height_small=height_small,
        width_small=width_small,
        pooling=str(cfg.pooling),
        whiten=bool(cfg.whiten),
        model_type="pca",
    )
    print(f"Saved PCA artifact to {output_path}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("training_config", nargs="?", type=Path)
    parser.add_argument("--config", type=Path, help="Pipeline config, usually scripts/config.json.")
    parser.add_argument("--split", choices=["validation", "test"])
    parser.add_argument("--data_dir")
    parser.add_argument("--best_config")
    parser.add_argument("--output_path")
    parser.add_argument("--training_config_out")
    parser.add_argument("--force", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.config:
            cfg = build_config_from_pipeline(args)
        elif args.training_config:
            cfg = load_training_config(args.training_config)
        else:
            parser.error("provide either <training_config.json> or --config scripts/config.json")
        train_pca(cfg)
    except (FileNotFoundError, ValueError, KeyError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
