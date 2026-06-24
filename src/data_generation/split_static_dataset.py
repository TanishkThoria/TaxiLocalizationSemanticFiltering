"""Deterministically split a flat static dataset into train/ and validation/.

Reproduces the exact split VisualTaxiULI used to create static_dataset/{train,
validation}: shuffle ids 00000000..(prefix_len-1) with random.Random(SPLIT_SEED),
take the first SPLIT_TRAIN_SIZE as train and the remainder as validation. Each id's
rgb/<id>.png and segmentation/<id>.pt are placed under the split's rgb/ + segmentation/.

The split constants are kept in sync with training.model (the consumer); they are
duplicated here rather than imported to avoid pulling in torch/cv2/wandb.
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
from pathlib import Path

from pipeline_config import load_config

# MUST match training.model.SPLIT_* so train/validation membership is identical.
SPLIT_SEED = 42
SPLIT_PREFIX_LEN = 10000
SPLIT_TRAIN_SIZE = 9000

RGB_SUBDIR = "rgb"
SEG_SUBDIR = "segmentation"


def get_shuffled_split_paths(prefix_len: int = SPLIT_PREFIX_LEN, seed: int = SPLIT_SEED) -> list[str]:
    """Return file id strings in the same shuffled order used to create the splits."""
    file_paths = [f"{i:08d}" for i in range(prefix_len)]
    rng = random.Random(seed)
    rng.shuffle(file_paths)
    return file_paths


def _place(src: Path, dst: Path, mode: str) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "copy":
        shutil.copy2(src, dst)
    elif mode == "move":
        shutil.move(str(src), str(dst))
    elif mode == "symlink":
        dst.symlink_to(src.resolve())
    else:
        raise ValueError(f"Unknown link mode: {mode!r} (use copy|move|symlink)")


def split_dataset(source_dir: Path, train_dir: Path, val_dir: Path, mode: str = "copy",
                  prefix_len: int = SPLIT_PREFIX_LEN, train_size: int = SPLIT_TRAIN_SIZE,
                  seed: int = SPLIT_SEED) -> dict:
    """Split source_dir/{rgb,segmentation} into train_dir and val_dir. Returns a summary."""
    src_rgb = source_dir / RGB_SUBDIR
    src_seg = source_dir / SEG_SUBDIR
    if not src_rgb.is_dir() or not src_seg.is_dir():
        raise FileNotFoundError(f"Expected {src_rgb} and {src_seg} to exist.")

    shuffled = get_shuffled_split_paths(prefix_len, seed)
    train_ids = shuffled[:train_size]
    val_ids = shuffled[train_size:]

    missing: list[str] = []
    placed = {"train": 0, "validation": 0}

    for split_name, ids, out_dir in (
        ("train", train_ids, train_dir),
        ("validation", val_ids, val_dir),
    ):
        for fid in ids:
            rgb_src = src_rgb / f"{fid}.png"
            seg_src = src_seg / f"{fid}.pt"
            if not rgb_src.exists() or not seg_src.exists():
                missing.append(fid)
                continue
            _place(rgb_src, out_dir / RGB_SUBDIR / f"{fid}.png", mode)
            _place(seg_src, out_dir / SEG_SUBDIR / f"{fid}.pt", mode)
            placed[split_name] += 1

    return {
        "train_placed": placed["train"],
        "validation_placed": placed["validation"],
        "train_expected": len(train_ids),
        "validation_expected": len(val_ids),
        "missing": missing,
        "mode": mode,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=None,
                        help="Pipeline config (default: scripts/config.json).")
    parser.add_argument("--source_dir",
                        help="Flat dataset dir containing rgb/ and segmentation/.")
    parser.add_argument("--train_dir",
                        help="Output train dir (default: paths.static_dataset_train).")
    parser.add_argument("--val_dir",
                        help="Output validation dir (default: paths.static_dataset_validation).")
    parser.add_argument("--mode", default="copy",
                        choices=["copy", "move", "symlink"],
                        help="How to place files into the splits (default: copy).")
    parser.add_argument("--prefix_len", type=int, default=SPLIT_PREFIX_LEN)
    parser.add_argument("--train_size", type=int, default=SPLIT_TRAIN_SIZE)
    parser.add_argument("--seed", type=int, default=SPLIT_SEED)
    args = parser.parse_args()

    paths = load_config(args.config)["paths"]
    args.train_dir = args.train_dir or paths["static_dataset_train"]
    args.val_dir = args.val_dir or paths["static_dataset_validation"]
    if not args.source_dir:
        parser.error("--source_dir is required.")

    summary = split_dataset(
        Path(args.source_dir), Path(args.train_dir), Path(args.val_dir),
        mode=args.mode, prefix_len=args.prefix_len, train_size=args.train_size, seed=args.seed,
    )

    print("Static dataset split complete:")
    print(f"  mode:        {summary['mode']}")
    print(f"  train:       {summary['train_placed']}/{summary['train_expected']}")
    print(f"  validation:  {summary['validation_placed']}/{summary['validation_expected']}")
    if summary["missing"]:
        print(f"  WARNING: {len(summary['missing'])} ids missing from source "
              f"(first few: {summary['missing'][:5]}).")


if __name__ == "__main__":
    main()
