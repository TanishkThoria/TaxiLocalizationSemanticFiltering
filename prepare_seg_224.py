#!/usr/bin/env python3
"""Build a 224px segmentation dataset matching the goggle pipeline exactly.

Runs ONCE, offline. Turns ~84 GB of full-resolution PNGs and .pt masks into a
couple of GB of 224px JPEGs and mask PNGs, so training does not pay a full-res
decode plus torch.load on every single sample.

Images go through the identical transform as centercrop_dataset.py: centred
square crop, PIL LANCZOS resize, JPEG quality 92. Masks are cropped at native
resolution and POOLED down -- never interpolated -- because a centerline a few
pixels wide does not survive point sampling.

Also reports what each pooling mode does to the centerline class, so the
choice is measured rather than assumed.

Usage:
    cd ~/TaxiLocalizationSemanticFiltering
    source venv/bin/activate

    # inspect first, decide pooling mode, then build
    PYTHONPATH=src python prepare_seg_224.py --report-only --n 200
    PYTHONPATH=src python prepare_seg_224.py --pool max
    PYTHONPATH=src python prepare_seg_224.py --pool nearest   # ablation arm

Output layout (mirrors what TaxiwayDataset expects):
    data/dataset/static_224_<pool>/train/rgb/*.jpg
    data/dataset/static_224_<pool>/train/segmentation/*.png
    data/dataset/static_224_<pool>/validation/{rgb,segmentation}/
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from training.preprocess import (
    JPEG_QUALITY,
    NUM_CLASSES,
    POOL_MODES,
    center_square_box,
    crop_image_pil,
    native_class_index,
    pool_mask,
)

CLASS_NAMES = ["background", "hold-short", "centerline", "pavement"]


# --------------------------------------------------------------------------

def process_one(job) -> bool:
    src_rgb, src_mask, dst_rgb, dst_mask, size, mode = job
    try:
        im = Image.open(src_rgb).convert("RGB")
        im = crop_image_pil(im, size=size)
        im.save(dst_rgb, "JPEG", quality=JPEG_QUALITY)

        class_idx = native_class_index(str(src_mask))
        h, w = class_idx.shape
        y0, y1, x0, x1 = center_square_box(h, w)
        pooled = pool_mask(class_idx[y0:y1, x0:x1], size=size, mode=mode)
        Image.fromarray(pooled.numpy().astype(np.uint8), mode="L").save(dst_mask)
        return True
    except Exception as exc:  # noqa: BLE001
        print(f"FAIL {src_rgb}: {exc}")
        return False


def build_split(src: Path, dst: Path, size: int, mode: str, workers: int) -> int:
    rgb_paths = sorted((src / "rgb").glob("*.png"))
    if not rgb_paths:
        raise SystemExit(f"no PNGs under {src / 'rgb'}")

    (dst / "rgb").mkdir(parents=True, exist_ok=True)
    (dst / "segmentation").mkdir(parents=True, exist_ok=True)

    jobs = [
        (
            path,
            src / "segmentation" / (path.stem + ".pt"),
            dst / "rgb" / (path.stem + ".jpg"),
            dst / "segmentation" / (path.stem + ".png"),
            size,
            mode,
        )
        for path in rgb_paths
        if (src / "segmentation" / (path.stem + ".pt")).is_file()
    ]
    missing = len(rgb_paths) - len(jobs)
    if missing:
        print(f"  WARNING: {missing} frames have no matching mask and were skipped")

    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(tqdm(pool.map(process_one, jobs), total=len(jobs), desc=dst.name))

    ok = sum(results)
    print(f"  {dst}: {ok}/{len(jobs)} written")
    return ok


# --------------------------------------------------------------------------

def report(src: Path, size: int, n: int) -> None:
    """What does each pooling mode cost the centerline class?"""
    rgb_paths = sorted((src / "rgb").glob("*.png"))
    if not rgb_paths:
        raise SystemExit(f"no PNGs under {src / 'rgb'}")
    sample = rgb_paths[:: max(1, len(rgb_paths) // n)][:n]

    first = Image.open(sample[0])
    w, h = first.size
    y0, y1, x0, x1 = center_square_box(h, w)

    print("GEOMETRY")
    print(f"  native RGB         : {w} x {h}")
    print(f"  centre square crop : x[{x0}:{x1}] y[{y0}:{y1}]  ({x1-x0} x {y1-y0})")
    print(f"  width retained     : {100*(x1-x0)/w:.1f}%")
    print(f"  downsample factor  : {(y1-y0)/size:.2f}x -> {size}px")
    print(f"  a 1px native line  : ~{size/(y1-y0):.3f} px at {size}\n")

    mask_path = src / "segmentation" / (sample[0].stem + ".pt")
    raw = torch.load(mask_path, weights_only=True)
    live = [int(c) for c in range(raw.shape[0]) if raw[c].any()]
    print("MASK FORMAT")
    print(f"  shape / dtype      : {tuple(raw.shape)} / {raw.dtype}")
    print(f"  non-empty channels : {live}   (upstream uses [0, 1, 3])\n")

    native = np.zeros(NUM_CLASSES, dtype=np.int64)
    pooled_counts = {m: np.zeros(NUM_CLASSES, dtype=np.int64) for m in POOL_MODES}
    lost = {m: 0 for m in POOL_MODES}
    had_cl_total = 0

    for path in tqdm(sample, desc="scanning"):
        mp = src / "segmentation" / (path.stem + ".pt")
        if not mp.is_file():
            continue
        class_idx = native_class_index(str(mp))[y0:y1, x0:x1]
        native += np.bincount(class_idx.flatten().numpy(), minlength=NUM_CLASSES)
        had_cl = bool((class_idx == 2).any())
        had_cl_total += int(had_cl)
        for mode in POOL_MODES:
            out = pool_mask(class_idx, size=size, mode=mode)
            pooled_counts[mode] += np.bincount(
                out.flatten().numpy(), minlength=NUM_CLASSES
            )
            if had_cl and not bool((out == 2).any()):
                lost[mode] += 1

    print("\nCLASS PIXEL FRACTIONS (within crop)\n")
    header = f"  {'mode':<10}" + "".join(f"{c:>13}" for c in CLASS_NAMES)
    print(header)
    print("  " + "-" * (len(header) - 2))

    def row(label, counts):
        total = counts.sum()
        print(f"  {label:<10}" + "".join(f"{100*c/total:>12.4f}%" for c in counts))

    row("native", native)
    for mode in POOL_MODES:
        row(mode, pooled_counts[mode])

    print(f"\nCENTERLINE SURVIVAL  ({had_cl_total} of {len(sample)} frames have one)\n")
    native_frac = native[2] / native.sum()
    for mode in POOL_MODES:
        pct = 100 * lost[mode] / max(1, had_cl_total)
        # Compare FRACTIONS, not raw counts -- native frames have 1080^2 pixels
        # and pooled ones have 224^2, so raw counts are not comparable.
        pooled_frac = pooled_counts[mode][2] / pooled_counts[mode].sum()
        ratio = pooled_frac / native_frac if native_frac else float("nan")
        print(f"  {mode:<8} class deleted in {lost[mode]:>4} frames ({pct:5.1f}%)"
              f"   |  width {ratio:.2f}x native (1.00 = faithful)")

    print(
        "\n  'deleted' = ground truth had a centerline, the downsampled label has none.\n"
        "  Any nonzero count is silently corrupted training data. 'retained ~1.00x'\n"
        "  means the line survived at correct relative width."
    )


# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", default="data/dataset/static_dataset")
    parser.add_argument("--dst", default=None, help="default: data/dataset/static_224_<pool>")
    parser.add_argument("--size", type=int, default=224)
    parser.add_argument("--pool", default="max", choices=list(POOL_MODES))
    parser.add_argument("--workers", type=int, default=16)
    parser.add_argument("--report-only", action="store_true")
    parser.add_argument("--n", type=int, default=200, help="frames to sample for the report")
    args = parser.parse_args()

    src = Path(args.src)
    if not src.is_dir():
        raise SystemExit(f"missing source dataset: {src}")

    if args.report_only:
        report(src / "train", args.size, args.n)
        return

    dst = Path(args.dst) if args.dst else Path(f"data/dataset/static_{args.size}_{args.pool}")
    print(f"src : {src}")
    print(f"dst : {dst}")
    print(f"size: {args.size}   pool: {args.pool}   jpeg q{JPEG_QUALITY}\n")

    counts = {}
    for split in ("train", "validation"):
        counts[split] = build_split(src / split, dst / split, args.size, args.pool, args.workers)

    manifest = {
        "source": str(src.resolve()),
        "size": args.size,
        "mask_pool": args.pool,
        "jpeg_quality": JPEG_QUALITY,
        "resample": "PIL LANCZOS",
        "crop": "largest centred square (matches centercrop_dataset.py)",
        "counts": counts,
    }
    (dst / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nwrote {dst / 'manifest.json'}")
    print("Point --data-prefix at:", dst)


if __name__ == "__main__":
    main()
