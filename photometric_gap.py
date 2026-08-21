#!/usr/bin/env python3
"""Measure the actual brightness/saturation/hue gap between sim and real.

Purpose: choose augmentation ranges from data instead of from habit. If real
frames sit 0.6 std below sim in brightness, an augmentation range that only
covers +/-0.15 will never present the model with a real-looking input, and the
ablation will show "augmentation didn't help" for the wrong reason.

Reports, per domain: mean and std of HSV value (brightness), saturation, and
hue, plus the standardised gap between domains. Ends with suggested
ColorJitter ranges wide enough to cover the observed gap.

Usage:
    python photometric_gap.py \
        --sim  ~/img2img-turbo/data/cc_canon_224/train_A \
        --real ~/img2img-turbo/data/cc_canon_224/train_B \
        --n 500

Point --sim at the SAME images the segmentation model will train on. If you
run it against the 224 crops from your goggle dataset, the numbers describe
the goggle's training distribution; if you run it against the freshly cropped
static_dataset, they describe the segmentation model's. Those are different
sim pools and may differ -- worth checking both.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

EXTS = ("*.png", "*.jpg", "*.jpeg")


def collect(directory: Path, n: int) -> np.ndarray:
    paths: list[Path] = []
    for ext in EXTS:
        paths.extend(sorted(directory.glob(ext)))
    if not paths:
        raise SystemExit(f"no images found under {directory}")
    step = max(1, len(paths) // n)
    paths = paths[::step][:n]

    rows = []
    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        # OpenCV: H in [0,179], S and V in [0,255]. Normalise to [0,1].
        rows.append(
            [
                hsv[..., 2].mean() / 255.0,  # value / brightness
                hsv[..., 1].mean() / 255.0,  # saturation
                hsv[..., 0].mean() / 179.0,  # hue
                hsv[..., 2].std() / 255.0,   # within-image contrast proxy
            ]
        )
    print(f"  {directory}: {len(rows)} images")
    return np.array(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True)
    parser.add_argument("--real", required=True)
    parser.add_argument("--n", type=int, default=500)
    args = parser.parse_args()

    print("sampling:")
    sim = collect(Path(args.sim).expanduser(), args.n)
    real = collect(Path(args.real).expanduser(), args.n)

    names = ["brightness", "saturation", "hue", "contrast"]
    print(f"\n{'metric':<12}{'sim mean':>10}{'sim std':>10}"
          f"{'real mean':>11}{'real std':>10}{'gap':>9}{'gap/simstd':>12}")
    print("-" * 74)

    gaps = {}
    for i, name in enumerate(names):
        sm, ss = sim[:, i].mean(), sim[:, i].std()
        rm, rs = real[:, i].mean(), real[:, i].std()
        gap = rm - sm
        gaps[name] = (gap, ss)
        norm = gap / ss if ss > 1e-8 else float("nan")
        print(f"{name:<12}{sm:>10.4f}{ss:>10.4f}{rm:>11.4f}{rs:>10.4f}"
              f"{gap:>9.4f}{norm:>12.2f}")

    print("\nSUGGESTED COLORJITTER RANGES")
    print("Rule: cover the mean gap plus roughly two real-domain std, expressed")
    print("as a multiplicative fraction of the sim mean. These are a starting")
    print("point for the ablation, not a final answer.\n")

    for i, key in enumerate(["brightness", "saturation"]):
        sm = sim[:, i].mean()
        rm, rs = real[:, i].mean(), real[:, i].std()
        need = (abs(rm - sm) + 2 * rs) / max(sm, 1e-6)
        print(f"  {key:<12} >= {min(need, 1.0):.2f}")

    hue_gap = abs(real[:, 2].mean() - sim[:, 2].mean())
    print(f"  {'hue':<12} >= {hue_gap:.3f}   "
          f"(ColorJitter hue is a fraction of the full circle; "
          f"stay conservative -- see note)")
    print("\nNote on hue: yellow-on-grey is the dominant colour cue for the")
    print("centerline class. If the measured hue gap is small (< ~0.02), prefer")
    print("leaving hue jitter near zero rather than 'rounding up for safety' --")
    print("wide hue jitter can remove the feature you depend on.")


if __name__ == "__main__":
    main()
