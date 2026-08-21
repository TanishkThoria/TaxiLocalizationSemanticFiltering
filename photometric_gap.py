#!/usr/bin/env python3
"""Measure the photometric gap between sim and real, correctly.

Replaces an earlier version that had two real problems:

  1. It averaged HUE arithmetically. Hue is CIRCULAR (0 and 1 are the same
     colour) and is undefined for unsaturated pixels. At ~0.13 mean saturation
     most of a taxiway frame is near-grey, so a plain mean over hue is close to
     meaningless. This version uses a saturation-weighted circular mean and
     reports a concentration value R so you can see how much to trust it.

  2. It suggested SYMMETRIC ColorJitter ranges (+/- v) computed by dividing an
     absolute spread by the domain mean. For a small mean like saturation
     (~0.13) that inflates a negligible gap into a huge range. This version
     suggests explicit (low, high) multiplicative bounds and refuses to
     recommend an axis whose gap is below --min-gap sim std.

Also adds --bottom, which restricts the statistics to the lower fraction of the
frame. Whole-image statistics on these frames are dominated by sky and grass;
what the segmentation model needs is the pavement. Comparing whole-frame and
bottom-60% output tells you how much of an apparent gap is sky content rather
than a colorimetric difference in the surface you care about.

Usage:
    python photometric_gap.py \
        --sim  ~/img2img-turbo/data/cc_canon_224/train_A \
        --real ~/img2img-turbo/data/cc_canon_224/train_B --n 500

    python photometric_gap.py --sim ... --real ... --bottom 0.6
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

import cv2
import numpy as np

EXTS = ("*.png", "*.jpg", "*.jpeg", "*.bmp")


def collect(directory: Path, n: int, bottom: float) -> dict[str, np.ndarray]:
    paths: list[Path] = []
    for ext in EXTS:
        paths.extend(sorted(directory.glob(ext)))
    if not paths:
        raise SystemExit(f"no images found under {directory}")
    paths = paths[:: max(1, len(paths) // n)][:n]

    brightness, saturation, contrast = [], [], []
    hue_x, hue_y = [], []

    for path in paths:
        bgr = cv2.imread(str(path))
        if bgr is None:
            continue
        if bottom < 1.0:
            cut = int(bgr.shape[0] * (1.0 - bottom))
            bgr = bgr[cut:]
        hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV).astype(np.float32)
        h = hsv[..., 0] / 179.0   # OpenCV hue is 0..179
        s = hsv[..., 1] / 255.0
        v = hsv[..., 2] / 255.0

        brightness.append(v.mean())
        saturation.append(s.mean())
        contrast.append(v.std())

        # Saturation-weighted circular mean: grey pixels carry no hue
        # information, so let them contribute nothing.
        theta = 2.0 * math.pi * h
        weight = s.sum()
        if weight > 1e-6:
            hue_x.append(float((s * np.cos(theta)).sum() / weight))
            hue_y.append(float((s * np.sin(theta)).sum() / weight))

    print(f"  {directory}: {len(brightness)} images")
    return {
        "brightness": np.array(brightness),
        "saturation": np.array(saturation),
        "contrast": np.array(contrast),
        "hue_x": np.array(hue_x),
        "hue_y": np.array(hue_y),
    }


def circular_hue(stats: dict[str, np.ndarray]) -> tuple[float, float]:
    """Return (mean hue in [0,1), concentration R in [0,1])."""
    x, y = stats["hue_x"].mean(), stats["hue_y"].mean()
    mean = (math.atan2(y, x) / (2.0 * math.pi)) % 1.0
    return mean, math.hypot(x, y)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True)
    parser.add_argument("--real", required=True)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--bottom", type=float, default=1.0,
                        help="Use only the lower fraction of each frame (e.g. 0.6).")
    parser.add_argument("--min-gap", type=float, default=0.5,
                        help="Sim std below which an axis is reported as no evidence.")
    args = parser.parse_args()

    region = "whole frame" if args.bottom >= 1.0 else f"bottom {args.bottom:.0%}"
    print(f"sampling ({region}):")
    sim = collect(Path(args.sim).expanduser(), args.n, args.bottom)
    real = collect(Path(args.real).expanduser(), args.n, args.bottom)

    print(f"\n{'metric':<12}{'sim mean':>10}{'sim std':>10}"
          f"{'real mean':>11}{'real std':>10}{'real/sim':>10}{'gap/simstd':>12}")
    print("-" * 75)

    ranges: dict[str, tuple[float, float]] = {}
    verdicts: dict[str, str] = {}

    for key in ("brightness", "contrast", "saturation"):
        sm, ss = sim[key].mean(), sim[key].std()
        rm, rs = real[key].mean(), real[key].std()
        norm = (rm - sm) / ss if ss > 1e-8 else float("nan")
        print(f"{key:<12}{sm:>10.4f}{ss:>10.4f}{rm:>11.4f}{rs:>10.4f}"
              f"{rm/max(sm,1e-8):>10.2f}{norm:>12.2f}")

        # Multiplicative bounds that cover real +/- 2 real-std, always
        # including 1.0 so the sim distribution itself stays reachable.
        low = min(1.0, (rm - 2 * rs) / max(sm, 1e-8))
        high = max(1.0, (rm + 2 * rs) / max(sm, 1e-8))
        ranges[key] = (max(0.0, low), high)
        verdicts[key] = "act" if abs(norm) >= args.min_gap else "no evidence"

    sim_hue, sim_r = circular_hue(sim)
    real_hue, real_r = circular_hue(real)
    delta = abs(sim_hue - real_hue)
    delta = min(delta, 1.0 - delta)  # circular distance
    print(f"{'hue (circ)':<12}{sim_hue:>10.4f}{'R=' + f'{sim_r:.2f}':>10}"
          f"{real_hue:>11.4f}{'R=' + f'{real_r:.2f}':>10}"
          f"{'':>10}{'':>12}")
    print(f"{'':<12}circular distance = {delta:.4f} of the hue circle "
          f"({delta*360:.1f} degrees)")

    print("\nSUGGESTED RANGES (albumentations ColorJitter accepts (low, high) tuples)\n")
    for key in ("brightness", "contrast", "saturation"):
        low, high = ranges[key]
        if verdicts[key] == "act":
            print(f"  {key:<12} ({low:.2f}, {high:.2f})")
        else:
            print(f"  {key:<12} (1.00, 1.00)    <- gap below {args.min_gap} sim std, "
                  f"no evidence this axis matters")

    print(f"\n  hue          0.00 - 0.01     <- see note")
    print(
        "\nNote on hue. Two reasons to distrust a large hue gap here:\n"
        "  * R is the concentration of the circular mean. Low R (< ~0.5) means\n"
        "    the hue distribution is spread out and its mean is not a stable\n"
        "    summary of anything.\n"
        "  * Whole-frame hue is dominated by sky and vegetation, not pavement.\n"
        "    Re-run with --bottom 0.6; if the gap collapses, it was sky content,\n"
        "    which is a CONTENT difference for the goggle to handle, not a\n"
        "    colorimetric one for augmentation to cover.\n"
        "  Yellow paint sits near hue 0.14-0.17. Jitter of 0.05 rotates it ~18\n"
        "  degrees; 0.17 rotates it past red or green entirely. The centerline\n"
        "  class depends on that colour, so let the ablation prove hue jitter\n"
        "  helps before adopting it."
    )


if __name__ == "__main__":
    main()
