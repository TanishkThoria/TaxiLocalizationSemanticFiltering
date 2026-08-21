#!/usr/bin/env python3
"""Check that each augmentation arm does what it was designed to do.

Eyeballing a grid tells you the yellow line survived. It does not tell you
whether the augmented sim distribution actually reaches the real domain, or
whether the transform is destroying information by clipping. Two checks:

  1. DISTRIBUTION MATCH. The ranges in AUGMENTATION_ARMS were derived to cover
     real's brightness/contrast/saturation. Verify that augmented sim actually
     overlaps real rather than overshooting past it. An arm that lands far
     beyond real is not "extra robustness", it is training on inputs that will
     never occur.

  2. CLIPPING. Contrast up to 3.0 pushes highlights past 255, where they are
     irrecoverably flattened. Reported both whole-frame (mostly sky, low cost)
     and on the bottom 60% (pavement, where clipping destroys the signal the
     model needs). The per-frame worst case matters more than the mean --
     already-bright frames like snow are where clipping bites first.

Usage:
    cd ~/TaxiLocalizationSemanticFiltering
    PYTHONPATH=src python check_aug.py \
        --sim  data/dataset/static_224_max/train/rgb \
        --real ~/img2img-turbo/data/cc_canon_224/train_B --n 200
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

from training.preprocess import AUGMENTATION_ARMS, build_augmentation

EXTS = ("*.png", "*.jpg", "*.jpeg")
CLIP = 250  # a channel at or above this is effectively blown


def paths_in(directory: Path, n: int) -> list[Path]:
    found: list[Path] = []
    for ext in EXTS:
        found.extend(sorted(directory.glob(ext)))
    if not found:
        raise SystemExit(f"no images under {directory}")
    return found[:: max(1, len(found) // n)][:n]


def stats(rgb: np.ndarray, bottom: float = 1.0) -> tuple[float, float, float, float]:
    """Return (brightness, contrast, saturation, clipped fraction)."""
    if bottom < 1.0:
        rgb = rgb[int(rgb.shape[0] * (1.0 - bottom)):]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
    v = hsv[..., 2] / 255.0
    s = hsv[..., 1] / 255.0
    clipped = float((rgb.max(axis=2) >= CLIP).mean())
    return float(v.mean()), float(v.std()), float(s.mean()), clipped


def summarise(rows: list[tuple[float, float, float, float]]) -> dict[str, float]:
    arr = np.array(rows)
    return {
        "brightness": arr[:, 0].mean(),
        "brightness_p5": np.percentile(arr[:, 0], 5),
        "brightness_p95": np.percentile(arr[:, 0], 95),
        "contrast": arr[:, 1].mean(),
        "contrast_p5": np.percentile(arr[:, 1], 5),
        "contrast_p95": np.percentile(arr[:, 1], 95),
        "saturation": arr[:, 2].mean(),
        "clip_mean": arr[:, 3].mean(),
        "clip_p95": np.percentile(arr[:, 3], 95),
        "clip_max": arr[:, 3].max(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sim", required=True, help="prepared 224 sim rgb dir")
    parser.add_argument("--real", required=True, help="real 224 dir (the target)")
    parser.add_argument("--n", type=int, default=200)
    parser.add_argument("--bottom", type=float, default=0.6)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    sim_paths = paths_in(Path(args.sim).expanduser(), args.n)
    real_paths = paths_in(Path(args.real).expanduser(), args.n)

    sim_imgs = [np.asarray(Image.open(p).convert("RGB")) for p in sim_paths]
    real_imgs = [np.asarray(Image.open(p).convert("RGB")) for p in real_paths]

    target = summarise([stats(im) for im in real_imgs])
    target_b = summarise([stats(im, args.bottom) for im in real_imgs])

    print(f"sim: {len(sim_imgs)} frames from {args.sim}")
    print(f"real target: {len(real_imgs)} frames from {args.real}\n")

    print("DISTRIBUTION MATCH (whole frame) -- mean [p5-p95] per arm\n")
    print(f"  {'arm':<12}{'brightness':>26}{'contrast':>26}{'saturation':>12}")
    print("  " + "-" * 74)

    def fmt(d: dict[str, float], key: str) -> str:
        return f"{d[key]:.3f} [{d[key + '_p5']:.3f}-{d[key + '_p95']:.3f}]"

    print(f"  {'REAL':<12}{fmt(target, 'brightness'):>26}"
          f"{fmt(target, 'contrast'):>26}{target['saturation']:>12.4f}")

    results: dict[str, dict[str, float]] = {}
    results_b: dict[str, dict[str, float]] = {}

    for arm, kwargs in AUGMENTATION_ARMS.items():
        np.random.seed(args.seed)
        aug = build_augmentation(**kwargs)
        out, out_b = [], []
        for im in sim_imgs:
            a = im if aug is None else aug(image=im)["image"]
            out.append(stats(a))
            out_b.append(stats(a, args.bottom))
        results[arm] = summarise(out)
        results_b[arm] = summarise(out_b)
        r = results[arm]
        print(f"  {arm:<12}{fmt(r, 'brightness'):>26}"
              f"{fmt(r, 'contrast'):>26}{r['saturation']:>12.4f}")

    print("\n  What matters is COVERAGE, not matching the mean. An arm whose")
    print("  [p5-p95] band contains REAL's mean is presenting the model with")
    print("  target-like frames, even if its own mean sits elsewhere -- the two")
    print("  targets here pull contrast in opposite directions, so no single")
    print("  mean can match both. An arm whose band sits entirely past REAL is")
    print("  training on inputs that do not occur.\n")

    print("CLIPPING -- fraction of pixels with a channel >= 250\n")
    print(f"  {'arm':<12}{'whole mean':>12}{'whole p95':>11}"
          f"{'ground mean':>13}{'ground p95':>12}{'ground max':>12}")
    print("  " + "-" * 72)
    print(f"  {'REAL':<12}{target['clip_mean']:>12.4f}{target['clip_p95']:>11.4f}"
          f"{target_b['clip_mean']:>13.4f}{target_b['clip_p95']:>12.4f}"
          f"{target_b['clip_max']:>12.4f}")
    for arm in AUGMENTATION_ARMS:
        r, rb = results[arm], results_b[arm]
        print(f"  {arm:<12}{r['clip_mean']:>12.4f}{r['clip_p95']:>11.4f}"
              f"{rb['clip_mean']:>13.4f}{rb['clip_p95']:>12.4f}"
              f"{rb['clip_max']:>12.4f}")

    print("\n  Whole-frame clipping is mostly sky and costs little -- background")
    print("  stays background when blown out. GROUND clipping is the number that")
    print("  matters: it flattens the pavement texture and paint contrast the")
    print("  model depends on. Compare each arm's ground column against REAL's.")
    print("  'ground max' is the worst single frame -- already-bright frames")
    print("  (snow, wet glare) clip first, and those are the frames where the")
    print("  centerline was hardest to see to begin with.")


if __name__ == "__main__":
    main()
