"""Preprocessing that matches img2img-turbo/scripts/centercrop_dataset.py EXACTLY.

Why this file exists: the segmentation model must see pixel-for-pixel what the
goggle pipeline produces. Matching the crop box is not enough -- the resampling
filter and the JPEG round-trip both change the image, and both change it most
at exactly the feature you care about (a thin, saturated line against a flat
grey background).

Verified against centercrop_dataset.py:
  - side = min(w, h); left = (w-side)//2; top = (h-side)//2   [identical]
  - PIL Image.LANCZOS resize to (size, size)                   [NOT cv2]
  - saved as JPEG quality=92                                   [lossy]

The JPEG step is deliberate, not an oversight. Your goggle inputs and outputs
have been through it, so the segmentation model must be trained on images that
have been through it too.

MASKS are a separate problem. They are never JPEG'd (lossy compression on a
label map is meaningless) and they are never interpolated. A taxiway centerline
is a handful of pixels wide at native resolution; point-sampling it down by ~5x
deletes it from some rows and produces broken ground truth. Pooling instead
asks "was there any centerline in this window", which preserves the line at
correct relative width.

Class index convention (unchanged from upstream model.py):
    0 = background, 1 = hold-short, 2 = centerline, 3 = pavement
Ties resolve to the lower index, so lines beat pavement.
"""

from __future__ import annotations

import io

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

NUM_CLASSES = 4
POOL_MODES = ("max", "avg", "min", "nearest")

JPEG_QUALITY = 92  # must equal centercrop_dataset.py


# --------------------------------------------------------------------------
# Geometry -- identical to centercrop_dataset.crop_one
# --------------------------------------------------------------------------

def center_square_box(height: int, width: int) -> tuple[int, int, int, int]:
    """Largest centred square. Returns (y0, y1, x0, x1)."""
    side = min(height, width)
    y0 = (height - side) // 2
    x0 = (width - side) // 2
    return y0, y0 + side, x0, x0 + side


def crop_image_pil(im: Image.Image, size: int = 224) -> Image.Image:
    """Centre-square-crop and LANCZOS-resize. Mirrors centercrop_dataset.py."""
    w, h = im.size
    side = min(w, h)
    left = (w - side) // 2
    top = (h - side) // 2
    im = im.crop((left, top, left + side, top + side))
    return im.resize((size, size), Image.LANCZOS)


def jpeg_roundtrip(im: Image.Image, quality: int = JPEG_QUALITY) -> Image.Image:
    """Encode to JPEG and decode back, in memory.

    Use this when reading a source PNG that will be compared against images
    that were written to disk as JPEG. Skip it if you are reading an already
    compressed .jpg -- doubling the compression is not the same thing.
    """
    buffer = io.BytesIO()
    im.save(buffer, "JPEG", quality=quality)
    buffer.seek(0)
    return Image.open(buffer).convert("RGB")


def prepare_rgb(path: str, size: int = 224) -> np.ndarray:
    """PNG on disk -> HWC uint8 RGB at `size`, having been through JPEG q92."""
    im = Image.open(path).convert("RGB")
    im = crop_image_pil(im, size=size)
    im = jpeg_roundtrip(im)
    return np.asarray(im, dtype=np.uint8)


# --------------------------------------------------------------------------
# Mask pooling
# --------------------------------------------------------------------------

def pool_mask(
    class_idx: torch.Tensor,
    size: int = 224,
    mode: str = "max",
    threshold: float = 0.5,
) -> torch.Tensor:
    """Downsample an ALREADY CROPPED (H, W) class-index mask to (size, size).

    Pooling runs on the FOREGROUND channels only. Background is class 0 and is
    1 wherever nothing else is, so max-pooling all four channels and taking
    argmax would return background almost everywhere -- it wins every tie at
    index 0. Instead we pool classes 1..3 and assign background only where no
    foreground class clears the cutoff.

    Modes:
      max     -- any foreground pixel in the window survives. Preserves thin
                 lines. Default, and the one that fixes broken centerlines.
      avg     -- window coverage fraction, thresholded. Thin lines below
                 `threshold` coverage are lost.
      min     -- foreground only where the window is entirely that class.
                 Erodes hard; expect centerlines to vanish. For the ablation.
      nearest -- point sampling. The naive baseline, so you can measure what
                 pooling actually bought.
    """
    if mode not in POOL_MODES:
        raise ValueError(f"mode must be one of {POOL_MODES}, got {mode!r}")

    if tuple(class_idx.shape[-2:]) == (size, size):
        return class_idx

    if mode == "nearest":
        out = F.interpolate(class_idx[None, None].float(), size=(size, size), mode="nearest")
        return out[0, 0].long()

    onehot = F.one_hot(class_idx, num_classes=NUM_CLASSES)  # (H, W, 4)
    fg = onehot.permute(2, 0, 1)[1:].float()[None]          # (1, 3, H, W)

    if mode == "max":
        pooled, cutoff = F.adaptive_max_pool2d(fg, (size, size)), 0.5
    elif mode == "avg":
        pooled, cutoff = F.adaptive_avg_pool2d(fg, (size, size)), threshold
    else:  # min
        pooled, cutoff = -F.adaptive_max_pool2d(-fg, (size, size)), 0.5

    pooled = pooled[0]
    best = pooled.argmax(dim=0) + 1
    has_fg = pooled.max(dim=0).values >= cutoff
    return torch.where(has_fg, best, torch.zeros_like(best)).long()


def native_class_index(mask_path: str) -> torch.Tensor:
    """Load a raw .pt mask and return a native-resolution (H, W) class index map.

    Mirrors upstream channel selection: channels [0, 1, 3] are the populated
    ones, with a zero background channel prepended before argmax.
    """
    raw = torch.load(mask_path, weights_only=True).long()[[0, 1, 3]]
    background = torch.zeros(1, raw.shape[1], raw.shape[2], dtype=raw.dtype)
    return torch.argmax(torch.cat([background, raw], dim=0), dim=0)


def prepare_mask(
    mask_path: str,
    size: int = 224,
    mode: str = "max",
    threshold: float = 0.5,
) -> np.ndarray:
    """Raw .pt -> cropped, pooled (size, size) uint8 class-index array."""
    class_idx = native_class_index(mask_path)
    h, w = class_idx.shape
    y0, y1, x0, x1 = center_square_box(h, w)
    pooled = pool_mask(class_idx[y0:y1, x0:x1], size=size, mode=mode, threshold=threshold)
    return pooled.numpy().astype(np.uint8)


def load_prepared_mask(path: str) -> torch.Tensor:
    """Prepared mask PNG -> one-hot (4, H, W) float tensor."""
    idx = torch.from_numpy(np.asarray(Image.open(path), dtype=np.int64))
    return F.one_hot(idx, num_classes=NUM_CLASSES).permute(2, 0, 1).float()


# --------------------------------------------------------------------------
# Colour augmentation
# --------------------------------------------------------------------------

def build_augmentation(
    gamma=None,
    brightness=0.0,
    contrast=0.0,
    saturation=0.0,
    hue=0.0,
    p: float = 1.0,
):
    """Photometric-only augmentation. Returns None if nothing would change.

    BRIGHTNESS IS DONE WITH GAMMA, NOT MULTIPLICATION. Multiplicative
    brightness on a pool with a wide brightness spread truncates the bright
    tail: full sim has mean 0.428 but std 0.123, so snow and sunny frames sit
    near 0.7-0.8 and a x1.8 factor pushes them past 1.0, where they are
    irrecoverably flattened. Measured with check_aug.py, that produced
    ground-level clipping 250x above what real footage shows, and entire frames
    blown to pure white -- while the DISTRIBUTION MEAN matched the target
    perfectly, which is how the problem hid.

    Gamma (v -> v**g) is monotone and maps [0, 1] onto itself, so it cannot
    clip at all. g < 1 brightens. Pass as a (low, high) tuple of gamma values.

    contrast/saturation accept either a float v (symmetric range
    [max(0, 1-v), 1+v]) or an explicit (low, high) tuple of multiplicative
    factors. Prefer tuples: the measured gaps are directional.

    hue is a fraction of the full colour circle, always symmetric: [-hue, +hue].

    `brightness` is retained only for backward compatibility and should
    normally be left at 0. Use `gamma`.

    Photometric ONLY -- no flips, rotations or affine warps. The premise of the
    goggle pipeline is that geometry survives translation; an evaluation model
    carrying learned geometric invariances could mask the exact failure you are
    trying to detect.

    Applied to the image only; masks are untouched by construction.
    """

    def active(value, identity: tuple[float, float]) -> bool:
        if value is None:
            return False
        if isinstance(value, (tuple, list)):
            return tuple(float(v) for v in value) != identity
        return float(value) > 0.0

    jitter_on = (
        active(brightness, (1.0, 1.0))
        or active(contrast, (1.0, 1.0))
        or active(saturation, (1.0, 1.0))
        or active(hue, (0.0, 0.0))
    )
    gamma_on = active(gamma, (1.0, 1.0))

    if not (jitter_on or gamma_on):
        return None

    import albumentations as A

    transforms = []
    if gamma_on:
        # albumentations expresses gamma_limit in percent
        transforms.append(
            A.RandomGamma(
                gamma_limit=(int(round(gamma[0] * 100)), int(round(gamma[1] * 100))),
                p=1.0,
            )
        )
    if jitter_on:
        transforms.append(
            A.ColorJitter(
                brightness=brightness, contrast=contrast,
                saturation=saturation, hue=hue, p=1.0,
            )
        )
    return A.Compose(transforms, p=p)


# Ranges below come from photometric_gap.py measured on the pool the model
# ACTUALLY TRAINS ON -- data/dataset/static_224_max/train/rgb -- against both
# distributions it will be scored against. An earlier version of this file used
# canonical sim (cc_canon_224/train_A) as the sim reference, which is a
# different and much brighter pool, and every range came out backwards.
#
#   full sim (train pool)   brightness 0.428   contrast 0.153   saturation 0.162
#   -> raw real (train_B)        x1.25            x1.45            x0.86
#   -> canonical sim (train_A)   x1.48            x0.67            x0.81
#
#  * BRIGHTNESS only needs to go UP, and is applied as GAMMA so it cannot clip.
#    g = 0.74 lifts 0.428 to raw real's 0.536; g = 0.54 reaches canonical's
#    0.632. The (0.50, 1.10) range covers both with headroom.
#
#  * CONTRAST must span BOTH directions. Raw real is higher contrast than full
#    sim; goggled output resembles canonical sim, which is lower. A one-sided
#    range leaves one of the two evaluation arms uncovered. Ceiling 2.0, not
#    3.0: at 3.0 check_aug.py measured ground clipping 30x above real.
#
#  * SATURATION shows no independent gap (0.86x, 0.81x, both under half a sim
#    std). The downward range is COMPENSATION: contrast stretching inflates HSV
#    saturation as a side effect -- the contrast-only arm took saturation from
#    0.158 to 0.225 with no saturation jitter configured. Widened to (0.60,
#    1.00) because (0.75, 1.05) left it at 0.207 against a target of 0.139.
#    Do not report this axis as a finding.
#
# HUE stays near zero. Full sim reads 0.221 (R=0.41) and canonical sim 0.565
# (R=0.53) despite both being X-Plane output: clear-sky canonical has blue sky
# carrying the saturation weight, while full sim's overcast frames have grey
# sky and vegetation dominates. That is a weather-content effect, and both R
# values are at or below the stability threshold.
#
# Ladder ordered by evidence, strongest axis first. `wide` exists to TEST the
# claim that pushing further hurts rather than to assert it.
AUGMENTATION_ARMS = {
    "none":       dict(gamma=(1.00, 1.00), contrast=(1.00, 1.00),
                       saturation=(1.00, 1.00), hue=0.0),
    "contrast":   dict(gamma=(1.00, 1.00), contrast=(0.65, 2.00),
                       saturation=(1.00, 1.00), hue=0.0),
    "gamma":      dict(gamma=(0.50, 1.10), contrast=(1.00, 1.00),
                       saturation=(1.00, 1.00), hue=0.0),
    "gamma_ctr":  dict(gamma=(0.50, 1.10), contrast=(0.65, 2.00),
                       saturation=(1.00, 1.00), hue=0.0),
    "desat":      dict(gamma=(0.50, 1.10), contrast=(0.65, 2.00),
                       saturation=(0.60, 1.00), hue=0.0),
    "plus_hue":   dict(gamma=(0.50, 1.10), contrast=(0.65, 2.00),
                       saturation=(0.60, 1.00), hue=0.01),
    "wide":       dict(gamma=(0.40, 1.20), contrast=(0.55, 2.40),
                       saturation=(0.50, 1.05), hue=0.03),
}
