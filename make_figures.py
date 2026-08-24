#!/usr/bin/env python3
"""Generate every figure for the weekly deck in one place.

Subcommands (run `all` to get everything):

  headline    published checkpoint vs retrained baseline, same frames
  arms        one row per augmentation arm, predicted masks on the same frames
  pooling     the same label under max / avg / min / nearest downsampling
  augment     what each augmentation arm does to the input image
  confusion   per-class 2x2 confusion + a derived 4-class matrix
  failures    worst frames by centerline IoU for a given checkpoint
  bars        centerline IoU per arm as a bar chart

IMPORTANT -- the model head is MULTILABEL, not softmax. Each of the 3 output
channels is thresholded independently at logit > 0 (equivalent to probability
> 0.5), and channel c corresponds to mask one-hot channel c+1. That is exactly
how evaluate_model.py and the training loop compute IoU, and this script uses
the same rule so the pictures and the numbers agree.

Because the head is multilabel, a pixel can be predicted as two classes at
once. The 4-class confusion matrix is therefore a DERIVED view (argmax over
the three logits, background where none exceeds 0) and will not reproduce the
IoU numbers exactly. The per-class 2x2 matrices are the faithful ones.

Usage:
    cd ~/TaxiLocalizationSemanticFiltering
    PYTHONPATH=src python make_figures.py all
    PYTHONPATH=src python make_figures.py confusion --arms none gamma_ctr
    PYTHONPATH=src python make_figures.py failures --arm none --n 8
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm

from training.model import UNetResNet50
from training.preprocess import (
    AUGMENTATION_ARMS,
    NUM_CLASSES,
    POOL_MODES,
    build_augmentation,
    center_square_box,
    crop_image_pil,
    native_class_index,
    pool_mask,
)

CLASS_NAMES = ["background", "hold-short", "centerline", "pavement"]
CLASS_COLOURS = {
    1: (220, 50, 50),    # hold-short  red
    2: (60, 220, 60),    # centerline  green
    3: (70, 110, 230),   # pavement    blue
}
FIG_DIR = Path("output/figures")
CKPT_ROOT = Path("data/segmentation_model")
DATA_224 = Path("data/dataset/static_224_max")
DATA_NATIVE = Path("data/dataset/static_dataset")

ARM_ORDER = ["none", "contrast", "gamma", "gamma_ctr", "desat", "plus_hue", "wide"]


# --------------------------------------------------------------------------
# loading
# --------------------------------------------------------------------------

def checkpoint_path(arm: str, pool: str = "max") -> Path | None:
    if arm == "published":
        for name in ("best_model_avg.pth", "best_model.pth"):
            p = CKPT_ROOT / "published" / name
            if p.is_file():
                return p
        return None
    p = CKPT_ROOT / f"seg_224_{pool}_{arm}" / "best_model_avg.pth"
    return p if p.is_file() else None


def load_model(path: Path, device: str) -> torch.nn.Module:
    state = torch.load(path, map_location="cpu")
    n = int(state["segmentation_head.0.weight"].shape[0])
    model = UNetResNet50(num_classes=n, pretrained=False)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def val_frame_ids(limit: int | None = None) -> list[str]:
    ids = sorted(p.stem for p in (DATA_224 / "validation" / "rgb").glob("*.jpg"))
    if not ids:
        raise SystemExit(f"no validation frames under {DATA_224/'validation'/'rgb'}")
    if limit:
        step = max(1, len(ids) // limit)
        ids = ids[::step][:limit]
    return ids


def load_frame(frame_id: str, split: str = "validation") -> tuple[np.ndarray, np.ndarray]:
    """Return (HWC uint8 rgb, HW uint8 class index)."""
    rgb = np.asarray(
        Image.open(DATA_224 / split / "rgb" / f"{frame_id}.jpg").convert("RGB")
    )
    mask = np.asarray(
        Image.open(DATA_224 / split / "segmentation" / f"{frame_id}.png")
    )
    return rgb, mask


@torch.no_grad()
def predict(model, rgb: np.ndarray, device: str) -> tuple[np.ndarray, np.ndarray]:
    """Return (multilabel binary preds (3,H,W), derived class map (H,W))."""
    x = torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)
    logits = model(x[None].to(device))[0].cpu()
    binary = (logits > 0.0).numpy().astype(np.uint8)          # faithful to the metric
    best = logits.argmax(dim=0).numpy() + 1                   # derived single-label
    any_fg = (logits > 0.0).any(dim=0).numpy()
    class_map = np.where(any_fg, best, 0).astype(np.uint8)
    return binary, class_map


def overlay(rgb: np.ndarray, class_map: np.ndarray, alpha: float = 0.55) -> np.ndarray:
    out = rgb.astype(np.float32).copy()
    for cls, colour in CLASS_COLOURS.items():
        sel = class_map == cls
        if sel.any():
            out[sel] = (1 - alpha) * out[sel] + alpha * np.array(colour, dtype=np.float32)
    return out.astype(np.uint8)


def grid(rows: list[tuple[str, list[np.ndarray]]], title: str, path: Path,
         col_labels: list[str] | None = None, scale: float = 1.9) -> None:
    """rows = [(row_label, [image, ...]), ...]"""
    n_rows, n_cols = len(rows), len(rows[0][1])
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(scale * n_cols, scale * n_rows + 0.6),
        squeeze=False,
    )
    for r, (label, images) in enumerate(rows):
        for c, img in enumerate(images):
            ax = axes[r][c]
            ax.imshow(img, interpolation="nearest")
            ax.set_xticks([]); ax.set_yticks([])
            for spine in ax.spines.values():
                spine.set_visible(False)
            if c == 0:
                ax.set_ylabel(label, fontsize=9, rotation=0,
                              ha="right", va="center", labelpad=8)
            if r == 0 and col_labels:
                ax.set_title(col_labels[c], fontsize=8)
    fig.suptitle(title, fontsize=12, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.98))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {path}")


# --------------------------------------------------------------------------
# figures
# --------------------------------------------------------------------------

def fig_headline(args, device: str) -> None:
    ids = val_frame_ids(args.n)
    frames = [load_frame(i) for i in ids]

    rows: list[tuple[str, list[np.ndarray]]] = [
        ("input", [f[0] for f in frames]),
        ("ground truth", [overlay(r, m) for r, m in frames]),
    ]
    for label, arm in (("published\n(as-is)", "published"), ("retrained\n224px", "none")):
        path = checkpoint_path(arm)
        if path is None:
            print(f"  skipping {arm}: no checkpoint")
            continue
        model = load_model(path, device)
        rows.append((label, [overlay(r, predict(model, r, device)[1]) for r, _ in frames]))
        del model
        torch.cuda.empty_cache()

    grid(rows,
         "Published checkpoint vs retrained at pipeline preprocessing (224px centre crop)",
         FIG_DIR / "fig_headline_published_vs_retrained.png")


def fig_arms(args, device: str) -> None:
    ids = val_frame_ids(args.n)
    frames = [load_frame(i) for i in ids]
    rows = [("input", [f[0] for f in frames]),
            ("ground truth", [overlay(r, m) for r, m in frames])]

    for arm in ARM_ORDER:
        path = checkpoint_path(arm)
        if path is None:
            continue
        model = load_model(path, device)
        rows.append((arm, [overlay(r, predict(model, r, device)[1]) for r, _ in frames]))
        del model
        torch.cuda.empty_cache()

    nearest = checkpoint_path("none", pool="nearest")
    if nearest is not None:
        model = load_model(nearest, device)
        rows.append(("none\n(nearest pool)",
                     [overlay(r, predict(model, r, device)[1]) for r, _ in frames]))
        del model
        torch.cuda.empty_cache()

    grid(rows, "Predicted masks by augmentation arm (green = centerline)",
         FIG_DIR / "fig_arms_filmstrip.png")


def fig_pooling(args, device: str) -> None:
    """What each downsampling mode does to the SAME label."""
    native_ids = sorted(p.stem for p in (DATA_NATIVE / "train" / "rgb").glob("*.png"))
    if not native_ids:
        print("  skipping pooling figure: native dataset not found")
        return
    chosen = native_ids[:: max(1, len(native_ids) // args.n)][: args.n]

    rgb_row, rows_by_mode = [], {m: [] for m in POOL_MODES}
    for frame_id in chosen:
        im = Image.open(DATA_NATIVE / "train" / "rgb" / f"{frame_id}.png").convert("RGB")
        rgb = np.asarray(crop_image_pil(im, 224))
        rgb_row.append(rgb)

        idx = native_class_index(str(DATA_NATIVE / "train" / "segmentation" / f"{frame_id}.pt"))
        h, w = idx.shape
        y0, y1, x0, x1 = center_square_box(h, w)
        cropped = idx[y0:y1, x0:x1]
        for mode in POOL_MODES:
            pooled = pool_mask(cropped, size=224, mode=mode).numpy().astype(np.uint8)
            rows_by_mode[mode].append(overlay(rgb, pooled))

    rows = [("input", rgb_row)] + [(m, rows_by_mode[m]) for m in POOL_MODES]
    grid(rows, "Label downsampling 1080\u2192224: what each pooling mode keeps",
         FIG_DIR / "fig_pooling_labels.png")


def fig_augment(args, device: str) -> None:
    ids = val_frame_ids(args.n)
    base = [load_frame(i)[0] for i in ids]
    rows = []
    for arm in ARM_ORDER:
        if arm not in AUGMENTATION_ARMS:
            continue
        np.random.seed(0)
        aug = build_augmentation(**AUGMENTATION_ARMS[arm])
        rows.append((arm, [im if aug is None else aug(image=im)["image"] for im in base]))
    grid(rows, "Augmentation arms applied to the same sim frames",
         FIG_DIR / "fig_augmentation_arms.png")


@torch.no_grad()
def confusion_for(arm: str, device: str, limit: int | None) -> dict | None:
    path = checkpoint_path(arm)
    if path is None:
        return None
    model = load_model(path, device)
    ids = val_frame_ids(limit)

    per_class = np.zeros((3, 2, 2), dtype=np.int64)   # [cls][true][pred]
    four = np.zeros((NUM_CLASSES, NUM_CLASSES), dtype=np.int64)
    overlap = 0
    total = 0

    for frame_id in tqdm(ids, desc=f"confusion {arm}"):
        rgb, gt = load_frame(frame_id)
        binary, class_map = predict(model, rgb, device)
        for c in range(3):
            t = (gt == c + 1)
            p = binary[c].astype(bool)
            per_class[c, 1, 1] += int(np.logical_and(t, p).sum())
            per_class[c, 1, 0] += int(np.logical_and(t, ~p).sum())
            per_class[c, 0, 1] += int(np.logical_and(~t, p).sum())
            per_class[c, 0, 0] += int(np.logical_and(~t, ~p).sum())
        idx = gt.astype(np.int64) * NUM_CLASSES + class_map.astype(np.int64)
        four += np.bincount(idx.ravel(), minlength=NUM_CLASSES ** 2).reshape(
            NUM_CLASSES, NUM_CLASSES)
        overlap += int((binary.sum(axis=0) > 1).sum())
        total += binary.shape[1] * binary.shape[2]

    del model
    torch.cuda.empty_cache()
    return {"arm": arm, "per_class": per_class, "four": four,
            "overlap": overlap / max(total, 1)}


def fig_confusion(args, device: str) -> None:
    arms = args.arms or ["none"]
    results = [r for r in (confusion_for(a, device, args.limit) for a in arms) if r]
    if not results:
        print("  no checkpoints found for confusion")
        return

    for res in results:
        arm = res["arm"]

        # Faithful per-class 2x2, row-normalised (recall view)
        fig, axes = plt.subplots(1, 3, figsize=(11, 3.6))
        for c, ax in enumerate(axes):
            cm = res["per_class"][c].astype(float)
            norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
            ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
            for i in range(2):
                for j in range(2):
                    ax.text(j, i, f"{norm[i,j]:.3f}\n{int(cm[i,j]):,}",
                            ha="center", va="center", fontsize=8,
                            color="white" if norm[i, j] > 0.5 else "black")
            tp, fn = cm[1, 1], cm[1, 0]
            fp = cm[0, 1]
            iou = tp / max(tp + fp + fn, 1)
            ax.set_title(f"{CLASS_NAMES[c+1]}\nIoU {iou:.4f}", fontsize=10)
            ax.set_xticks([0, 1]); ax.set_xticklabels(["pred neg", "pred pos"], fontsize=8)
            ax.set_yticks([0, 1]); ax.set_yticklabels(["true neg", "true pos"], fontsize=8)
        fig.suptitle(f"Per-class confusion (multilabel, logit>0) \u2014 arm '{arm}'"
                     f"   |   multi-assigned pixels: {res['overlap']*100:.2f}%",
                     fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 0.9))
        out = FIG_DIR / f"fig_confusion_perclass_{arm}.png"
        out.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")

        # Derived 4-class matrix
        cm = res["four"].astype(float)
        norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)
        fig, ax = plt.subplots(figsize=(5.6, 5))
        ax.imshow(norm, cmap="Blues", vmin=0, vmax=1)
        for i in range(NUM_CLASSES):
            for j in range(NUM_CLASSES):
                ax.text(j, i, f"{norm[i,j]:.3f}", ha="center", va="center",
                        fontsize=9, color="white" if norm[i, j] > 0.5 else "black")
        ax.set_xticks(range(NUM_CLASSES)); ax.set_xticklabels(CLASS_NAMES, rotation=30, fontsize=8)
        ax.set_yticks(range(NUM_CLASSES)); ax.set_yticklabels(CLASS_NAMES, fontsize=8)
        ax.set_xlabel("predicted"); ax.set_ylabel("ground truth")
        ax.set_title(f"Derived 4-class confusion, row-normalised \u2014 '{arm}'\n"
                     "(argmax view; head is multilabel, so this is illustrative)",
                     fontsize=10)
        fig.tight_layout()
        out = FIG_DIR / f"fig_confusion_4class_{arm}.png"
        fig.savefig(out, dpi=150, bbox_inches="tight")
        plt.close(fig)
        print(f"wrote {out}")


def fig_failures(args, device: str) -> None:
    path = checkpoint_path(args.arm)
    if path is None:
        print(f"  no checkpoint for {args.arm}")
        return
    model = load_model(path, device)
    ids = val_frame_ids(args.limit)

    scored = []
    for frame_id in tqdm(ids, desc="scoring"):
        rgb, gt = load_frame(frame_id)
        binary, class_map = predict(model, rgb, device)
        t = (gt == 2)
        p = binary[1].astype(bool)
        union = np.logical_or(t, p).sum()
        if union == 0:
            continue
        iou = np.logical_and(t, p).sum() / union
        scored.append((iou, frame_id))
    scored.sort()

    worst = scored[: args.n]
    best = scored[-args.n:][::-1]
    del model
    torch.cuda.empty_cache()

    model = load_model(path, device)
    rows = []
    for label, group in (("worst", worst), ("best", best)):
        inputs, gts, preds = [], [], []
        for iou, frame_id in group:
            rgb, gt = load_frame(frame_id)
            _, class_map = predict(model, rgb, device)
            inputs.append(rgb)
            gts.append(overlay(rgb, gt))
            preds.append(overlay(rgb, class_map))
        rows += [(f"{label}\ninput", inputs),
                 (f"{label}\nGT", gts),
                 (f"{label}\npred", preds)]
    labels = [f"IoU {i:.2f}" for i, _ in worst]
    grid(rows, f"Best and worst centerline predictions \u2014 arm '{args.arm}'",
         FIG_DIR / f"fig_failures_{args.arm}.png", col_labels=labels)


def fig_bars(args, device: str) -> None:
    import csv
    csv_path = Path("results/ablation_summary.csv")
    if not csv_path.is_file():
        print("  run summarize_runs.py --csv results/ablation_summary.csv first")
        return
    with csv_path.open() as handle:
        rows = list(csv.DictReader(handle))

    rows.sort(key=lambda r: ARM_ORDER.index(r["arm"]) if r["arm"] in ARM_ORDER else 99)
    names = [f"{r['arm']}\n({r['pool']})" for r in rows]
    values = [float(r["best_centerline"]) for r in rows]
    baseline = next((float(r["best_centerline"])
                     for r in rows if r["arm"] == "none" and r["pool"] == "max"), None)

    fig, ax = plt.subplots(figsize=(1.1 * len(rows) + 2, 4))
    bars = ax.bar(names, values, color="#4C72B0")
    if baseline is not None:
        ax.axhline(baseline, color="#C44E52", linestyle="--", linewidth=1.2,
                   label=f"baseline (none/max) = {baseline:.4f}")
        ax.legend(fontsize=8)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value + 0.004,
                f"{value:.4f}", ha="center", fontsize=8)
    lo, hi = min(values), max(values)
    pad = max(0.02, (hi - lo) * 1.5)
    ax.set_ylim(max(0, lo - pad), hi + pad)
    ax.set_ylabel("best centerline IoU (sim validation)")
    ax.set_title("Centerline IoU by augmentation arm\n"
                 "single seed per arm \u2014 spread is within run-to-run noise",
                 fontsize=11)
    fig.tight_layout()
    out = FIG_DIR / "fig_centerline_iou_bars.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


# --------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("what", choices=["all", "headline", "arms", "pooling",
                                         "augment", "confusion", "failures", "bars"])
    parser.add_argument("--n", type=int, default=6, help="frames per figure")
    parser.add_argument("--limit", type=int, default=200,
                        help="validation frames for confusion/failures")
    parser.add_argument("--arm", default="none", help="arm for the failures figure")
    parser.add_argument("--arms", nargs="*", default=None,
                        help="arms for the confusion figure")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"device: {device}\n")

    jobs = {
        "headline": fig_headline, "arms": fig_arms, "pooling": fig_pooling,
        "augment": fig_augment, "confusion": fig_confusion,
        "failures": fig_failures, "bars": fig_bars,
    }
    todo = list(jobs) if args.what == "all" else [args.what]
    for name in todo:
        print(f"--- {name} ---")
        try:
            jobs[name](args, device)
        except Exception as exc:  # keep going; one bad figure should not stop the rest
            print(f"  FAILED {name}: {exc}")
    print(f"\nfigures in {FIG_DIR.resolve()}")


if __name__ == "__main__":
    main()
