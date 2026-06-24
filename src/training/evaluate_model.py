#!/usr/bin/env python3
"""
Standalone evaluation script for the trained DINO-based segmentation model.
Loads a checkpoint, runs inference on the held-out test set (1000 images),
and reports class-specific and overall IoU without Weights & Biases.

KEY DESIGN NOTE
---------------
The model outputs `num_classes` channels (default 3), which correspond to the
*non-background* classes.  During training the loss and IoU are computed
per-channel in a **binary / multilabel** fashion:

    output channel i  ↔  mask one-hot channel i+1   (i.e. background is skipped)

This evaluation script mirrors that logic exactly:
  • Per-class IoU is computed as binary IoU for each channel pair.
  • "Overall IoU" is the macro-average of those per-class IoUs
    (mean over classes, same spirit as the wandb best_val_iou_avg).

Run from repo root::

    PYTHONPATH=src python -m training.evaluate_model
    PYTHONPATH=src python -m training.evaluate_model --checkpoint path/to/model.pth --data-prefix path/to/static_dataset
"""

import argparse
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from pipeline_config import load_config
from training.model import (
    SPLIT_SEED,
    TaxiwayDataset,
    UNetResNet50,
    get_output_class_name,
    get_pre_split_dataset_paths,
    resolve_data_prefix,
)

# Output channel i corresponds to mask one-hot channel i+1 (background is mask channel 0).


def get_test_set_paths(data_prefix):
    """Return validation frame IDs from a pre-split dataset layout."""
    _, _, val_prefix, val_ids = get_pre_split_dataset_paths(data_prefix)
    return val_prefix, val_ids


def run_evaluation(
    checkpoint_path: str,
    data_prefix: str,
    batch_size: int = 8,
    device: str = None,
    seed: int = SPLIT_SEED,
    binary_threshold: float = 0.0,
):
    """
    Evaluate the model using per-channel binary IoU (matching training).

    The model outputs raw logits of shape (B, num_classes, H, W).
    For each output channel i we threshold (logit > binary_threshold) and
    compare against the corresponding mask one-hot channel i+1.

    Parameters
    ----------
    binary_threshold : float
        Logit threshold for the binary prediction.  Training used
        BinaryJaccardIndex which defaults to threshold=0.5 on *probabilities*,
        which is equivalent to threshold=0.0 on raw logits (sigmoid(0)=0.5).
    """
    if device is None:
        device = "cuda" if torch.cuda.is_available() else "cpu"

    state = torch.load(checkpoint_path, map_location="cpu")
    num_classes = int(state["segmentation_head.0.weight"].shape[0])

    val_prefix, test_paths = get_test_set_paths(data_prefix)
    test_dataset = TaxiwayDataset(val_prefix, test_paths, augmentation=None, preprocessing=None)
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
    )

    model = UNetResNet50(num_classes=num_classes, pretrained=False)
    model.load_state_dict(state, strict=True)
    model.to(device)
    model.eval()

    # Accumulate per-class binary intersection and union
    class_intersection = np.zeros(num_classes)
    class_union = np.zeros(num_classes)

    with torch.no_grad():
        for images, masks in tqdm(test_loader, desc="Evaluating"):
            images = images.to(device)
            masks = masks.to(device)  # (B, 4, H, W) one-hot from dataset

            outputs = model(images)   # (B, num_classes, H, W) raw logits

            # Binary prediction per channel: logit > threshold
            preds_binary = (outputs > binary_threshold).float()  # (B, num_classes, H, W)

            preds_np = preds_binary.cpu().numpy()
            masks_np = masks.cpu().numpy()

            for c in range(num_classes):
                # Output channel c corresponds to mask one-hot channel c+1
                pred_c = preds_np[:, c, :, :]       # (B, H, W)
                target_c = masks_np[:, c + 1, :, :]  # (B, H, W), skip background

                class_intersection[c] += np.logical_and(pred_c > 0.5, target_c > 0.5).sum()
                class_union[c] += np.logical_or(pred_c > 0.5, target_c > 0.5).sum()

    # Per-class binary IoU
    iou_per_class = np.full(num_classes, np.nan)
    for c in range(num_classes):
        if class_union[c] > 0:
            iou_per_class[c] = class_intersection[c] / class_union[c]

    # Overall = macro-average (matches wandb's mean-of-per-class approach)
    valid_ious = iou_per_class[~np.isnan(iou_per_class)]
    overall_iou = np.mean(valid_ious) if len(valid_ious) > 0 else np.nan

    return iou_per_class, overall_iou, num_classes


def print_results(iou_per_class: np.ndarray, overall_iou: float, num_classes: int):
    """Print a formatted table of class-specific and overall IoU."""
    width_ch = 10
    width_desc = max(len(get_output_class_name(c)) for c in range(num_classes))
    width_iou = 8

    def row(ch_label: str, desc: str, iou_val) -> str:
        if isinstance(iou_val, str):
            iou_str = iou_val
        elif np.isnan(iou_val):
            iou_str = "  N/A"
        else:
            iou_str = f"{iou_val:.4f}"
        return f"  {ch_label:<{width_ch}}  {desc:<{width_desc}}  {iou_str:>{width_iou}}"

    total_w = width_ch + width_desc + width_iou + 6
    lines = [
        "",
        "  " + "=" * total_w,
        row("Output Ch", "Description", "IoU"),
        "  " + "-" * total_w,
    ]
    for c in range(num_classes):
        mask_ch = c + 1  # corresponding mask one-hot channel
        lines.append(
            row(f"{c} (mask {mask_ch})", get_output_class_name(c), iou_per_class[c])
        )
    lines.append("  " + "-" * total_w)
    lines.append(row("Mean", "(macro avg)", overall_iou))
    lines.append("  " + "=" * total_w)
    lines.append("")

    print("\n".join(lines))


def main():
    parser = argparse.ArgumentParser(description="Evaluate DINO segmentation model on test set.")
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Pipeline config supplying default paths (default: scripts/config.json)",
    )
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to model checkpoint (.pth; default: paths.segmentation_model_checkpoint)",
    )
    parser.add_argument(
        "--data-prefix",
        type=str,
        default=None,
        help="Dataset root with train/ and validation/ subdirs (default: paths.static_dataset)",
    )
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size for evaluation")
    parser.add_argument("--device", type=str, default=None, help="Device (cuda/cpu)")
    parser.add_argument(
        "--seed",
        type=int,
        default=SPLIT_SEED,
        help="Unused for pre-split datasets; kept for backward compatibility",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.0,
        help="Logit threshold for binary prediction (0.0 = sigmoid midpoint)",
    )
    args = parser.parse_args()

    paths = load_config(args.config)["paths"]
    checkpoint = args.checkpoint or paths["segmentation_model_checkpoint"]
    if not os.path.isfile(checkpoint):
        print(f"Checkpoint not found: {checkpoint}")
        sys.exit(1)
    args.checkpoint = checkpoint

    try:
        data_prefix = resolve_data_prefix(args.data_prefix or paths["static_dataset"])
    except FileNotFoundError as exc:
        print(exc, file=sys.stderr)
        sys.exit(1)

    _, _, _, val_ids = get_pre_split_dataset_paths(data_prefix)
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Data prefix: {data_prefix}")
    print(f"Test set   : {len(val_ids)} images (validation split)")
    print(f"Threshold  : {args.threshold} (on raw logits)")
    print()

    iou_per_class, overall_iou, num_classes = run_evaluation(
        checkpoint_path=args.checkpoint,
        data_prefix=data_prefix,
        batch_size=args.batch_size,
        device=args.device,
        seed=args.seed,
        binary_threshold=args.threshold,
    )
    print(f"Model num_classes (from checkpoint): {num_classes}")
    print_results(iou_per_class, overall_iou, num_classes)


if __name__ == "__main__":
    main()
