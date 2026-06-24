"""Create predicted segmentation masks for the paper trajectories.

All reproduction parameters live in ``scripts/config.json``. This script loads
that config, runs the segmentation checkpoint on trajectory RGB frames, and
caches one ``[3, H, W]`` probability tensor per frame.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from training.model import UNetResNet50


from pipeline_config import load_config, resolve_path

CHANNEL_NAMES = ["hold_short", "centerlines", "pavement"]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None,
                        help="Pipeline config (default: scripts/config.json).")
    parser.add_argument("--device", help="Override predicted_segmentation.device.")
    parser.add_argument("--batch-size", type=int, help="Override predicted_segmentation.batch_size.")
    return parser.parse_args()


def load_settings(args: argparse.Namespace) -> dict:
    config = load_config(args.config)["predicted_segmentation"]

    return {
        "root_dir": resolve_path(config["root_dir"]),
        "checkpoint": resolve_path(config["checkpoint"]),
        "output_subdir": config["output_subdir"],
        "device": args.device or config["device"],
        "batch_size": args.batch_size or int(config["batch_size"]),
    }


def trajectory_dirs(root: Path) -> list[Path]:
    if (root / "rgb").is_dir():
        return [root]
    return sorted(path for path in root.glob("trajectory_*") if (path / "rgb").is_dir())


def load_model(checkpoint: Path, device: str) -> torch.nn.Module:
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)

    model = UNetResNet50(num_classes=3, pretrained=False)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model


def load_rgb(path: Path) -> np.ndarray:
    bgr = cv2.imread(str(path))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    return rgb.transpose(2, 0, 1).astype(np.float32) / 255.0


def predict_sequence(
    model: torch.nn.Module,
    trajectory: Path,
    output_subdir: str,
    device: str,
    batch_size: int,
    settings: dict,
) -> None:
    rgb_paths = sorted((trajectory / "rgb").glob("*.png"))
    output_dir = trajectory / output_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    if any(output_dir.glob("*.pt")):
        print(f"skip {trajectory.name}: {output_subdir}/ already exists")
        return

    print(f"{trajectory.name}: {len(rgb_paths)} frames -> {output_subdir}/")
    _, height, width = load_rgb(rgb_paths[0]).shape

    for start in range(0, len(rgb_paths), batch_size):
        batch_paths = rgb_paths[start : start + batch_size]
        batch = torch.from_numpy(np.stack([load_rgb(path) for path in batch_paths])).to(device)

        with torch.no_grad():
            logits = model(batch)
            probabilities = torch.sigmoid(logits).cpu()

        for index, rgb_path in enumerate(batch_paths):
            torch.save(probabilities[index].clone(), output_dir / f"{rgb_path.stem}.pt")

    metadata = {
        "checkpoint": str(settings["checkpoint"].resolve()),
        "model_class": "UNetResNet50",
        "input_h": height,
        "input_w": width,
        "output_channels": len(CHANNEL_NAMES),
        "channel_names": CHANNEL_NAMES,
        "output_format": "sigmoid_probs",
        "preprocessing": "cv2 BGR -> RGB, /255.0, no ImageNet norm",
        "root_dir": str(settings["root_dir"].resolve()),
        "rgb_dir": str((trajectory / "rgb").resolve()),
        "num_frames": len(rgb_paths),
    }
    with (output_dir / "metadata.json").open("w", encoding="utf-8") as handle:
        json.dump(metadata, handle, indent=2)


def main() -> None:
    args = parse_args()
    settings = load_settings(args)
    trajectories = trajectory_dirs(settings["root_dir"])
    if not trajectories:
        raise RuntimeError(f"No trajectories found under {settings['root_dir']}")

    torch.backends.cudnn.benchmark = True

    print(f"config:     {args.config or 'scripts/config.json (default)'}")
    print(f"root:       {settings['root_dir']}")
    print(f"checkpoint: {settings['checkpoint']}")
    print(f"output:     {settings['output_subdir']}/")
    print(f"device:     {settings['device']}")
    print(f"sequences:  {len(trajectories)}")

    model = load_model(settings["checkpoint"], settings["device"])
    for trajectory in trajectories:
        predict_sequence(
            model=model,
            trajectory=trajectory,
            output_subdir=settings["output_subdir"],
            device=settings["device"],
            batch_size=settings["batch_size"],
            settings=settings,
        )


if __name__ == "__main__":
    main()
