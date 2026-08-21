import argparse
import os
import random
import sys
import unittest
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
import torchmetrics
import wandb
from segmentation_models_pytorch.losses import DiceLoss
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from pipeline_config import load_config
from training.preprocess import AUGMENTATION_ARMS, build_augmentation, load_prepared_mask   # ADD

# Historical split constants (seed-42 shuffle used when creating static_dataset train/validation).
SPLIT_SEED = 42
SPLIT_PREFIX_LEN = 10000
SPLIT_TRAIN_SIZE = 9000

# Model output channels 0..2 map to these labels (mask one-hot channels 1..3; background is channel 0).
OUTPUT_CLASS_NAMES = (
    "Hold-short lines",
    "Taxiway centerlines",
    "Pavement",
)


def get_output_class_name(channel: int) -> str:
    """Return the human-readable label for a model output channel index."""
    if 0 <= channel < len(OUTPUT_CLASS_NAMES):
        return OUTPUT_CLASS_NAMES[channel]
    return f"Class {channel}"


def get_shuffled_split_paths(prefix_len=SPLIT_PREFIX_LEN, seed=SPLIT_SEED):
    """Return file id strings in the same shuffled order used to create static_dataset splits."""
    file_paths = [f"{i:08d}" for i in range(prefix_len)]
    rng = random.Random(seed)
    rng.shuffle(file_paths)
    return file_paths


def resolve_data_prefix(explicit=None):
    """Return dataset root containing ``train/`` and ``validation/`` subdirectories."""
    if explicit:
        return explicit
    raise FileNotFoundError(
        "No dataset root given. Pass --data-prefix, or --config with paths.static_dataset set."
    )


def _env_flag(name):
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes")


def _wandb_disabled():
    """Return True when W&B init/logging should be skipped."""
    if _env_flag("WANDB_DISABLED"):
        return True
    mode = os.environ.get("WANDB_MODE", "").strip().lower()
    return mode in ("disabled", "off")


'''
def list_split_frame_ids(split_dir):
    """Return sorted frame IDs from ``split_dir/rgb/*.png``."""
    rgb_dir = os.path.join(split_dir, "rgb")
    if not os.path.isdir(rgb_dir):
        raise FileNotFoundError(f"Missing rgb directory: {rgb_dir}")
    frame_ids = [name[:-4] for name in os.listdir(rgb_dir) if name.endswith(".png")]
    frame_ids.sort()
    return frame_ids
'''

def list_split_frame_ids(split_dir):
    """Return sorted frame IDs from ``split_dir/rgb/*.{jpg,png}``."""
    rgb_dir = os.path.join(split_dir, "rgb")
    if not os.path.isdir(rgb_dir):
        raise FileNotFoundError(f"Missing rgb directory: {rgb_dir}")
    frame_ids = [
        name[:-4] for name in os.listdir(rgb_dir)
        if name.endswith(".jpg") or name.endswith(".png")
    ]
    frame_ids.sort()
    return frame_ids

def get_pre_split_dataset_paths(dataset_root):
    """Return train/validation split directories and their frame IDs."""
    train_dir = os.path.join(dataset_root, "train")
    val_dir = os.path.join(dataset_root, "validation")
    train_ids = list_split_frame_ids(train_dir)
    val_ids = list_split_frame_ids(val_dir)
    return train_dir, train_ids, val_dir, val_ids


class TaxiwayDataset(torch.utils.data.Dataset):
    """Load taxiway RGB images and multi-class segmentation masks.

    Args:
        prefix: Root directory containing ``rgb/`` and ``segmentation/`` subdirs.
        paths: Frame IDs (e.g. ``"00001234"``) without file extensions.
        class_rgb_values: Unused legacy argument kept for API compatibility.
        augmentation: Optional albumentations transform applied to image and mask.
        preprocessing: Optional albumentations transform applied after augmentation.
    """

    ''' 
    def __init__(
        self,
        prefix,
        paths,
        class_rgb_values=None,
        augmentation=None,
        preprocessing=None,
    ):
        self.prefix = prefix
        self.paths = paths
        self.class_rgb_values = class_rgb_values
        self.augmentation = augmentation
        self.preprocessing = preprocessing

    def __getitem__(self, i):
        # Read images and masks
        image_path = os.path.join(self.prefix, "rgb", self.paths[i] + ".png")
        image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)
        image = torch.from_numpy(image.transpose((2, 0, 1)).astype(np.float32) / 255.0)
        mask_path = os.path.join(self.prefix, "segmentation", self.paths[i] + ".pt")

        # Only use channels 0, 1, 3 (2 & 4 are not used/populated)
        mask = torch.load(mask_path).long()[[0, 1, 3]]
        mask = torch.concatenate([torch.zeros(1, mask.shape[1], mask.shape[2]), mask], dim=0)
        mask = torch.argmax(mask, dim=0)  # (H, W) class indices 0..3
        mask = F.one_hot(mask, num_classes=4).permute(2, 0, 1).float()  # (C, H, W) one-hot, 4 classes

        # Apply augmentations and preprocessing
        if self.augmentation:
            sample = self.augmentation(image=image, mask=mask)
            image, mask = sample["image"], sample["mask"]
        if self.preprocessing:
            sample = self.preprocessing(image=image, mask=mask)
            image, mask = sample["image"], sample["mask"]

        return image, mask

    '''

    def __init__(
        self,
        prefix,
        paths,
        class_rgb_values=None,
        augmentation=None,
        preprocessing=None,
    ):
        self.prefix = prefix
        self.paths = paths
        self.class_rgb_values = class_rgb_values
        self.augmentation = augmentation
        self.preprocessing = preprocessing

    def __getitem__(self, i):
        # Prepared dataset: 224px JPEG + 224px uint8 mask PNG.
        # Crop, LANCZOS resize, JPEG q92 and mask pooling all happened offline
        # in prepare_seg_224.py, using the same transform as the goggle pipeline.
        image_path = os.path.join(self.prefix, "rgb", self.paths[i] + ".jpg")
        image = cv2.cvtColor(cv2.imread(image_path), cv2.COLOR_BGR2RGB)  # HWC uint8

        # Augment while still HWC uint8 -- this is what albumentations expects.
        if self.augmentation is not None:
            image = self.augmentation(image=image)["image"]

        image = torch.from_numpy(
            image.transpose((2, 0, 1)).astype(np.float32) / 255.0
        )

        # Mask is never augmented. Photometric transforms do not touch geometry,
        # so the label stays valid whatever happened to the image.
        mask_path = os.path.join(self.prefix, "segmentation", self.paths[i] + ".png")
        mask = load_prepared_mask(mask_path)  # (4, 224, 224) one-hot float

        return image, mask

    def __len__(self):
        return len(self.paths)


class Conv2dReLU(nn.Module):
    """Conv-BatchNorm-ReLU block used in the U-Net decoder."""

    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(
                in_channels, out_channels, kernel_size=kernel_size, padding=padding, bias=False
            ),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, x):
        return self.block(x)


class DecoderBlock(nn.Module):
    """Upsampling decoder block with a skip connection from the encoder."""

    def __init__(self, in_channels, out_channels):
        super().__init__()
        self.conv1 = Conv2dReLU(in_channels, out_channels)
        self.conv2 = Conv2dReLU(out_channels, out_channels)
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)

    def forward(self, x, skip):
        # Upsample
        x = self.up(x)

        # Resize skip connection to match the size of x
        if x.size() != skip.size():
            skip = F.interpolate(skip, size=x.shape[2:], mode="bilinear", align_corners=True)

        # Concatenate the skip connection (encoder output)
        x = torch.cat([x, skip], dim=1)

        # Apply convolutions
        x = self.conv1(x)
        x = self.conv2(x)
        return x


class UNetResNet50(nn.Module):
    """U-Net decoder on top of a DINO-pretrained ResNet-50 encoder.

    The segmentation head outputs raw logits for ``num_classes`` non-background
    classes. No sigmoid is applied because training uses multilabel Dice loss.
    """

    def __init__(self, num_classes=3, pretrained=True):
        super().__init__()
        _ = pretrained  # DINO weights are always loaded via torch.hub
        self.encoder = torch.hub.load("facebookresearch/dino:main", "dino_resnet50")

        # Encoder layers (for skip connections)
        self.encoder_layers = [
            nn.Sequential(
                self.encoder.conv1,
                self.encoder.bn1,
                self.encoder.relu,
                self.encoder.maxpool,
            ),  # (64, H/4, W/4)
            self.encoder.layer1,  # (256, H/4, W/4)
            self.encoder.layer2,  # (512, H/8, W/8)
            self.encoder.layer3,  # (1024, H/16, W/16)
            self.encoder.layer4,  # (2048, H/32, W/32)
        ]

        # Decoder (upsampling blocks)
        self.decoder4 = DecoderBlock(2048 + 1024, 512)  # Block for layer4 + layer3
        self.decoder3 = DecoderBlock(512 + 512, 256)  # Block for layer3 + layer2
        self.decoder2 = DecoderBlock(256 + 256, 128)  # Block for layer2 + layer1
        self.decoder1 = DecoderBlock(128 + 64, 64)  # Block for layer1 + conv1

        # Final segmentation head (raw logits; multilabel Dice loss, no sigmoid)
        self.segmentation_head = nn.Sequential(
            nn.Conv2d(64, num_classes, kernel_size=3, padding=1),
        )

    def forward(self, x):
        # Save original input size for final upsampling
        original_size = x.shape[2:]  # (H, W)

        # Encoder forward pass
        x0 = self.encoder_layers[0](x)  # Initial convolution block (conv1)
        x1 = self.encoder_layers[1](x0)  # Skip connection 1 (layer1)
        x2 = self.encoder_layers[2](x1)  # Skip connection 2 (layer2)
        x3 = self.encoder_layers[3](x2)  # Skip connection 3 (layer3)
        x4 = self.encoder_layers[4](x3)  # Skip connection 4 (layer4)

        # Decoder forward pass
        x = self.decoder4(x4, x3)  # Decoder for layer4 + skip3
        x = self.decoder3(x, x2)  # Decoder for layer3 + skip2
        x = self.decoder2(x, x1)  # Decoder for layer2 + skip1
        x = self.decoder1(x, x0)  # Decoder for layer1 + initial conv1 output

        # Upsample the final output to match the input size dynamically
        x = F.interpolate(x, size=original_size, mode="bilinear", align_corners=True)

        # Final segmentation output
        x = self.segmentation_head(x)
        return x


def _compute_class_weights(masks_indices, use_class_weighted_loss):
    """Compute per-class loss weights for the 3 non-background classes.

    When use_class_weighted_loss is True, uses inverse-frequency weighting
    with smoothing so that rare classes (hold-short lines, centerlines)
    get higher weight than dominant classes (pavement).

    Returns (weight_0, weight_1, weight_2) as floats on the same device.
    """
    if not use_class_weighted_loss:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0

    # Weights for the 3 classes of interest only (skip index 0 = background)
    pixel_counts = torch.bincount(masks_indices.view(-1), minlength=4)
    counts = pixel_counts[1:].float()  # shape (3,) — non-background only
    total_interest = counts.sum()

    if total_interest == 0:
        return 1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0

    # Inverse-frequency weights for non-background classes (indices 1, 2, 3)
    smooth = 1.0
    inv_freq = 1.0 / (counts + smooth)
    weights = inv_freq / inv_freq.sum()  # normalize to sum to 1
    return weights[0], weights[1], weights[2]


def train_one_epoch(
    model, dataloader, optimizer, loss_fn, iou_metric, device, use_class_weighted_loss=False
):
    """Run one training epoch; return mean loss and per-class train IoU.

    IoU: reset → update() each batch → compute() (same pattern as validate_one_epoch).
    """
    model.train()
    running_loss = 0.0

    for metric in iou_metric:
        metric.reset()

    for images, masks in tqdm(dataloader):
        images, masks = images.to(device), masks.to(device)

        # Forward pass: outputs (B, C, H, W)
        outputs = model(images)

        # masks is already (B, C, H, W) one-hot from dataset
        masks_indices = torch.argmax(masks, dim=1)  # (B, H, W) for metrics

        weight_class_0, weight_class_1, weight_class_2 = _compute_class_weights(
            masks_indices, use_class_weighted_loss
        )

        # Per-class loss for the 3 classes of interest (channels 1,2,3); weight by pixel counts
        loss_class_1 = loss_fn(outputs[:, 0:1, :, :], masks[:, 1:2, :, :])
        loss_class_2 = loss_fn(outputs[:, 1:2, :, :], masks[:, 2:3, :, :])
        loss_class_3 = loss_fn(outputs[:, 2:3, :, :], masks[:, 3:4, :, :])
        weights = torch.tensor(
            [weight_class_0, weight_class_1, weight_class_2],
            device=loss_class_1.device,
            dtype=loss_class_1.dtype,
        )
        losses = torch.stack([loss_class_1, loss_class_2, loss_class_3])
        loss = torch.dot(weights, losses)

        # Zero gradients, backpropagation, and optimization
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Accumulate loss; IoU: update once per batch; compute() = Jaccard over *all* batches in epoch so far
        running_loss += loss.item()
        for i in range(outputs.shape[1]):
            iou_metric[i].update(outputs[:, i : i + 1], masks[:, i + 1 : i + 2])

        if wandb.run is not None:
            wandb.log({"batch_train_loss": loss.item()})

    epoch_train_iou = [metric.compute().item() for metric in iou_metric]
    return running_loss / len(dataloader), epoch_train_iou


color_palette = [
    [0, 0, 0],  # Class 0: Black (Background)
    [255, 0, 0],  # Class 1: Red
    [0, 255, 0],  # Class 2: Green
    [0, 0, 255],  # Class 3: Blue
    [255, 255, 0],  # Class 4: Yellow
]


def map_class_indices_to_colors(mask, color_palette):
    """Map class indices to RGB colors for visualization."""
    h, w = mask.shape
    color_mask = np.zeros((h, w, 3), dtype=np.uint8)  # Create an empty RGB mask
    for class_idx, color in enumerate(color_palette):
        color_mask[mask == class_idx] = color  # Assign color to each class index
    return color_mask


def visualize_segmentation(images, masks_gt, outputs, epoch, step):
    """Log one batch element's segmentation prediction to Weights & Biases."""
    # Ensure correct device and detach tensors
    images = images.cpu().detach()
    masks_gt = masks_gt.cpu().detach()
    if masks_gt.dim() == 4:
        masks_gt = masks_gt.squeeze(1)
    masks_gt = masks_gt.long()
    outputs = outputs.cpu().detach()

    # Get predicted masks
    preds = torch.argmax(outputs, dim=1).long()  # Shape: (B, H, W)

    # Select the first image in the batch for visualization
    idx = 0
    if images.shape[0] > idx:  # Check if batch size allows index 0
        # Convert image to HWC format and scale to 0-255
        img_np = images[idx].numpy().transpose(1, 2, 0)  # Convert to HWC
        img_np = np.clip(img_np * 255, 0, 255).astype(np.uint8)  # Rescale to 0-255

        # Convert masks to numpy arrays
        mask_gt_np = masks_gt[idx].numpy().astype(np.uint8)  # Ground truth mask
        pred_np = preds[idx].numpy().astype(np.uint8)  # Predicted mask

        # Map class indices to colors
        mask_gt_colored = map_class_indices_to_colors(mask_gt_np, color_palette)
        pred_colored = map_class_indices_to_colors(pred_np, color_palette)

        # Save mask in files
        pred_colored_for_saving = map_class_indices_to_colors(pred_np, color_palette)
        # OpenCV expects BGR by default for color images; map_class_indices_to_colors creates RGB
        cv2.imwrite(
            "predicted_mask_colored.png",
            cv2.cvtColor(pred_colored_for_saving, cv2.COLOR_RGB2BGR),
        )

        if wandb.run is not None:
            # Create wandb.Image
            wandb_image = wandb.Image(
                img_np,
                masks={
                    "predictions": {"mask_data": pred_np},
                    "ground_truth": {"mask_data": mask_gt_np},
                },
            )

            # Log to W&B
            wandb.log(
                {
                    f"val/epoch_{epoch}_step_{step}_visualization": wandb_image,
                    f"val/epoch_{epoch}_step_{step}_gt_colored": wandb.Image(mask_gt_colored),
                    f"val/epoch_{epoch}_step_{step}_pred_colored": wandb.Image(pred_colored),
                }
            )
    else:
        print("Warning: Batch size is 0 or less, cannot visualize.")


def validate_one_epoch(
    model,
    dataloader,
    loss_fn,
    iou_metric,
    device,
    epoch,
    use_class_weighted_loss=False,
    visualize=False,
    num_visualizations=2,
):
    """Run validation for one epoch; return mean loss and per-class val IoU.

    IoU: reset → update() each batch → compute() at end (same pattern as train_one_epoch).
    """
    model.eval()
    val_loss = 0.0

    for metric in iou_metric:
        metric.reset()

    with torch.no_grad():
        for batch_idx, (images, masks) in enumerate(tqdm(dataloader)):
            images, masks = images.to(device), masks.to(device)

            # Forward pass
            outputs = model(images)

            # masks is already (B, C, H, W) one-hot from dataset
            masks_indices = torch.argmax(masks, dim=1)  # (B, H, W) for metrics

            weight_class_0, weight_class_1, weight_class_2 = _compute_class_weights(
                masks_indices, use_class_weighted_loss
            )

            # Per-class loss for the 3 classes of interest (channels 1,2,3); weight by pixel counts
            loss_class_1 = loss_fn(outputs[:, 0:1, :, :], masks[:, 1:2, :, :])
            loss_class_2 = loss_fn(outputs[:, 1:2, :, :], masks[:, 2:3, :, :])
            loss_class_3 = loss_fn(outputs[:, 2:3, :, :], masks[:, 3:4, :, :])
            weights = torch.tensor(
                [weight_class_0, weight_class_1, weight_class_2],
                device=loss_class_1.device,
                dtype=loss_class_1.dtype,
            )
            losses = torch.stack([loss_class_1, loss_class_2, loss_class_3])
            loss = torch.dot(weights, losses)

            val_loss += loss.item()

            # Accumulate loss; IoU: update once per batch; compute() = Jaccard over *all* batches in epoch so far
            for i in range(outputs.shape[1]):
                iou_metric[i].update(outputs[:, i : i + 1], masks[:, i + 1 : i + 2])

            if visualize and batch_idx < num_visualizations:
                visualize_segmentation(images, masks_indices, outputs, epoch, batch_idx)

    epoch_val_iou = [metric.compute().item() for metric in iou_metric]
    return val_loss / len(dataloader), epoch_val_iou


class UnitTestShape(unittest.TestCase):
    """Smoke test that the model produces the expected output tensor shape."""

    def test_output_shape_original_example(self):
        params = {
            "batch_size": 1,
            "num_classes": 2,
            "height": 480,
            "width": 640,
            "input_channels": 3,
        }
        expected_shape = (
            params["batch_size"],
            params["num_classes"],
            params["height"],
            params["width"],
        )
        try:
            model = UNetResNet50(num_classes=params["num_classes"], pretrained=False).eval()
        except Exception as e:
            self.fail(f"Model instantiation failed: {e}")

        input_tensor = torch.randn(
            params["batch_size"],
            params["input_channels"],
            params["height"],
            params["width"],
        )

        with torch.no_grad():
            try:
                output = model(input_tensor)
            except Exception as e:
                self.fail(f"Model forward pass failed: {e}")

        self.assertIsInstance(output, torch.Tensor)
        self.assertEqual(output.shape, expected_shape)



def run_training(
    data_prefix=None,
    *,
    checkpoint_dir=None,
    batch_size=4,
    epochs=50,
    quick_smoke=False,
    use_class_weighted_loss=True,
    aug_arm="none",        # ADD
    num_workers=8,         # ADD
):
    """Train the segmentation model with optional Weights & Biases logging.

    Quick smoke test (~few minutes, the default)::

        WANDB_DISABLED=1 python -m training.model

    Full training::

        python -m training.model --full-train

    Disable W&B (checkpoints still saved locally)::

        WANDB_DISABLED=1 python -m training.model --full-train
    """
    dataset_root = resolve_data_prefix(data_prefix)
    train_prefix, train_set, val_prefix, test_set = get_pre_split_dataset_paths(dataset_root)
    if quick_smoke:
        train_set = train_set[:24]  # small train subset
        test_set = test_set[:8]  # small val subset

    # W&B storage: log scalars only by default. Re-enable with env vars (see print below).
    config = {
        "epochs": int(epochs),
        # Default 4: batch 8 at full image size often OOMs on ~48G. Override: --batch-size 8
        "batch_size": int(batch_size),
        "learning_rate": 1e-4,
        "weight_decay": 1e-5,
        "num_classes": 3,
        # Default True; unweighted: --no-class-weighted-loss
        "use_class_weighted_loss": bool(use_class_weighted_loss),
        "aug_arm": aug_arm, # ADD
        "augmentation": AUGMENTATION_ARMS[aug_arm], # ADD
        "model_architecture": "UNetResNet50_DINO",
        "pretrained": True,
        "loss_components": "Dice (multilabel, per-channel)",
        "optimizer": "Adam",
        "device": "cuda" if torch.cuda.is_available() else "cpu",
        "dataset_root": dataset_root,
        "train_prefix": train_prefix,
        "validation_prefix": val_prefix,
        "train_set_size": len(train_set),
        "test_set_size": len(test_set),
        "quick_smoke": quick_smoke,
        "split_seed": SPLIT_SEED,
        "split_prefix_len": SPLIT_PREFIX_LEN,
        "split_train_size": SPLIT_TRAIN_SIZE,
        "wandb_log_media": _env_flag("WANDB_LOG_MEDIA"),
        "wandb_log_artifacts": _env_flag("WANDB_LOG_ARTIFACTS"),
    }

    # Set up Weights & Biases logging
    run = None
    if not _wandb_disabled():
        run = wandb.init(project="taxiway-segmentation", config=config)

    device = run.config.device if run is not None else config["device"]
    if str(device) == "cuda" and not torch.cuda.is_available():
        device = "cpu"
    epochs = int(run.config.epochs) if run is not None else int(config["epochs"])
    if quick_smoke:
        epochs = min(epochs, 2)

    '''
    train_dataset = TaxiwayDataset(train_prefix, train_set)
    valid_dataset = TaxiwayDataset(val_prefix, test_set)
    '''

    aug_kwargs = AUGMENTATION_ARMS[aug_arm]
    train_aug = build_augmentation(**aug_kwargs)

    train_dataset = TaxiwayDataset(train_prefix, train_set, augmentation=train_aug)
    valid_dataset = TaxiwayDataset(val_prefix, test_set, augmentation=None)

    print(f"augmentation arm '{aug_arm}': {aug_kwargs}")
    print("validation augmentation: None (held fixed across all arms)")

    # Get train and val data loaders (batch size from W&B config; capped for quick smoke runs)
    '''num_workers = 0 if quick_smoke else 1'''
    num_workers = 0 if quick_smoke else num_workers # ADD

    batch_size = int(run.config.batch_size) if run is not None else int(config["batch_size"])
    if quick_smoke:
        batch_size = min(batch_size, 2)

    train_loader = DataLoader(
        train_dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers
    )
    valid_loader = DataLoader(
        valid_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers
    )

    model = UNetResNet50(num_classes=3, pretrained=not quick_smoke)

    # Multilabel-style per-channel loss: works directly with one-hot (B, C, H, W), no class indices
    loss_fn = DiceLoss(mode="multilabel")
    model.to(device)

    # Separate metrics so train/val never share mutable state (safe if call order changes)
    train_iou_metrics = [
        torchmetrics.classification.BinaryJaccardIndex().to(device) for _ in range(3)
    ]
    val_iou_metrics = [
        torchmetrics.classification.BinaryJaccardIndex().to(device) for _ in range(3)
    ]

    optimizer = torch.optim.Adam(
        [dict(params=model.parameters(), lr=1e-4, weight_decay=1e-5)]
    )

    # Initialize saving
    best_val_iou_avg = 0.0
    best_val_iou_worstcase = 0.0
    save_dir = checkpoint_dir or "./model_checkpoints"
    os.makedirs(save_dir, exist_ok=True)

    if quick_smoke:
        print("Quick smoke run: tiny train/val sets, pretrained=False, no val visualization (--full-train for real training).")
    print(f"Starting training for {epochs} epochs...")
    if run is not None:
        print(f"W&B Run: {run.url}")  # Print the run URL for easy access
    print(f"Models will be saved in '{save_dir}'")
    if run is not None:
        use_class_weighted_loss = bool(run.config.get("use_class_weighted_loss", False))
    else:
        use_class_weighted_loss = bool(config.get("use_class_weighted_loss", False))
    print(
        f"Loss class weighting: "
        f"{'inverse-frequency (per batch)' if use_class_weighted_loss else 'equal (unweighted)'} "
        f"(--no-class-weighted-loss to disable)."
    )
    if run is not None and not run.config.get("wandb_log_media", False):
        print("W&B: media logging off (set WANDB_LOG_MEDIA=1 to log val images).")
    if run is not None and not run.config.get("wandb_log_artifacts", False):
        print("W&B: checkpoint upload off (set WANDB_LOG_ARTIFACTS=1 to run wandb.save on final .pth).")

    # Begin training epoch
    for epoch in range(1, epochs + 1):
        train_loss, train_iou = train_one_epoch(
            model,
            train_loader,
            optimizer,
            loss_fn,
            train_iou_metrics,
            device,
            use_class_weighted_loss=use_class_weighted_loss,
        )
        if run is not None:
            visualize = (not quick_smoke) and run.config.get("wandb_log_media", False)
        else:
            visualize = False
        val_loss, val_iou = validate_one_epoch(
            model,
            valid_loader,
            loss_fn,
            val_iou_metrics,
            device,
            epoch=epoch,
            use_class_weighted_loss=use_class_weighted_loss,
            visualize=visualize,
            num_visualizations=0 if quick_smoke else 3,
        )

        print(f"Epoch {epoch}: Train Loss = {train_loss:}, Train IoU = {train_iou:}")
        print(f"          Val Loss = {val_loss:.4f}, Val IoU = {val_iou}")

        # Intermittent saving (best model based on Val IoU)
        val_iou_avg = sum(val_iou) / len(val_iou)
        val_iou_worstcase = min(val_iou)
        if val_iou_avg > best_val_iou_avg:
            best_val_iou_avg = val_iou_avg
            save_path = os.path.join(save_dir, "best_model_avg.pth")
            torch.save(model.state_dict(), save_path)
            print(
                f"   -> Saved new best average model to {save_path} "
                f"(Val IoU: {best_val_iou_avg:.4f}, Worst Case: {val_iou_worstcase:.4f})"
            )
        elif val_iou_worstcase > best_val_iou_worstcase:
            best_val_iou_worstcase = val_iou_worstcase
            save_path = os.path.join(save_dir, "best_model_worstcase.pth")
            torch.save(model.state_dict(), save_path)
            print(
                f"   -> Saved new best worstcase model to {save_path} "
                f"(Val IoU: {best_val_iou_avg:.4f}, Worst Case: {best_val_iou_worstcase:.4f})"
            )

        if wandb.run is not None:
            wandb.log(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_iou": train_iou,
                    "val_loss": val_loss,
                    "val_iou": val_iou,
                    "best_val_iou_avg": best_val_iou_avg,
                    "best_val_iou_worstcase": best_val_iou_worstcase,
                }
            )

    # Final model saving (timestamped so successive runs do not overwrite)
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    final_save_path = os.path.join(save_dir, f"final_model_{timestamp}.pth")
    torch.save(model.state_dict(), final_save_path)
    print(f"\nTraining finished. Saved final model to {final_save_path}")
    if run is not None and run.config.get("wandb_log_artifacts", False):
        wandb.save(final_save_path)
    if run is not None:
        wandb.finish()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train the taxiway segmentation model.")
    parser.add_argument("--config", type=Path, default=None,
                        help="Pipeline config (default: scripts/config.json).")
    parser.add_argument("--data-prefix",
                        help="Dataset root with train/ and validation/ (default: paths.static_dataset).")
    parser.add_argument("--checkpoint-dir",
                        help="Where to save checkpoints (default: paths.repo_data_segmentation_model).")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--full-train", action="store_true",
                        help="Run full training (default is a quick smoke run).")
    parser.add_argument("--no-class-weighted-loss", dest="class_weighted_loss",
                        action="store_false", help="Use unweighted Dice loss.")
    parser.add_argument("--run-unit-tests", action="store_true")

    parser.add_argument("--aug-arm", default="none",
                        help="Key in preprocess.AUGMENTATION_ARMS.")
    parser.add_argument("--num-workers", type=int, default=8)

    return parser


def main() -> None:
    args = build_parser().parse_args()
    if args.run_unit_tests:
        unittest.main(argv=[sys.argv[0]])
        return

    paths = load_config(args.config)["paths"]
    run_training(
        data_prefix=args.data_prefix or paths["static_dataset"],
        checkpoint_dir=args.checkpoint_dir or paths["repo_data_segmentation_model"],
        batch_size=args.batch_size,
        epochs=args.epochs,
        quick_smoke=not args.full_train,
        use_class_weighted_loss=args.class_weighted_loss,
        aug_arm=args.aug_arm,           # ADD
        num_workers=args.num_workers,   # ADD
    )


if __name__ == "__main__":
    main()
