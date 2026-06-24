"""Mask embedding models used by the UKF evaluation path."""

from __future__ import annotations

import numpy as np
from numpy.typing import NDArray


class PCAEmbedder:
    """Projects masks into the PCA space produced by ukf.train_pca."""

    def __init__(
        self,
        npz_path: str,
        k: int | None = None,
        downsample_factor: int | None = None,
        input_h: int = 1080,
        input_w: int = 1920,
    ) -> None:
        import torch
        import torch.nn.functional as F

        self._F = F
        self._torch = torch

        with np.load(npz_path) as data:
            mean = data["mean"].astype(np.float64)
            vt = data["Vt"].astype(np.float64)
            artifact_downsample = int(data["downsample_factor"]) if "downsample_factor" in data else 1
            artifact_pooling = _scalar_string(data["pooling"]) if "pooling" in data else "soft"
            artifact_num_classes = int(data["num_classes"]) if "num_classes" in data else None

        if k is None:
            k = vt.shape[0]
        if k > vt.shape[0]:
            raise ValueError(f"Requested k={k}, but PCA artifact only has {vt.shape[0]} components")

        self._mean = mean
        self._Vt_k = vt[:k]
        self._k = int(k)
        self._downsample_factor = int(
            artifact_downsample if downsample_factor is None else downsample_factor
        )
        if self._downsample_factor < 1:
            raise ValueError(f"downsample_factor must be >= 1, got {self._downsample_factor}")
        self._pooling = artifact_pooling
        if self._pooling not in ("soft", "max"):
            raise ValueError(f"Unknown PCA pooling mode: {self._pooling!r}")

        expected_h = input_h // self._downsample_factor
        expected_w = input_w // self._downsample_factor
        spatial_dim = expected_h * expected_w
        flat_dim = len(self._mean)
        if flat_dim % spatial_dim != 0:
            raise ValueError(
                f"PCA dimension mismatch: input {input_h}x{input_w} with "
                f"downsample_factor={self._downsample_factor} gives spatial "
                f"dimension {spatial_dim}, but PCA mean length is {flat_dim}."
            )
        inferred_classes = flat_dim // spatial_dim
        if artifact_num_classes is not None and inferred_classes != artifact_num_classes:
            raise ValueError(
                f"PCA artifact num_classes={artifact_num_classes}, but dimensions imply "
                f"{inferred_classes} classes."
            )

    @property
    def output_dim(self) -> int:
        return self._k

    @property
    def downsample_factor(self) -> int:
        return self._downsample_factor

    def _downsample_and_flatten(self, mask: NDArray) -> NDArray:
        if self._downsample_factor <= 1:
            return mask.flatten().astype(np.float64)

        tensor = self._torch.from_numpy(mask).float().unsqueeze(0)
        if self._pooling == "soft":
            _, _, height, width = tensor.shape
            target_h = height // self._downsample_factor
            target_w = width // self._downsample_factor
            tensor = self._F.adaptive_avg_pool2d(tensor, (target_h, target_w))
        else:
            tensor = self._F.max_pool2d(
                tensor,
                kernel_size=self._downsample_factor,
                stride=self._downsample_factor,
            )
        return tensor.squeeze(0).numpy().flatten().astype(np.float64)

    def forward(self, mask: NDArray) -> NDArray:
        flat_mask = self._downsample_and_flatten(mask)
        return (flat_mask - self._mean) @ self._Vt_k.T

    def batch_forward(self, masks: list[NDArray]) -> list[NDArray]:
        flat_masks = np.stack([self._downsample_and_flatten(mask) for mask in masks])
        projected = (flat_masks - self._mean) @ self._Vt_k.T
        return [projected[i] for i in range(projected.shape[0])]


def _scalar_string(value: object) -> str:
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, bytes):
        return value.decode()
    return str(value)
