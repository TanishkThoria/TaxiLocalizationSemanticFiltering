"""Utilities shared by the paper UKF evaluation path."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

PREDICTED_CHANNEL_INDICES = [0, 1, 3]

PROJECTION_MATRIX = np.array([
    1, 0, 0, 0,
    0, 1.7777776, 0, 0,
    0, 0, -1, -1,
    0, 0, -0.016807914, 0,
], dtype=np.float64).reshape(4, 4)

ACF_MATRIX = np.array([
    1.0, -8.144959706690713e-10, -1.132996203523362e-06, 0.0,
    3.882729515680694e-07, 0.9396926164627075, 0.342020183801651, 0.0,
    1.0643894938766607e-06, -0.342020183801651, 0.9396926164627075, 0.0,
    -2.2898309230804443, -0.49197545647621155, 0.01788632571697235, 1.0,
], dtype=np.float64).reshape(4, 4)


def reduce_to_predicted_channels(mask):
    """Slice [..., 5, H, W] → [..., 3, H, W] keeping channels [0, 1, 3]."""
    return mask[..., PREDICTED_CHANNEL_INDICES, :, :]


def read_matrix_from_metadata(metadata, column_prefix: str, fallback_matrix: np.ndarray) -> np.ndarray:
    """Read a 4x4 matrix from metadata columns, falling back when absent."""
    columns = [f"{column_prefix}[{i}]" for i in range(16)]
    fallback = np.asarray(fallback_matrix, dtype=np.float64).reshape(4, 4)

    if not all(column in metadata.columns for column in columns):
        return fallback

    values = metadata[columns].to_numpy(dtype=np.float64, copy=True)
    valid_rows = np.isfinite(values).all(axis=1)
    if not valid_rows.any():
        return fallback

    return values[valid_rows.argmax()].reshape(4, 4)


def extract_camera_metadata(metadata) -> dict[str, np.ndarray]:
    """Return the ACF and projection matrices recorded with a trajectory."""
    return {
        "acf_matrix": read_matrix_from_metadata(
            metadata, "sim/graphics/view/acf_matrix", ACF_MATRIX
        ),
        "projection_matrix": read_matrix_from_metadata(
            metadata, "sim/graphics/view/projection_matrix_3d", PROJECTION_MATRIX
        ),
    }


def load_trajectory_data(metadata_path: str | Path, observation_path: str | Path):
    """Load metadata, cached masks, state arrays, and camera matrices."""
    import pandas as pd
    import torch

    metadata_path = Path(metadata_path)
    observation_path = Path(observation_path)
    metadata = pd.read_csv(metadata_path)
    velocities = metadata[[
        "sim/flightmodel/position/local_vx",
        "sim/flightmodel/position/local_vy",
        "sim/flightmodel/position/local_vz",
        "sim/flightmodel/position/P",
        "sim/flightmodel/position/Q",
        "sim/flightmodel/position/R",
    ]].to_numpy()

    fmt = "{:08d}.pt" if (observation_path / "00000000.pt").exists() else "{:04d}.pt"
    observations = [
        torch.load(observation_path / fmt.format(i), map_location="cpu", weights_only=True) > 0.5
        for i in range(len(velocities))
    ]

    time_steps = np.diff(metadata["sim/time/local_time_sec"].to_numpy())
    ground_truth = metadata[[
        "sim/flightmodel/position/local_x",
        "sim/flightmodel/position/local_y",
        "sim/flightmodel/position/local_z",
        "sim/flightmodel/position/psi",
    ]].to_numpy()
    phi_theta = metadata[[
        "sim/flightmodel/position/phi",
        "sim/flightmodel/position/theta",
    ]].to_numpy()
    camera_data = extract_camera_metadata(metadata)

    return (
        metadata,
        velocities,
        observations,
        time_steps,
        ground_truth,
        phi_theta,
        camera_data["acf_matrix"],
        camera_data["projection_matrix"],
    )


def view_matrix(
    local_x: float,
    local_y: float,
    local_z: float,
    phi: float,
    theta: float,
    psi: float,
    acf: np.ndarray,
) -> np.ndarray:
    """Build the world-to-camera matrix used by the semantic renderer."""
    phi_rad = np.radians(phi)
    theta_rad = np.radians(theta)
    psi_rad = np.radians(psi)

    ned_to_opengl = np.array([
        [0, 1, 0, 0],
        [0, 0, -1, 0],
        [-1, 0, 0, 0],
        [0, 0, 0, 1],
    ], dtype=np.float64)

    c_phi, s_phi = np.cos(phi_rad), np.sin(phi_rad)
    c_theta, s_theta = np.cos(theta_rad), np.sin(theta_rad)
    c_psi, s_psi = np.cos(psi_rad), np.sin(psi_rad)
    rot_x = np.array([[1, 0, 0], [0, c_phi, -s_phi], [0, s_phi, c_phi]])
    rot_y = np.array([[c_theta, 0, s_theta], [0, 1, 0], [-s_theta, 0, c_theta]])
    rot_z = np.array([[c_psi, -s_psi, 0], [s_psi, c_psi, 0], [0, 0, 1]])

    aircraft_to_ned = np.eye(4)
    aircraft_to_ned[:3, :3] = rot_z @ rot_y @ rot_x
    xplane_to_aircraft = np.array([
        [0, 0, -1, 0],
        [1, 0, 0, 0],
        [0, -1, 0, 0],
        [0, 0, 0, 1],
    ], dtype=np.float64)

    acf_matrix = np.asarray(acf, dtype=np.float64).reshape(4, 4)
    world_view = ned_to_opengl @ aircraft_to_ned @ xplane_to_aircraft @ acf_matrix
    translation = np.array([local_x, local_y, local_z, 0], dtype=np.float64)
    translation = acf_matrix[3, :] - world_view.T @ translation
    world_view[3, :3] = translation[:3]
    return world_view


def render_segmentation_batch(
    airport: Any,
    width: int,
    height: int,
    projection_matrices: list[np.ndarray],
    view_matrices: list[np.ndarray],
):
    """Render a batch of 5-channel semantic masks for sigma points."""
    import torch
    from data_generation.helpers import LINE_TYPE_CODES
    from data_generation.render_moderngl_xyz_batch import (
        render_lines_batch,
        render_pavement_batch,
        render_runway_batch,
    )

    centerline_codes = ["1"]
    hold_short_codes = ["54", "56"]
    other_codes = [
        code for code in LINE_TYPE_CODES
        if code not in centerline_codes + hold_short_codes
    ]

    mask_center = render_lines_batch(
        airport.line_records, centerline_codes, view_matrices, projection_matrices, width, height
    )
    mask_hold = render_lines_batch(
        airport.line_records, hold_short_codes, view_matrices, projection_matrices, width, height
    )
    mask_other = render_lines_batch(
        airport.line_records, other_codes, view_matrices, projection_matrices, width, height
    )
    mask_pavement = render_pavement_batch(
        airport.pavement_records, view_matrices, projection_matrices, width, height
    )
    mask_runway = render_runway_batch(
        airport.runway_records, view_matrices, projection_matrices, width, height
    )

    mask_hold = np.stack(mask_hold, axis=0)
    mask_center = np.stack(mask_center, axis=0)
    mask_other = np.stack(mask_other, axis=0)
    mask_pavement = np.stack(mask_pavement, axis=0)
    mask_runway = np.stack(mask_runway, axis=0)

    mask_pavement_runway = mask_pavement | mask_runway
    mask_background = np.ones((len(view_matrices), height, width), dtype=bool)

    mask_background = (
        mask_background
        & ~mask_pavement_runway
        & ~mask_other
        & ~mask_center
        & ~mask_hold
    )
    mask_pavement_runway = mask_pavement_runway & ~mask_other & ~mask_center & ~mask_hold
    mask_other = mask_other & ~mask_center & ~mask_hold
    mask_center = mask_center & ~mask_hold

    masks = np.stack([
        mask_hold,
        mask_center,
        mask_other,
        mask_pavement_runway,
        mask_background,
    ], axis=1)
    return torch.from_numpy(masks)


def rotate_track_covariance_to_world(track_diag: list[float] | np.ndarray, heading_rad: float) -> np.ndarray:
    """Rotate [cross-track variance, along-track variance] into world x/z."""
    c, s = np.cos(heading_rad), np.sin(heading_rad)
    rotation_world_to_track = np.array([[c, s], [-s, c]], dtype=np.float64)
    return rotation_world_to_track.T @ np.diag(track_diag) @ rotation_world_to_track


def compute_log_likelihood(
    estimate_x: float,
    estimate_z: float,
    cov_xx: float,
    cov_xz: float,
    cov_zz: float,
    gt_x: float,
    gt_z: float,
) -> float:
    """Log PDF of the ground-truth x/z position under the UKF posterior."""
    cov = np.array([[cov_xx, cov_xz], [cov_xz, cov_zz]], dtype=np.float64)
    sign, logdet = np.linalg.slogdet(cov)
    if sign <= 0:
        return float("nan")
    delta = np.array([gt_x - estimate_x, gt_z - estimate_z], dtype=np.float64)
    mahal_sq = delta @ np.linalg.solve(cov, delta)
    return float(-0.5 * (mahal_sq + logdet) - np.log(2 * np.pi))


def validate_pca_artifact(
    artifact_path: str | Path,
    *,
    k: int,
    downsample_factor: int,
    pooling: str,
    num_classes: int = 3,
) -> None:
    """Fail clearly when the selected PCA artifact does not match the config."""
    artifact_path = Path(artifact_path)
    required = {"mean", "Vt", "downsample_factor", "num_classes", "pooling", "model_type"}
    if not artifact_path.is_file():
        raise FileNotFoundError(f"Missing PCA artifact: {artifact_path}")

    with np.load(artifact_path) as artifact:
        missing = sorted(required - set(artifact.files))
        if missing:
            raise ValueError(f"PCA artifact is missing required key(s): {missing}")
        components = int(artifact["Vt"].shape[0])
        artifact_ds = int(artifact["downsample_factor"])
        artifact_classes = int(artifact["num_classes"])
        artifact_pooling = str(artifact["pooling"].item())

    if k > components:
        raise ValueError(f"PCA artifact has {components} components, but k={k} was requested")
    if artifact_ds != downsample_factor:
        raise ValueError(
            f"PCA artifact downsample_factor={artifact_ds}, "
            f"but downsample_factor={downsample_factor} was requested"
        )
    if artifact_pooling != pooling:
        raise ValueError(
            f"PCA artifact pooling={artifact_pooling!r}, but pooling={pooling!r} was requested"
        )
    if artifact_classes != num_classes:
        raise ValueError(f"PCA artifact num_classes={artifact_classes}, expected {num_classes}")


def write_json(path: str | Path, data: dict[str, Any]) -> None:
    """Write a JSON file with stable indentation."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(data, handle, indent=2)
        handle.write("\n")


def plot_eigenvalue_histogram(eigenvalues: list[float], output_path: str | Path) -> None:
    """Save a histogram of UKF covariance eigenvalues collected during updates."""
    import matplotlib.pyplot as plt

    output_path = Path(output_path)
    eigvals = np.array(eigenvalues)
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.hist(eigvals, bins=50, edgecolor="black")
    ax.set_xlabel("Eigenvalue")
    ax.set_ylabel("Count")
    ax.set_title(f"Sigma matrix eigenvalues ({len(eigvals)} total)")
    ax.axvline(0, color="red", linestyle="--", linewidth=1, label="zero")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path)
    plt.close(fig)


def trajectory_seed(trajectory_dir: str | Path) -> int:
    """Extract the numeric suffix from a trajectory directory name."""
    suffix = Path(trajectory_dir).name.split("_")[-1].lstrip("0")
    return int(suffix or "0")


def list_trajectory_dirs(data_dir: str | Path) -> list[Path]:
    """Sorted trajectory directories that contain metadata.csv."""
    data_dir = Path(data_dir)
    return sorted(
        path for path in data_dir.glob("trajectory_*")
        if path.is_dir() and (path / "metadata.csv").is_file()
    )
