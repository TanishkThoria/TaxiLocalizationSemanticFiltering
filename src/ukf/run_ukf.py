"""Paper UKF evaluation with fixed heading and PCA mask embeddings."""

from __future__ import annotations

import argparse
import json
import pickle
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.distributions import MultivariateNormal
from tqdm import tqdm

from calibration.calibration_utils import (
    analyze_gaussian_filter_calibration,
    compute_calibration,
)
from pipeline_config import load_best_config, load_config, resolve_path, write_latest_run
from ukf.mask_embedder import PCAEmbedder
from ukf.ukf import FilterProblem, UnscentedKalmanFilter
from ukf.ukf_utils import (
    compute_log_likelihood,
    list_trajectory_dirs,
    load_trajectory_data,
    plot_eigenvalue_histogram,
    reduce_to_predicted_channels,
    render_segmentation_batch,
    rotate_track_covariance_to_world,
    trajectory_seed,
    validate_pca_artifact,
    view_matrix,
    write_json,
)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False

SAMPLING_COVARIANCE = [200.0, 200.0]
PROCESS_NOISE = [0.05, 0.05]
OBSERVATION_NOISE_SCALAR = 0.1
MASK_HEIGHT = 1080
MASK_WIDTH = 1920
UKF_LAMBDA = 2.0
PAPER_SAMPLING_COVARIANCE = [0.01, 100.0]


def load_airport(path: str | Path) -> Any:
    """Load the airport pickle, including the legacy helpers module alias."""
    import data_generation.helpers as helpers

    sys.modules.setdefault("helpers", helpers)
    with Path(path).open("rb") as handle:
        return pickle.load(handle)


class FixedHeadingUKFTracker:
    """UKF wrapper for a two-dimensional x/z state and rendered PCA observations."""

    def __init__(
        self,
        *,
        initial_position: np.ndarray,
        initial_covariance: np.ndarray,
        process_noise: list[float],
        observation_noise_scalar: float,
        mask_height: int,
        mask_width: int,
        airport: Any,
        acf_matrix: np.ndarray,
        projection_matrix: np.ndarray,
        embedder: PCAEmbedder,
        lambda_: float,
    ) -> None:
        self.mask_height = int(mask_height)
        self.mask_width = int(mask_width)
        self.airport = airport
        self.acf_matrix = np.asarray(acf_matrix, dtype=np.float64).reshape(4, 4)
        self.projection_matrix = np.asarray(projection_matrix, dtype=np.float64).reshape(4, 4)
        self.embedder = embedder
        self.ukf = UnscentedKalmanFilter(
            np.asarray(initial_position, dtype=np.float64),
            np.asarray(initial_covariance, dtype=np.float64),
            lambda_,
        )
        self.Sigma_s = np.diag(process_noise).astype(np.float64)
        self.Sigma_o = observation_noise_scalar * np.eye(self.embedder.output_dim)

    def update(
        self,
        *,
        action: list[float],
        observation_embedding: np.ndarray,
        phi: float,
        theta: float,
        psi: float,
        state_y: float,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Advance the filter one timestep using the embedded observed mask."""

        def transition(state: np.ndarray, action_: list[float]) -> np.ndarray:
            vx, _vy, vz, dt = action_
            x, z = state
            return np.array([x + vx * dt, z + vz * dt])

        def observation_model(sigma_points: list[np.ndarray]) -> list[np.ndarray]:
            view_matrices = [
                view_matrix(
                    state[0],
                    state_y,
                    state[1],
                    phi,
                    theta,
                    psi,
                    self.acf_matrix,
                )
                for state in sigma_points
            ]
            projection_matrices = [self.projection_matrix] * len(sigma_points)
            masks = render_segmentation_batch(
                self.airport,
                self.mask_width,
                self.mask_height,
                projection_matrices,
                view_matrices,
            )
            masks_np = reduce_to_predicted_channels(masks.float().cpu().numpy())
            return self.embedder.batch_forward([masks_np[i] for i in range(masks_np.shape[0])])

        problem = FilterProblem(transition, observation_model, self.Sigma_s, self.Sigma_o)
        estimate, covariance = self.ukf.update(
            problem,
            action,
            np.asarray(observation_embedding, dtype=np.float64).reshape(-1),
        )
        return estimate, covariance


def _seed_everything(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def _initial_position_sample(
    *,
    metadata: pd.DataFrame,
    sampling_covariance: np.ndarray,
    seed: int,
    start_at_gt: bool,
) -> tuple[np.ndarray, np.ndarray]:
    _seed_everything(seed)
    true_initial = metadata.iloc[0][[
        "sim/flightmodel/position/local_x",
        "sim/flightmodel/position/local_z",
    ]].to_numpy(dtype=np.float64)

    loc = torch.tensor(true_initial, dtype=torch.float32)
    cov = torch.tensor(sampling_covariance, dtype=torch.float32)
    sample = MultivariateNormal(loc, cov).sample().numpy()
    initial_guess = true_initial.copy() if start_at_gt else sample
    return true_initial, initial_guess


def _prepare_observation(mask: torch.Tensor) -> np.ndarray:
    observation = mask.float().cpu().numpy()
    if observation.shape[0] == 5:
        observation = reduce_to_predicted_channels(observation)
    if observation.shape[0] != 3:
        raise ValueError(f"Expected a 3-channel or 5-channel mask, got shape {observation.shape}")
    return observation


def _save_final_calibration(
    *,
    output_dir: Path,
    means: list[np.ndarray],
    covariances: list[np.ndarray],
    true_positions: list[np.ndarray],
) -> None:
    if not means:
        return

    means_array = np.array(means)
    true_positions_array = np.array(true_positions)
    error_norms = np.linalg.norm(means_array - true_positions_array, axis=1)
    variances = np.array([cov[0, 0] + cov[1, 1] for cov in covariances])

    print("\n" + "=" * 60)
    print("FINAL CALIBRATION REPORT: UKF")
    print("=" * 60)
    print("\nPrediction Error Statistics:")
    print(f"  Mean error: {np.mean(error_norms):.2f} m")
    print(f"  Median error: {np.median(error_norms):.2f} m")
    print(f"  Max error: {np.max(error_norms):.2f} m")
    print(f"  Min error: {np.min(error_norms):.2f} m")
    print("\nUncertainty Statistics (trace of covariance):")
    print(f"  Mean variance: {np.mean(variances):.2f} m^2")
    print(f"  Median variance: {np.median(variances):.2f} m^2")
    print(f"  Max variance: {np.max(variances):.2f} m^2")
    print(f"  Min variance: {np.min(variances):.2f} m^2")

    analysis_results = analyze_gaussian_filter_calibration(
        means=means,
        covariances=covariances,
        ground_truth_positions=true_positions,
        distance_function="UKF",
        output_dir=str(output_dir),
        confidence_levels=np.linspace(0.1, 0.99, 20),
    )
    calibration_data = analysis_results["calibration_data"]

    standard_results = compute_calibration(means, covariances, true_positions, [0.68, 0.95, 0.99])
    print("\n" + "=" * 60)
    print("STANDARD CALIBRATION (3 points):")
    print("=" * 60)
    print(f"68% regions: {standard_results['actual_coverage'][0]:.1%} coverage")
    print(f"95% regions: {standard_results['actual_coverage'][1]:.1%} coverage")
    print(f"99% regions: {standard_results['actual_coverage'][2]:.1%} coverage")

    write_json(
        output_dir / "calibration_results.json",
        {
            "calibration": {
                "confidence_levels": calibration_data["confidence_levels"].tolist(),
                "actual_coverage": calibration_data["actual_coverage"].tolist(),
            }
        },
    )
    print(f"Calibration results saved to: {output_dir / 'calibration_results.json'}")


def run_trajectory(args: argparse.Namespace, *, validate_artifact: bool = True) -> Path:
    """Run the fixed-heading PCA UKF on one trajectory directory."""
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    if validate_artifact:
        validate_pca_artifact(
            args.pca_npz_path,
            k=args.pca_k,
            downsample_factor=args.pca_downsample_factor,
            pooling=args.pca_pooling,
            num_classes=3,
        )

    airport = load_airport(args.apt_path)

    (
        metadata,
        velocities,
        observations,
        time_steps,
        ground_truth,
        phi_theta,
        acf_matrix,
        projection_matrix,
    ) = load_trajectory_data(args.metadata_path, args.observation_path)

    write_json(
        output_dir / "experiment_args.json",
        {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
    )

    sampling_covariance = (
        args.sampling_covariance if args.sampling_covariance is not None else SAMPLING_COVARIANCE
    )
    initial_covariance = (
        args.initial_covariance if args.initial_covariance is not None else sampling_covariance
    )
    process_noise = args.process_noise if args.process_noise is not None else PROCESS_NOISE
    observation_noise = (
        args.observation_noise_scalar
        if args.observation_noise_scalar is not None
        else OBSERVATION_NOISE_SCALAR
    )
    mask_height, mask_width = args.mask_dims if args.mask_dims is not None else [MASK_HEIGHT, MASK_WIDTH]
    ukf_lambda = args.ukf_lambda if args.ukf_lambda is not None else UKF_LAMBDA

    filter_params = {
        "method": "ukf_fixedheading_pca",
        "sampling_covariance": sampling_covariance,
        "initial_covariance": initial_covariance,
        "process_noise": process_noise,
        "observation_noise_scalar": observation_noise,
        "mask_height": mask_height,
        "mask_width": mask_width,
        "ukf_lambda": ukf_lambda,
        "pca_npz_path": args.pca_npz_path,
        "pca_k": args.pca_k,
        "pca_downsample_factor": args.pca_downsample_factor,
        "pca_pooling": args.pca_pooling,
    }
    write_json(output_dir / "filter_parameters.json", filter_params)

    centerline_heading_rad = np.deg2rad(float(metadata.iloc[0]["centerline_heading"]))
    sampling_covariance_world = rotate_track_covariance_to_world(
        sampling_covariance,
        centerline_heading_rad,
    )
    initial_covariance_world = rotate_track_covariance_to_world(
        initial_covariance,
        centerline_heading_rad,
    )
    true_initial, initial_guess = _initial_position_sample(
        metadata=metadata,
        sampling_covariance=sampling_covariance_world,
        seed=args.seed,
        start_at_gt=args.start_at_gt,
    )

    embedder = PCAEmbedder(
        args.pca_npz_path,
        k=args.pca_k,
        downsample_factor=args.pca_downsample_factor,
        input_h=mask_height,
        input_w=mask_width,
    )
    tracker = FixedHeadingUKFTracker(
        initial_position=initial_guess,
        initial_covariance=initial_covariance_world,
        process_noise=process_noise,
        observation_noise_scalar=observation_noise,
        mask_height=mask_height,
        mask_width=mask_width,
        airport=airport,
        acf_matrix=acf_matrix,
        projection_matrix=projection_matrix,
        embedder=embedder,
        lambda_=ukf_lambda,
    )

    print(f"Using output directory: {output_dir}")
    print(f"Using PCA embedder: {args.pca_npz_path}, k={embedder.output_dim}, ds={embedder.downsample_factor}")
    print(f"Sampling covariance: {sampling_covariance_world}")
    print(f"Filter prior covariance: {initial_covariance_world}")
    print(f"True initial position: {true_initial}")
    print(f"Initial guess: {initial_guess}")
    print(f"Initial error: {np.linalg.norm(initial_guess - true_initial):.2f} m")

    means: list[np.ndarray] = []
    covariances: list[np.ndarray] = []
    step_metrics: list[dict[str, float]] = []
    cumulative_time = 0.0

    for i in tqdm(range(len(time_steps)), desc="UKF (FIXEDHEADING)"):
        step_num = i + 1
        cumulative_time += float(time_steps[i])
        step_start = time.time()

        gt_step = ground_truth[step_num]
        action = [
            float(velocities[i][0]),
            float(velocities[i][1]),
            float(velocities[i][2]),
            float(time_steps[i]),
        ]
        observation = _prepare_observation(observations[step_num])
        observation_embedding = tracker.embedder.forward(observation)
        estimate, covariance = tracker.update(
            action=action,
            observation_embedding=observation_embedding,
            phi=float(phi_theta[step_num, 0]),
            theta=float(phi_theta[step_num, 1]),
            psi=float(gt_step[3]),
            state_y=float(gt_step[1]),
        )

        wall_time = time.time() - step_start
        gt_xz = gt_step[[0, 2]]
        error_vec = estimate - gt_xz
        error_norm = np.linalg.norm(error_vec)
        sharpness = np.pi * np.sqrt(max(np.linalg.det(covariance), 0.0))

        step_metrics.append({
            "step": step_num,
            "estimate_x": estimate[0],
            "estimate_z": estimate[1],
            "cov_xx": covariance[0, 0],
            "cov_xz": covariance[0, 1],
            "cov_zz": covariance[1, 1],
            "gt_x": gt_xz[0],
            "gt_z": gt_xz[1],
            "error_x": error_vec[0],
            "error_z": error_vec[1],
            "error_norm": error_norm,
            "sharpness": sharpness,
            "wall_time_s": wall_time,
            "trajectory_time_s": cumulative_time,
            "log_likelihood": compute_log_likelihood(
                estimate[0],
                estimate[1],
                covariance[0, 0],
                covariance[0, 1],
                covariance[1, 1],
                gt_xz[0],
                gt_xz[1],
            ),
        })

        means.append(estimate.copy())
        covariances.append(covariance.copy())

    metrics_path = output_dir / "per_step_metrics.csv"
    pd.DataFrame(step_metrics).round(6).to_csv(metrics_path, index=False)
    print(f"Per-step metrics saved to: {metrics_path}")

    true_positions = [np.array([gt[0], gt[2]]) for gt in ground_truth[1:]]
    _save_final_calibration(
        output_dir=output_dir,
        means=means,
        covariances=covariances,
        true_positions=true_positions,
    )

    eigenvalue_path = output_dir / "eigenvalue_histogram.png"
    plot_eigenvalue_histogram(tracker.ukf.eigenvalue_log, eigenvalue_path)
    print(f"Eigenvalue histogram saved to: {eigenvalue_path}")
    print(f"\nUKF tracking complete. Results saved to: {output_dir}")
    return output_dir


def run_batch(args: argparse.Namespace) -> Path:
    """Run the evaluator over every trajectory in args.data_dir."""
    validate_pca_artifact(
        args.pca_npz_path,
        k=args.pca_k,
        downsample_factor=args.pca_downsample_factor,
        pooling=args.pca_pooling,
        num_classes=3,
    )

    data_dir = Path(args.data_dir)
    trajectories = list_trajectory_dirs(data_dir)
    if args.max_trajectories is not None and args.max_trajectories > 0:
        trajectories = trajectories[:args.max_trajectories]
    if not trajectories:
        raise FileNotFoundError(f"No trajectory_* directories with metadata.csv under {data_dir}")

    batch_output = Path(args.batch_output_dir)
    batch_output.mkdir(parents=True, exist_ok=True)

    for trajectory_dir in trajectories:
        trajectory_args = argparse.Namespace(**vars(args))
        trajectory_args.metadata_path = str(trajectory_dir / "metadata.csv")
        trajectory_args.observation_path = str(trajectory_dir / args.mask_subdir)
        trajectory_args.output_dir = str(batch_output / trajectory_dir.name)
        trajectory_args.seed = trajectory_seed(trajectory_dir)

        print(f"=> {trajectory_dir.name} (seed={trajectory_args.seed})")
        if not Path(trajectory_args.observation_path).is_dir():
            raise FileNotFoundError(f"Missing mask directory: {trajectory_args.observation_path}")
        run_trajectory(trajectory_args, validate_artifact=False)

    print(f"\nDone. Ran {len(trajectories)} trajectory(ies).")
    print(f"Batch output: {batch_output}")
    return batch_output


def args_from_config(args: argparse.Namespace) -> argparse.Namespace:
    """Fill batch-mode arguments from scripts/config.json and best_config.json."""
    config = load_config(args.config)
    paths = config["paths"]

    split = args.split or "validation"

    data_dir = resolve_path(args.data_dir or paths[f"trajectories_{split}"])
    mask_subdir = (
        args.mask_subdir
        or config.get("predicted_segmentation", {}).get("output_subdir")
        or "segmentation_predicted_best_model_avg"
    )
    runs_root = resolve_path(args.runs_root or Path(paths["repo_filter_eval"]) / "ukf_runs")
    best_config_path = resolve_path(args.best_config or paths["best_config"])
    pca_npz_path = resolve_path(args.pca_npz_path or paths["pca_artifact"])

    best = load_best_config(best_config_path)
    pca_k = args.pca_k or int(best["k"])
    pca_ds = args.pca_downsample_factor or int(best["ds"])
    pca_pooling = args.pca_pooling or str(best["pooling"])
    observation_noise = args.observation_noise_scalar or float(best["on"])
    process_noise_value = float(best["pn"])
    process_noise = args.process_noise or [process_noise_value, process_noise_value]
    sampling_covariance = args.sampling_covariance or PAPER_SAMPLING_COVARIANCE

    if args.max_trajectories is not None:
        max_trajectories = args.max_trajectories
    else:
        max_trajectories = 0 if args.full_eval else 3

    batch_output_dir = args.batch_output_dir
    if batch_output_dir is None:
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        batch_output_dir = runs_root / f"run_{timestamp}_{split}_k{pca_k}_ds{pca_ds}"

    configured = argparse.Namespace(**vars(args))
    configured.data_dir = str(data_dir)
    configured.mask_subdir = mask_subdir
    configured.batch_output_dir = str(batch_output_dir)
    configured.max_trajectories = int(max_trajectories)
    configured.apt_path = str(resolve_path(args.apt_path or paths["airport_pkl"]))
    configured.pca_npz_path = str(pca_npz_path)
    configured.pca_k = int(pca_k)
    configured.pca_downsample_factor = int(pca_ds)
    configured.pca_pooling = pca_pooling
    configured.sampling_covariance = sampling_covariance
    configured.process_noise = process_noise
    configured.observation_noise_scalar = observation_noise
    configured.latest_run_path = str(runs_root / "latest_run.txt")
    configured.best_config = str(best_config_path)
    configured.split = split
    return configured


def print_batch_summary(args: argparse.Namespace) -> None:
    print("Step 6: UKF evaluation")
    print(f"  split:        {args.split}")
    print(f"  trajectories: {args.data_dir}")
    print(f"  masks:        {args.mask_subdir}")
    print(f"  pca:          {args.pca_npz_path}")
    print(f"  config:       {args.best_config}")
    print(
        "  params:       "
        f"k={args.pca_k}, ds={args.pca_downsample_factor}, "
        f"pooling={args.pca_pooling}, "
        f"obs_noise={args.observation_noise_scalar}, "
        f"proc_noise={args.process_noise[0]}"
    )
    print(f"  max_traj:     {args.max_trajectories}")
    print(f"  output:       {args.batch_output_dir}")
    print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--split", choices=["validation", "test"])
    parser.add_argument("--full_eval", action="store_true")
    parser.add_argument("--runs_root")
    parser.add_argument("--best_config")
    parser.add_argument("--metadata_path")
    parser.add_argument("--observation_path")
    parser.add_argument("--output_dir")
    parser.add_argument("--data_dir")
    parser.add_argument("--mask_subdir")
    parser.add_argument("--batch_output_dir")
    parser.add_argument("--max_trajectories", type=int)
    parser.add_argument("--apt_path")
    parser.add_argument("--pca_npz_path")
    parser.add_argument("--pca_k", type=int)
    parser.add_argument("--pca_downsample_factor", type=int)
    parser.add_argument("--pca_pooling")
    parser.add_argument("--sampling_covariance", type=float, nargs=2)
    parser.add_argument("--initial_covariance", type=float, nargs=2)
    parser.add_argument("--process_noise", type=float, nargs=2)
    parser.add_argument("--observation_noise_scalar", type=float)
    parser.add_argument("--mask_dims", type=int, nargs=2)
    parser.add_argument("--ukf_lambda", type=float)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--start_at_GT", dest="start_at_gt", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        if args.config:
            args = args_from_config(args)
            print_batch_summary(args)
        else:
            args.mask_subdir = args.mask_subdir or "segmentation_predicted_best_model_avg"
            args.pca_pooling = args.pca_pooling or "soft"
    except (FileNotFoundError, KeyError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")

    required_filter_args = ("apt_path", "pca_npz_path", "pca_k", "pca_downsample_factor")
    missing_filter_args = [name for name in required_filter_args if getattr(args, name) is None]
    if missing_filter_args:
        parser.error("missing UKF option(s): " + ", ".join(f"--{name}" for name in missing_filter_args))

    if args.data_dir:
        if not args.batch_output_dir:
            parser.error("--batch_output_dir is required with --data_dir")
        try:
            batch_output = run_batch(args)
            latest_run_path = getattr(args, "latest_run_path", None)
            if latest_run_path:
                write_latest_run(Path(latest_run_path).parent, batch_output)
        except (FileNotFoundError, ValueError) as exc:
            parser.exit(1, f"error: {exc}\n")
        return

    missing = [
        name
        for name in ("metadata_path", "observation_path", "output_dir")
        if not getattr(args, name)
    ]
    if missing:
        parser.error("single-trajectory mode requires " + ", ".join(f"--{name}" for name in missing))
    try:
        run_trajectory(args)
    except (FileNotFoundError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
