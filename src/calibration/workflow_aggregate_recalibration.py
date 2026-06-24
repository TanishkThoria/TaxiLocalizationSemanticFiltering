#!/usr/bin/env python3
"""
Pooled multi-trajectory recalibration workflow.

aggregate_multi_trajectory_calibration.py pools N runs *at each timestep* and
writes per-timestep coverage curves. It does NOT output a single (mean, cov)
series for hybrid_recalibrate — those live in each run's raw_calibration_data.json.

This script:
  1) Loads the same per-run JSONs discover_batch_run_dirs() uses.
  2) Optionally limits to --max_runs (e.g. 99).
  3) Flattens (run × timestep) into long lists for hybrid_recalibrate:
     - With --train_ratio 1.0 (default): fit factors on all flattened points,
       corrected covs are exactly hybrid_recalibrate's output (no leakage split).
     - With --train_ratio < 1.0: fit only on the first fraction of runs (sorted
       by directory name); apply learned per-bin (a_at, a_ct) to every run
       including held-out runs, then report aggregate calibration on held-out
       runs only (fairer test).
  4) Recomputes the same per-timestep pooled calibration as aggregate() on
     original vs corrected covariances.
  5) Writes npz + summary JSON + a before/after triptych under --output_dir.

Requires headings: raw_calibration_data.json headings_psi or --trajectory_root
for metadata.csv (same as aggregate_multi_trajectory_calibration).
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from calibration.aggregate_multi_trajectory_calibration import (
    _resolve_headings_psi,
    discover_batch_run_dirs,
)
from calibration.calibration_utils import compute_calibration
from calibration.recalibrate import (
    apply_hybrid_recalibration_from_results,
    hybrid_recalibrate,
)
from pipeline_config import load_config, resolve_latest_batch, resolve_path


def _mean_abs_calibration_error(coverage: np.ndarray, levels: np.ndarray) -> float:
    """Mean over timesteps of mean_j |coverage[t,j] - levels[j]|."""
    return float(np.mean(np.abs(coverage - levels[None, :])))


def _load_run_tensors(
    run_dirs: list[Path],
    trajectory_root: Path | None,
) -> tuple[int, int, list[dict], list[np.ndarray]]:
    """Returns T, N, raw_list, headings_per_run (each shape (T,))."""
    raw_list: list[dict] = []
    T: int | None = None
    for rd in run_dirs:
        path = rd / "calibration_results" / "raw_calibration_data.json"
        with open(path) as f:
            raw = json.load(f)
        n = len(raw["particle_means"])
        if T is None:
            T = n
        elif n != T:
            print(f"ERROR: length mismatch {rd.name} has {n}, expected {T}", file=sys.stderr)
            sys.exit(1)
        raw_list.append(raw)

    assert T is not None
    headings_list: list[np.ndarray] = []
    for rd, raw in zip(run_dirs, raw_list):
        headings_list.append(_resolve_headings_psi(raw, rd, trajectory_root, T))
    return T, len(run_dirs), raw_list, headings_list


def _flatten_runwise(
    run_dirs: list[Path],
    raw_list: list[dict],
    headings_list: list[np.ndarray],
    T: int,
) -> tuple[list, list, list, list]:
    means: list = []
    covs: list = []
    truths: list = []
    headings: list = []
    for r, raw in enumerate(raw_list):
        psi = headings_list[r]
        for t in range(T):
            means.append(np.asarray(raw["particle_means"][t], dtype=np.float64))
            covs.append(np.asarray(raw["particle_covariances"][t], dtype=np.float64))
            truths.append(np.asarray(raw["ground_truth_positions"][t], dtype=np.float64))
            headings.append(float(psi[t]))
    return means, covs, truths, headings


def _reshape_flat_covs_to_runs(
    flat_covs: list[np.ndarray], N: int, T: int
) -> list[list[np.ndarray]]:
    out: list[list[np.ndarray]] = [[] for _ in range(N)]
    idx = 0
    for _r in range(N):
        for _t in range(T):
            out[_r].append(flat_covs[idx])
            idx += 1
    return out


def _aggregate_coverage_matrix(
    run_dirs: list[Path],
    raw_list: list[dict],
    covs_per_run: list[list[np.ndarray]],
    T: int,
    levels_compute: list[float],
) -> np.ndarray:
    """Same pooling rule as aggregate(): at each t, compute_calibration over runs."""
    coverage = np.zeros((T, len(levels_compute)), dtype=np.float64)
    for t in range(T):
        means = [np.asarray(raw["particle_means"][t], dtype=np.float64) for raw in raw_list]
        covs = [np.asarray(covs_per_run[r][t], dtype=np.float64) for r, raw in enumerate(raw_list)]
        gts = [np.asarray(raw["ground_truth_positions"][t], dtype=np.float64) for raw in raw_list]
        res = compute_calibration(means, covs, gts, confidence_levels=levels_compute)
        coverage[t, :] = np.array(res["actual_coverage"], dtype=np.float64)
    return coverage


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Pipeline config (default: scripts/config.json).",
    )
    ap.add_argument(
        "--split",
        choices=["validation", "test"],
        default="validation",
        help="Trajectory split supplying metadata.csv headings.",
    )
    ap.add_argument(
        "--batch-dir",
        "--batch_output_dir",
        dest="batch_output_dir",
        type=str,
        default="",
        help="Step 6 batch to recalibrate (default: the latest_run.txt pointer).",
    )
    ap.add_argument(
        "--trajectory_root",
        type=str,
        default="",
        help="Override the trajectories directory (default: paths.trajectories_<split>).",
    )
    ap.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Output directory (default: <repo_filter_eval>/recalibration/recal_<timestamp>).",
    )
    ap.add_argument("--max_runs", type=int, default=0, help="If >0, use first N runs after sort.")
    ap.add_argument(
        "--train_ratio",
        type=float,
        default=1.0,
        help="Fraction of runs (sorted) used to fit hybrid_recalibrate; rest are eval-only for metrics.",
    )
    ap.add_argument("--num_bins", type=int, default=10)
    ap.add_argument("--num_a_grid", type=int, default=10, help="Grid size for a_at and a_ct (total num_a_grid^2 evaluations per bin).")
    args = ap.parse_args()

    paths = load_config(args.config)["paths"]
    batch_dir = resolve_latest_batch(
        Path(paths["repo_filter_eval"]) / "ukf_runs", explicit=args.batch_output_dir or None
    )
    if args.output_dir:
        out_dir = Path(args.output_dir).resolve()
    else:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = Path(paths["repo_filter_eval"]) / "recalibration" / f"recal_{timestamp}"
    traj_root = (
        Path(args.trajectory_root).resolve()
        if args.trajectory_root
        else resolve_path(paths[f"trajectories_{args.split}"])
    )

    print("Step 7: Calibration and recalibration.")
    print(f"  batch_dir:   {batch_dir}")
    print(f"  traj_root:   {traj_root}")
    print(f"  output_dir:  {out_dir}")
    print(f"  train_ratio: {args.train_ratio}")
    print(f"  num_bins:    {args.num_bins}")
    print(f"  num_a_grid:  {args.num_a_grid}")
    print(f"  max_runs:    {args.max_runs} (0 = all)")
    print()

    run_dirs = discover_batch_run_dirs(batch_dir)
    if args.max_runs and args.max_runs > 0:
        run_dirs = run_dirs[: args.max_runs]
    N = len(run_dirs)
    if N < 2:
        print("ERROR: need >=2 runs after filters.", file=sys.stderr)
        sys.exit(1)

    T, N2, raw_list, headings_list = _load_run_tensors(run_dirs, traj_root)
    assert N2 == N

    levels_display = np.linspace(0.0, 1.0, 100)
    levels_compute = np.clip(levels_display, 1e-9, 1.0 - 1e-9).tolist()
    a_range = np.linspace(0.5, 3.0, args.num_a_grid)

    covs_orig_per_run: list[list[np.ndarray]] = [
        [np.asarray(raw["particle_covariances"][t], dtype=np.float64) for t in range(T)]
        for raw in raw_list
    ]

    coverage_orig_all = _aggregate_coverage_matrix(
        run_dirs, raw_list, covs_orig_per_run, T, levels_compute
    )
    err_orig_all = _mean_abs_calibration_error(coverage_orig_all, levels_display)

    n_train = N if args.train_ratio >= 1.0 else max(2, int(np.floor(args.train_ratio * N)))
    if n_train >= N:
        n_train = N
    train_dirs = run_dirs[:n_train]
    eval_dirs = run_dirs[n_train:]
    train_raw = raw_list[:n_train]
    train_head = headings_list[:n_train]

    if args.train_ratio >= 1.0:
        flat_m, flat_c, flat_tr, flat_h = _flatten_runwise(run_dirs, raw_list, headings_list, T)
        flat_corr, opt_results = hybrid_recalibrate(
            flat_m,
            flat_c,
            flat_tr,
            flat_h,
            num_bins=args.num_bins,
            a_range=a_range,
        )
        covs_corr_per_run = _reshape_flat_covs_to_runs(flat_corr, N, T)
        eval_dirs_for_metrics = run_dirs
        eval_raw_for_metrics = raw_list
        covs_corr_for_metrics = covs_corr_per_run
    else:
        flat_m, flat_c, flat_tr, flat_h = _flatten_runwise(train_dirs, train_raw, train_head, T)
        _, opt_results = hybrid_recalibrate(
            flat_m,
            flat_c,
            flat_tr,
            flat_h,
            num_bins=args.num_bins,
            a_range=a_range,
        )
        covs_corr_per_run = []
        for r, raw in enumerate(raw_list):
            psi = headings_list[r]
            m = [np.asarray(raw["particle_means"][t], dtype=np.float64) for t in range(T)]
            c = [np.asarray(raw["particle_covariances"][t], dtype=np.float64) for t in range(T)]
            tr = [np.asarray(raw["ground_truth_positions"][t], dtype=np.float64) for t in range(T)]
            h = [float(psi[t]) for t in range(T)]
            covs_corr_per_run.append(
                apply_hybrid_recalibration_from_results(m, c, tr, h, opt_results)
            )
        if not eval_dirs:
            print("WARN: train_ratio left zero eval runs; metrics use all runs.", file=sys.stderr)
            eval_dirs_for_metrics = run_dirs
            eval_raw_for_metrics = raw_list
            covs_corr_for_metrics = covs_corr_per_run
        else:
            eval_dirs_for_metrics = eval_dirs
            eval_raw_for_metrics = raw_list[n_train:]
            covs_corr_for_metrics = covs_corr_per_run[n_train:]

    coverage_orig_eval = _aggregate_coverage_matrix(
        eval_dirs_for_metrics,
        eval_raw_for_metrics,
        [covs_orig_per_run[run_dirs.index(d)] for d in eval_dirs_for_metrics],
        T,
        levels_compute,
    )
    coverage_corr_eval = _aggregate_coverage_matrix(
        eval_dirs_for_metrics,
        eval_raw_for_metrics,
        covs_corr_for_metrics,
        T,
        levels_compute,
    )

    err_orig_eval = _mean_abs_calibration_error(coverage_orig_eval, levels_display)
    err_corr_eval = _mean_abs_calibration_error(coverage_corr_eval, levels_display)

    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez(
        out_dir / "recalibration_aggregate.npz",
        confidence_levels=levels_display,
        coverage_original_all=coverage_orig_all,
        coverage_original_eval=coverage_orig_eval,
        coverage_recalibrated_eval=coverage_corr_eval,
        num_runs=N,
        num_train_runs=n_train,
        num_eval_runs=len(eval_dirs_for_metrics),
        T=T,
        train_ratio=args.train_ratio,
    )

    summary = {
        "batch_output_dir": str(batch_dir),
        "mean_abs_calib_error_original_pooled_all_runs": err_orig_all,
        "mean_abs_calib_error_original_eval_runs": err_orig_eval,
        "mean_abs_calib_error_recalibrated_eval_runs": err_corr_eval,
        "num_bins": args.num_bins,
        "train_ratio": args.train_ratio,
        "n_runs": N,
        "n_train_runs": n_train,
        "eval_run_names": [d.name for d in eval_dirs_for_metrics],
    }
    with open(out_dir / "recalibration_aggregate_summary.json", "w") as f:
        json.dump(summary, f, indent=2)

    early_i = min(3, T - 1)
    mid_i = T // 2
    last_i = T - 1
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), dpi=120)
    for row, (cov_mat, title_prefix) in enumerate(
        [
            (coverage_orig_eval, "Original (eval runs)"),
            (coverage_corr_eval, "Recalibrated (eval runs)"),
        ]
    ):
        for ax, ti, label in zip(axes[row], [early_i, mid_i, last_i], ["Early", "Middle", "Last"]):
            ax.plot(levels_display, cov_mat[ti], "b-", lw=1.5, label="Actual coverage")
            ax.plot([0, 1], [0, 1], "k--", alpha=0.6, label="Perfect")
            ax.set_xlim(0, 1)
            ax.set_ylim(0, 1)
            ax.set_xlabel("Confidence level")
            ax.set_ylabel("Coverage")
            ax.set_title(f"{title_prefix} — {label} (t={ti})")
            ax.grid(True, alpha=0.3)
            ax.legend(fontsize=7)
    plt.tight_layout()
    fig.savefig(out_dir / "recalibration_aggregate_triptych.png", bbox_inches="tight")
    plt.close()

    print(json.dumps(summary, indent=2))
    print(
        f"\nWrote {out_dir / 'recalibration_aggregate.npz'} and "
        f"{out_dir / 'recalibration_aggregate_triptych.png'}"
    )


if __name__ == "__main__":
    main()
