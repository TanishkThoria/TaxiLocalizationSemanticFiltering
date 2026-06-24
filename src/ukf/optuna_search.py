"""Optuna search for UKF + PCA hyperparameters."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import optuna
import pandas as pd

from calibration.calibration_utils import compute_calibration
from pipeline_config import load_config, resolve_path

PCA_K_MAX = 100
PCA_TRAIN_SEED = 42
POOLING = "soft"
TPE_SEED = 42
DOWNSAMPLE_FACTORS = [5, 10, 20]
K_MIN, K_MAX = 20, 100
ON_MIN, ON_MAX = 0.05, 200.0
PN_MIN, PN_MAX = 0.5, 10.0
SAMPLING_COVARIANCE = [0.01, 100.0]
LAMBDA_CAL = 10.0
BURN_IN = 50


@dataclass(frozen=True)
class SearchSettings:
    data_dir: Path
    mask_subdir: str
    apt_path: Path
    output_root: Path
    pca_cache_dir: Path
    n_trials: int
    num_trajectories: int
    num_pca_samples: int


def read_json(path: str | Path) -> dict[str, Any]:
    with Path(path).open(encoding="utf-8") as handle:
        return json.load(handle)


def build_settings(args: argparse.Namespace) -> SearchSettings:
    config = load_config(args.config)
    paths = config["paths"]

    split = args.split or "validation"

    full_opt = args.full_opt
    default_trials = 50 if full_opt else 2
    default_trajectories = 20 if full_opt else 2
    default_pca_samples = 9000 if full_opt else 300

    return SearchSettings(
        data_dir=resolve_path(args.data_dir or paths[f"trajectories_{split}"]),
        mask_subdir=args.mask_subdir or "segmentation_predicted_best_model_avg",
        apt_path=resolve_path(args.apt_path or paths["airport_pkl"]),
        output_root=resolve_path(args.output_root or Path(paths["repo_filter_eval"]) / "optuna"),
        pca_cache_dir=resolve_path(
            args.pca_cache_dir or Path(paths["repo_filter_eval"]) / "pca_cache"
        ),
        n_trials=args.n_trials or default_trials,
        num_trajectories=args.num_trajectories or default_trajectories,
        num_pca_samples=args.pca_samples or default_pca_samples,
    )


def settings_json(settings: SearchSettings) -> str:
    data = {
        key: str(value) if isinstance(value, Path) else value
        for key, value in asdict(settings).items()
    }
    return json.dumps(data, indent=2, sort_keys=True)


def pca_artifact_path(settings: SearchSettings, ds: int) -> Path:
    name = (
        f"pca_{settings.data_dir.name}_{settings.mask_subdir}"
        f"_n{settings.num_pca_samples}_k{PCA_K_MAX}_ds{ds}"
        f"_pool{POOLING}_whitenF.npz"
    )
    return settings.pca_cache_dir / name


def pca_training_config(settings: SearchSettings, out_path: Path, ds: int) -> dict[str, Any]:
    return {
        "root_dir": [str(settings.data_dir)],
        "mask_subdir": [settings.mask_subdir],
        "output_path": str(out_path),
        "k": PCA_K_MAX,
        "downsample_factor": ds,
        "num_samples": settings.num_pca_samples,
        "seed": PCA_TRAIN_SEED,
        "pooling": POOLING,
        "whiten": False,
        "force": False,
    }


def train_pca_artifact(settings: SearchSettings, out_path: Path, ds: int) -> bool:
    if out_path.exists():
        return True

    out_path.parent.mkdir(parents=True, exist_ok=True)
    config_path = out_path.with_suffix(".config.json")
    config_path.write_text(
        json.dumps(pca_training_config(settings, out_path, ds), indent=2) + "\n",
        encoding="utf-8",
    )
    cmd = [sys.executable, "-m", "ukf.train_pca", str(config_path)]
    return subprocess.run(cmd).returncode == 0


def ukf_command(
    settings: SearchSettings,
    traj_dir: Path,
    out_dir: Path,
    *,
    k: int,
    on: float,
    pn: float,
    pca_path: Path,
    ds: int,
    seed: int,
) -> list[str]:
    return [
        sys.executable,
        "-m",
        "ukf.run_ukf",
        "--metadata_path",
        str(traj_dir / "metadata.csv"),
        "--observation_path",
        str(traj_dir / settings.mask_subdir),
        "--apt_path",
        str(settings.apt_path),
        "--pca_npz_path",
        str(pca_path),
        "--pca_k",
        str(k),
        "--pca_downsample_factor",
        str(ds),
        "--pca_pooling",
        POOLING,
        "--observation_noise_scalar",
        str(on),
        "--process_noise",
        str(pn),
        str(pn),
        "--sampling_covariance",
        str(SAMPLING_COVARIANCE[0]),
        str(SAMPLING_COVARIANCE[1]),
        "--seed",
        str(seed),
        "--output_dir",
        str(out_dir),
    ]


def run_ukf(
    settings: SearchSettings,
    traj_dir: Path,
    out_dir: Path,
    *,
    k: int,
    on: float,
    pn: float,
    pca_path: Path,
    ds: int,
    seed: int,
) -> bool:
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = ukf_command(
        settings,
        traj_dir,
        out_dir,
        k=k,
        on=on,
        pn=pn,
        pca_path=pca_path,
        ds=ds,
        seed=seed,
    )
    return subprocess.run(cmd).returncode == 0


def aggregate_score(trial_dir: Path, trajectories: list[Path]) -> tuple[float, float, float]:
    error_norms, means, covs, gts = [], [], [], []
    for traj in trajectories:
        csv_path = trial_dir / traj.name / "per_step_metrics.csv"
        if not csv_path.exists():
            continue
        df = pd.read_csv(csv_path).iloc[BURN_IN:]
        error_norms.extend(df["error_norm"].tolist())
        means.extend(df[["estimate_x", "estimate_z"]].to_numpy().tolist())
        gts.extend(df[["gt_x", "gt_z"]].to_numpy().tolist())
        covs.extend([
            np.array([[xx, xz], [xz, zz]])
            for xx, xz, zz in zip(df["cov_xx"], df["cov_xz"], df["cov_zz"])
        ])

    if not error_norms:
        return float("inf"), float("nan"), float("nan")

    pos_error = float(np.mean(error_norms))
    levels = [(10 * i - 1) / 100 for i in range(1, 11)]
    coverage = compute_calibration(
        [np.array(m) for m in means],
        covs,
        [np.array(g) for g in gts],
        confidence_levels=levels,
    )["actual_coverage"]
    cal_error = float(
        sum(abs(p - (10 * i - 1) / 100) for i, p in enumerate(coverage, start=1))
    )
    return pos_error + LAMBDA_CAL * cal_error, pos_error, cal_error


def trajectory_seed(traj_dir: Path) -> int:
    suffix = traj_dir.name.split("_")[-1].lstrip("0")
    return int(suffix or "0")


def objective_factory(settings: SearchSettings, trajectories: list[Path], output_dir: Path):
    def objective(trial: optuna.Trial) -> float:
        k = trial.suggest_int("k", K_MIN, K_MAX, log=True)
        on = trial.suggest_float("on", ON_MIN, ON_MAX, log=True)
        pn = trial.suggest_float("pn", PN_MIN, PN_MAX, log=True)
        ds = trial.suggest_categorical("ds", DOWNSAMPLE_FACTORS)

        trial_dir = output_dir / f"trial_{trial.number:04d}"
        trial_dir.mkdir(parents=True, exist_ok=True)

        pca_path = pca_artifact_path(settings, ds)
        if not train_pca_artifact(settings, pca_path, ds):
            return float("inf")

        for traj in trajectories:
            run_ukf(
                settings,
                traj,
                trial_dir / traj.name,
                k=k,
                on=on,
                pn=pn,
                pca_path=pca_path,
                ds=ds,
                seed=trajectory_seed(traj),
            )

        score, pos_error, cal_error = aggregate_score(trial_dir, trajectories)
        print(
            f"[trial {trial.number}] k={k} ds={ds} on={on:.3f} pn={pn:.3f} "
            f"pos={pos_error:.3f} cal={cal_error:.3f} score={score:.3f}"
        )
        (trial_dir / "trial_metrics.json").write_text(json.dumps({
            "trial_number": trial.number,
            "params": {"k": k, "ds": ds, "on": on, "pn": pn, "pooling": POOLING},
            "pos_error": pos_error,
            "cal_error": cal_error,
            "score": score,
        }, indent=2, default=float))
        return score

    return objective


def select_trajectories(settings: SearchSettings) -> list[Path]:
    trajectories = sorted(
        path for path in settings.data_dir.glob("trajectory_*")
        if path.is_dir() and (path / "metadata.csv").is_file()
    )
    return trajectories[:settings.num_trajectories]


def write_best_config(study: optuna.Study, output_dir: Path, settings: SearchSettings) -> None:
    try:
        best = study.best_trial
    except ValueError:
        print("No completed trials; best_config.json was not written.")
        return

    best_config_path = output_dir / "best_config.json"
    params = dict(best.params)
    params.setdefault("pooling", POOLING)
    best_config_path.write_text(json.dumps({
        "trial_number": best.number,
        "value": best.value,
        "params": params,
        "pca": {
            "k_max": PCA_K_MAX,
            "num_samples": settings.num_pca_samples,
            "seed": PCA_TRAIN_SEED,
            "whiten": False,
            "mask_subdirs": [settings.mask_subdir],
        },
    }, indent=2, default=float))

    latest_path = settings.output_root / "latest_best_config.txt"
    latest_path.write_text(str(best_config_path.resolve()) + "\n", encoding="utf-8")
    print(f"\nBest: #{best.number} score={best.value:.3f} params={best.params}")


def run_search(settings: SearchSettings) -> Path:
    if not settings.data_dir.is_dir():
        raise FileNotFoundError(f"Missing trajectories root: {settings.data_dir}")
    if not settings.apt_path.is_file():
        raise FileNotFoundError(f"Missing airport pickle: {settings.apt_path}")

    output_dir = settings.output_root / f"optuna_search_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
    output_dir.mkdir(parents=True, exist_ok=True)

    trajectories = select_trajectories(settings)
    if not trajectories:
        raise FileNotFoundError(f"No trajectory_* directories with metadata.csv under {settings.data_dir}")
    print(f"Trajectories ({len(trajectories)}): {[t.name for t in trajectories]}")

    study = optuna.create_study(
        study_name="optuna_search_v1",
        storage=f"sqlite:///{output_dir / 'study.db'}",
        direction="minimize",
        sampler=optuna.samplers.TPESampler(seed=TPE_SEED),
        pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=1),
        load_if_exists=True,
    )

    if len(study.trials) == 0:
        study.enqueue_trial({
            "k": 21,
            "on": 7.236172907271521,
            "pn": 0.2163129203871586,
            "ds": 20,
        })

    try:
        study.optimize(
            objective_factory(settings, trajectories, output_dir),
            n_trials=settings.n_trials,
            gc_after_trial=True,
        )
    except KeyboardInterrupt:
        print("\nInterrupted")

    write_best_config(study, output_dir, settings)
    return output_dir


def print_summary(settings: SearchSettings) -> None:
    print("Step 5: Hyperparameter optimization")
    print(f"  data_dir:     {settings.data_dir}")
    print(f"  mask_subdir:  {settings.mask_subdir}")
    print(f"  airport_pkl:  {settings.apt_path}")
    print(f"  output_root:  {settings.output_root}")
    print(f"  pca_cache:    {settings.pca_cache_dir}")
    print(f"  n_trials:     {settings.n_trials}")
    print(f"  trajectories: {settings.num_trajectories}")
    print(f"  pca_samples:  {settings.num_pca_samples}")
    print()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None,
                        help="Pipeline config (default: scripts/config.json).")
    parser.add_argument("--split", choices=["validation", "test"])
    parser.add_argument("--full_opt", "--full-opt", action="store_true")
    parser.add_argument("--data_dir", "--data-dir")
    parser.add_argument("--mask_subdir", "--mask-subdir")
    parser.add_argument("--apt_path", "--apt-path")
    parser.add_argument("--output_root", "--output-root")
    parser.add_argument("--pca_cache_dir", "--pca-cache-dir")
    parser.add_argument("--n_trials", "--n-trials", type=int)
    parser.add_argument("--num_trajectories", "--num-trajectories", type=int)
    parser.add_argument("--pca_samples", "--pca-samples", type=int)
    parser.add_argument("--print_config", "--print-config", action="store_true")
    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()

    try:
        settings = build_settings(args)
        if args.print_config:
            print(settings_json(settings))
            return
        print_summary(settings)
        run_search(settings)
    except (FileNotFoundError, KeyError, ValueError) as exc:
        parser.exit(1, f"error: {exc}\n")


if __name__ == "__main__":
    main()
