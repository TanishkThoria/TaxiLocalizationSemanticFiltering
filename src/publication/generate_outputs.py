"""Generate the non-calibration publication plots and tables.

The script intentionally reuses the reproducible pipeline artifacts instead of
porting old one-off plotting scripts.  Run it through ``scripts/08_plots_tables.sh``
or directly as:

    python -m publication.generate_outputs --config scripts/config.json
"""

from __future__ import annotations

import argparse
import json
import pickle
import shutil
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from matplotlib.lines import Line2D
from PIL import Image
from svgpath2mpl import parse_path
from svgpathtools import svg2paths

from calibration.calibration_utils import compute_confidence_region_contours
from calibration.plot_style import LATEX_RC, save_pdf_png
from data_generation.plot_airport_xyz import plot_lines, plot_pavement, plot_runways
from pipeline_config import (
    DEFAULT_CONFIG,
    REPO_ROOT,
    load_config,
    resolve_latest_batch,
    resolve_path,
)
from ukf.ukf_utils import (
    extract_camera_metadata,
    reduce_to_predicted_channels,
    render_segmentation_batch,
    view_matrix,
)
PCA_RC = {
    **LATEX_RC,
    "text.usetex": True,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
}


CHANNEL_NAMES = ["Hold-short lines", "Taxiway centerlines", "Pavement"]
CHANNEL_COLORS = np.array(
    [
        [0.85, 0.30, 0.60],
        [0.90, 0.15, 0.20],
        [0.27, 0.51, 0.71],
    ],
    dtype=np.float64,
)
PCA_CLASS_NAMES = ["hold short", "centerlines", "pavement"]
TRACKING_PANEL_ZOOM_HALF_X = 40.0
TRACKING_PANEL_ZOOM_HALF_Z = TRACKING_PANEL_ZOOM_HALF_X * 9.0 / 16.0

# Paper references from AIAA-VisualTaxiULI/main.tex.  These are the stable
# labels/captions in the manuscript; local output filenames may be clearer.
PAPER_REFERENCES = {
    "output/tables/filter_hyperparameters.tex": {
        "paper_label": "tab:filter_hyperparameters",
        "paper_source": "AIAA-VisualTaxiULI/main.tex:413-416",
        "paper_role": "Filter hyperparameters selected via Bayesian optimization.",
    },
    "output/tables/segmentation_training_hyperparameters.tex": {
        "paper_label": "tab:hyperparameters",
        "paper_source": "AIAA-VisualTaxiULI/main.tex:435-437",
        "paper_role": "Training hyperparameters for segmentation network.",
    },
    "output/tables/segmentation_iou.tex": {
        "paper_label": "tab:segmentation_iou",
        "paper_source": "AIAA-VisualTaxiULI/main.tex:453-455",
        "paper_role": "Per-class and mean segmentation IoU.",
    },
    "output/figures/segmentation_examples_for_paper_smaller.pdf": {
        "paper_label": "fig:line_differentiation",
        "paper_source": "AIAA-VisualTaxiULI/main.tex:472-476",
        "paper_role": "RGB frames and predicted segmentation channels.",
    },
    "output/figures/pca_reconstruction.pdf": {
        "paper_label": "fig:pca_reconstruction",
        "paper_source": "AIAA-VisualTaxiULI/main.tex:486-492",
        "paper_role": "PCA reconstruction quality at increasing k.",
    },
    "output/figures/multi_traj_error_timeseries_combined-aiaa-format.pdf": {
        "paper_label": "fig:accuracy_UKFval",
        "paper_source": "AIAA-VisualTaxiULI/main.tex:504-511",
        "paper_role": "Cross-track, along-track, and position error over time.",
    },
    "output/figures/tracking_examples_step_0100.pdf": {
        "paper_label": "fig:failure_analysis",
        "paper_source": "AIAA-VisualTaxiULI/main.tex:514-518",
        "paper_role": "Failure and success tracking examples at step 100.",
    },
    "output/tables/multi_traj_error_summary.tex": {
        "paper_label": "tab:multi_traj_error_summary",
        "paper_source": "AIAA-VisualTaxiULI/main.tex:524",
        "paper_role": "Multi-trajectory UKF error summary.",
    },
}


@dataclass(frozen=True)
class ExampleFrame:
    role: str
    trajectory: str
    frame: str
    rgb_path: Path
    mask_path: Path


@dataclass
class Context:
    repo_root: Path
    config: dict[str, Any]
    split: str
    force: bool
    reuse_existing: bool
    paths: dict[str, Path]
    pub: dict[str, Any]
    trajectory_root: Path
    figures_dir: Path
    tables_dir: Path
    work_dir: Path
    batch_dir: Path
    device: str | None
    manifest: dict[str, Any]


def main() -> None:
    args = parse_args()
    ctx = build_context(args)

    ctx.figures_dir.mkdir(parents=True, exist_ok=True)
    ctx.tables_dir.mkdir(parents=True, exist_ok=True)
    ctx.work_dir.mkdir(parents=True, exist_ok=True)
    remove_excluded_calibration_outputs(ctx)

    print("Publication outputs")
    print(f"  split:      {ctx.split}")
    print(f"  batch:      {ctx.batch_dir}")
    print(f"  trajectories: {ctx.trajectory_root}")
    print(f"  work dir:   {ctx.work_dir}")
    print(f"  figures:    {ctx.figures_dir}")
    print(f"  tables:     {ctx.tables_dir}")
    print()

    examples = select_segmentation_examples(ctx)
    write_filter_hyperparameters(ctx)
    write_training_hyperparameters(ctx)
    write_segmentation_iou(ctx)
    render_segmentation_examples(ctx, examples)
    render_pca_reconstruction(ctx)
    aggregate_tracking_outputs(ctx)
    render_tracking_examples_panel(ctx)
    write_manifest(ctx)

    print()
    print(f"Done. Manifest: {ctx.work_dir / 'publication_outputs_manifest.json'}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=None,
                        help="Pipeline config (default: scripts/config.json).")
    parser.add_argument("--split", choices=["validation", "test"],
                        help="Trajectory split (default: publication_outputs.split).")
    parser.add_argument("--trajectory-root", type=Path,
                        help="Override the trajectories directory for the split.")
    parser.add_argument("--work-dir", type=Path,
                        help="Override publication_outputs.work_dir.")
    parser.add_argument("--batch-dir", type=Path,
                        help="Step 6 batch to aggregate (default: latest_run.txt).")
    parser.add_argument("--device", help="Torch device for the IoU evaluation.")
    parser.add_argument("--force", action="store_true",
                        help="Regenerate outputs even when they already exist.")
    return parser.parse_args()


def build_context(args: argparse.Namespace) -> Context:
    config = load_config(args.config)
    pub = config["publication_outputs"]

    split = args.split or pub.get("split", "validation")
    if split not in {"validation", "test"}:
        raise ValueError(f"split must be 'validation' or 'test', got {split!r}")

    paths = {key: Path(value) for key, value in config["paths"].items()}

    trajectory_root = paths[f"trajectories_{split}"]
    if args.trajectory_root:
        trajectory_root = args.trajectory_root.expanduser().resolve()

    work_dir = args.work_dir or resolve_path(pub["work_dir"])
    batch_dir = resolve_latest_batch(paths["repo_filter_eval"] / "ukf_runs", explicit=args.batch_dir)
    if count_valid_runs(batch_dir) < 2:
        raise FileNotFoundError(
            f"Batch {batch_dir} has fewer than two completed trajectories; "
            "run ./scripts/06_filter_eval.sh or pass --batch-dir."
        )

    force = args.force
    reuse_existing = bool(pub.get("reuse_existing", True)) and not force

    manifest = {
        "config": str(args.config or DEFAULT_CONFIG),
        "split": split,
        "trajectory_root": str(trajectory_root),
        "batch_dir": str(batch_dir),
        "force": force,
        "reuse_existing": reuse_existing,
        "paper_references": PAPER_REFERENCES,
        "outputs": [],
        "notes": [],
    }

    return Context(
        repo_root=REPO_ROOT,
        config=config,
        split=split,
        force=force,
        reuse_existing=reuse_existing,
        paths=paths,
        pub=pub,
        trajectory_root=trajectory_root,
        figures_dir=paths["repo_output_figures"],
        tables_dir=paths["repo_output_tables"],
        work_dir=work_dir,
        batch_dir=batch_dir,
        device=args.device,
        manifest=manifest,
    )


def count_valid_runs(batch_dir: Path) -> int:
    return len(valid_run_dirs(batch_dir))


def valid_run_dirs(batch_dir: Path) -> list[Path]:
    if not batch_dir.is_dir():
        return []
    run_dirs = []
    for child in sorted(batch_dir.iterdir()):
        raw = child / "calibration_results" / "raw_calibration_data.json"
        metrics = child / "per_step_metrics.csv"
        if child.is_dir() and raw.is_file() and metrics.is_file():
            run_dirs.append(child)
    return run_dirs


def skip_existing(ctx: Context, *paths: Path) -> bool:
    return ctx.reuse_existing and all(path.exists() for path in paths)


def register_outputs(ctx: Context, *paths: Path) -> None:
    for path in paths:
        ctx.manifest["outputs"].append(str(path))


def load_json(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def latex_escape(value: object) -> str:
    text = str(value)
    return (
        text.replace("\\", r"\textbackslash{}")
        .replace("_", r"\_")
        .replace("%", r"\%")
        .replace("&", r"\&")
    )


def write_two_column_table(path: Path, caption: str, label: str, rows: list[tuple[str, object]]) -> None:
    lines = [
        r"% Auto-generated by publication.generate_outputs",
        r"\begin{table}[htbp]",
        r"\centering",
        rf"\caption{{{caption}}}",
        rf"\label{{{label}}}",
        r"\begin{tabular}{ll}",
        r"\toprule",
        r"Parameter & Value \\",
        r"\midrule",
    ]
    for key, value in rows:
        lines.append(f"{latex_escape(key)} & {latex_escape(value)} \\\\")
    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
        "",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def write_filter_hyperparameters(ctx: Context) -> None:
    path = ctx.tables_dir / "filter_hyperparameters.tex"
    if skip_existing(ctx, path):
        register_outputs(ctx, path)
        return

    best = load_json(ctx.paths["best_config"])
    params = best["params"]
    pca = best.get("pca", {})
    rows = [
        ("PCA components", params["k"]),
        ("Downsampling factor", params["ds"]),
        ("PCA pooling", params["pooling"]),
        ("PCA whitening", pca.get("whiten", False)),
        ("Observation noise scalar", f"{params['on']:.4g}"),
        ("Process noise scalar", f"{params['pn']:.4g}"),
        ("PCA training samples", pca.get("num_samples", "n/a")),
    ]
    write_two_column_table(
        path,
        "UKF observation-model hyperparameters used for the paper evaluation.",
        "tab:filter_hyperparameters",
        rows,
    )
    register_outputs(ctx, path)


def write_training_hyperparameters(ctx: Context) -> None:
    path = ctx.tables_dir / "segmentation_training_hyperparameters.tex"
    if skip_existing(ctx, path):
        register_outputs(ctx, path)
        return

    cfg = ctx.pub["training_hyperparameters"]
    rows = [
        ("Batch size", cfg["batch_size"]),
        ("Epochs", cfg["epochs"]),
        ("Learning rate", cfg["learning_rate"]),
        ("Loss", cfg["loss"]),
    ]
    write_two_column_table(
        path,
        "Segmentation-model training hyperparameters reported in the paper.",
        "tab:hyperparameters",
        rows,
    )
    register_outputs(ctx, path)


def write_segmentation_iou(ctx: Context) -> None:
    csv_path = ctx.tables_dir / "segmentation_iou.csv"
    tex_path = ctx.tables_dir / "segmentation_iou.tex"
    if skip_existing(ctx, csv_path, tex_path):
        remember_iou_status(ctx, csv_path)
        register_outputs(ctx, csv_path, tex_path)
        return

    static_validation_rgb = ctx.paths["static_dataset_validation"] / "rgb"
    if not any(static_validation_rgb.glob("*.png")):
        rows = [
            {"class": name, "iou": "", "status": "static_validation_dataset_missing"}
            for name in CHANNEL_NAMES
        ]
        rows.append({"class": "Mean", "iou": "", "status": "static_validation_dataset_missing"})
        pd.DataFrame(rows).to_csv(csv_path, index=False)
        write_iou_latex(
            tex_path,
            rows,
            note="IoU was not computed because data/dataset/static_dataset/validation is not populated.",
        )
        ctx.manifest["notes"].append("Segmentation IoU table is a placeholder: static validation data is missing.")
        register_outputs(ctx, csv_path, tex_path)
        return

    from training.evaluate_model import run_evaluation

    iou_per_class, overall_iou, num_classes = run_evaluation(
        checkpoint_path=str(ctx.paths["segmentation_model_checkpoint"]),
        data_prefix=str(ctx.paths["static_dataset"]),
        batch_size=int(ctx.pub["training_hyperparameters"]["batch_size"]),
        device=ctx.device,
    )

    rows = [
        {"class": CHANNEL_NAMES[index], "iou": float(iou_per_class[index]), "status": "computed"}
        for index in range(num_classes)
    ]
    rows.append({"class": "Mean", "iou": float(overall_iou), "status": "computed"})
    pd.DataFrame(rows).to_csv(csv_path, index=False)
    write_iou_latex(tex_path, rows)
    register_outputs(ctx, csv_path, tex_path)


def write_iou_latex(path: Path, rows: list[dict[str, Any]], note: str | None = None) -> None:
    lines = [
        r"% Auto-generated by publication.generate_outputs",
        r"\begin{table}[htbp]",
        r"\centering",
        r"\caption{Segmentation intersection-over-union on the validation split.}",
        r"\label{tab:segmentation_iou}",
        r"\begin{tabular}{lr}",
        r"\toprule",
        r"Class & IoU \\",
        r"\midrule",
    ]
    for row in rows:
        value = row["iou"]
        value_text = r"\textit{n/a}" if value == "" else f"{float(value):.4f}"
        lines.append(f"{latex_escape(row['class'])} & {value_text} \\\\")
    if note:
        lines += [
            r"\midrule",
            rf"\multicolumn{{2}}{{p{{0.72\linewidth}}}}{{\footnotesize {latex_escape(note)}}} \\",
        ]
    lines += [r"\bottomrule", r"\end{tabular}"]
    lines += [r"\end{table}", ""]
    path.write_text("\n".join(lines), encoding="utf-8")


def remember_iou_status(ctx: Context, csv_path: Path) -> None:
    if not csv_path.is_file():
        return
    df = pd.read_csv(csv_path)
    statuses = set(df.get("status", pd.Series(dtype=str)).dropna())
    if "static_validation_dataset_missing" in statuses:
        ctx.manifest["notes"].append("Segmentation IoU table is a placeholder: static validation data is missing.")


def select_segmentation_examples(ctx: Context) -> list[ExampleFrame]:
    cfg = ctx.pub["segmentation_examples"]
    mask_subdir = ctx.pub["mask_subdir"]
    trajectories = sorted(p for p in ctx.trajectory_root.iterdir() if p.is_dir() and p.name.startswith("trajectory_"))
    trajectories = trajectories[: int(cfg["candidate_trajectories"])]
    frame_ids = [f"{int(frame):08d}" for frame in cfg["candidate_frames"]]

    candidates: list[tuple[ExampleFrame, dict[str, float]]] = []
    for trajectory in trajectories:
        for frame in frame_ids:
            mask_path = trajectory / mask_subdir / f"{frame}.pt"
            rgb_path = trajectory / "rgb" / f"{frame}.png"
            if mask_path.is_file() and rgb_path.is_file():
                scores = score_mask(mask_path)
                candidates.append((ExampleFrame("", trajectory.name, frame, rgb_path, mask_path), scores))

    if not candidates:
        raise FileNotFoundError(f"No cached predicted masks found under {ctx.trajectory_root}")

    selectors = [
        ("hold_short", "hold_short"),
        ("centerline", "centerline"),
        ("pavement", "pavement"),
        ("mixed", "mixed"),
    ]
    selected: list[ExampleFrame] = []
    used = set()
    for role, score_key in selectors:
        ranked = sorted(candidates, key=lambda item: item[1][score_key], reverse=True)
        for example, _scores in ranked:
            key = (example.trajectory, example.frame)
            if key not in used:
                selected.append(ExampleFrame(role, example.trajectory, example.frame, example.rgb_path, example.mask_path))
                used.add(key)
                break

    for example, _scores in candidates:
        if len(selected) >= int(cfg["num_rows"]):
            break
        key = (example.trajectory, example.frame)
        if key not in used:
            selected.append(ExampleFrame("additional", example.trajectory, example.frame, example.rgb_path, example.mask_path))
            used.add(key)

    selected = selected[: int(cfg["num_rows"])]
    ctx.manifest["selected_segmentation_examples"] = [
        {
            "role": example.role,
            "trajectory": example.trajectory,
            "frame": example.frame,
            "rgb": str(example.rgb_path),
            "mask": str(example.mask_path),
        }
        for example in selected
    ]
    return selected


def score_mask(path: Path) -> dict[str, float]:
    mask = load_mask(path).numpy()
    means = mask.mean(axis=(1, 2))
    binary = mask > 0.5
    mixed = float(np.logical_or(binary[0], binary[1]).mean() + 2.0 * np.logical_and(binary[0], binary[1]).mean())
    return {
        "hold_short": float(means[0]),
        "centerline": float(means[1]),
        "pavement": float(means[2]),
        "mixed": mixed,
    }


def render_segmentation_examples(ctx: Context, examples: list[ExampleFrame]) -> None:
    pdf_path = ctx.figures_dir / "segmentation_examples_for_paper_smaller.pdf"
    png_path = ctx.figures_dir / "segmentation_examples_for_paper_smaller.png"
    if skip_existing(ctx, pdf_path, png_path):
        register_outputs(ctx, pdf_path, png_path)
        return

    panel_height = int(ctx.pub["segmentation_examples"]["panel_height"])
    fig, axes = plt.subplots(len(examples), 4, figsize=(7.2, 1.7 * len(examples)), squeeze=False)

    for row, example in enumerate(examples):
        rgb = load_rgb(example.rgb_path, target_height=panel_height)
        mask = resize_mask(load_mask(example.mask_path).numpy(), target_height=panel_height)

        axes[row, 0].imshow(rgb)
        axes[row, 0].set_ylabel(example.trajectory.replace("trajectory_", "traj "), fontsize=7)
        for col, channel_name in enumerate(CHANNEL_NAMES, start=1):
            axes[row, col].imshow(mask[col - 1] > 0.5, cmap="gray", vmin=0, vmax=1)
            if row == 0:
                axes[row, col].set_title(channel_name, fontsize=8)
        if row == 0:
            axes[row, 0].set_title("RGB", fontsize=8)

    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])

    fig.tight_layout(pad=0.25)
    save_figure(fig, pdf_path, png_path)
    register_outputs(ctx, pdf_path, png_path)


def render_pca_reconstruction(ctx: Context) -> None:
    pdf_path = ctx.figures_dir / "pca_reconstruction.pdf"
    png_path = ctx.figures_dir / "pca_reconstruction.png"

    cfg = ctx.pub["pca_reconstruction"]
    mask_path = (
        ctx.trajectory_root
        / cfg["trajectory"]
        / ctx.pub["mask_subdir"]
        / f"{int(cfg['frame']):08d}.pt"
    )
    if not mask_path.is_file():
        mask_path = first_mask_path(ctx)

    pca = np.load(ctx.paths["pca_artifact"])
    downsample_factor = int(pca["downsample_factor"])
    pooling = str(pca["pooling"])
    model_type = str(pca["model_type"]) if "model_type" in pca.files else "pca"
    if model_type != "pca":
        raise ValueError(f"PCA reconstruction expects model_type='pca', got {model_type!r}")
    k_values = [int(k) for k in cfg["k_values"] if 1 <= int(k) <= pca["Vt"].shape[0]]

    ctx.manifest["pca_reconstruction"] = {
        "artifact": str(ctx.paths["pca_artifact"]),
        "mask": str(mask_path),
        "k_values": k_values,
        "downsample_factor": downsample_factor,
        "pooling": pooling,
        "model_type": model_type,
    }

    if skip_existing(ctx, pdf_path, png_path):
        pca.close()
        register_outputs(ctx, pdf_path, png_path)
        return

    mask = load_pca_mask(mask_path)
    channels, height, width = mask.shape
    original = downsample_pca_mask(mask, downsample_factor, pooling)
    mean = pca["mean"].astype(np.float64)
    components = pca["Vt"].astype(np.float64)

    h = height // downsample_factor
    w = width // downsample_factor
    selected_ks = {int(load_json(ctx.paths["best_config"])["params"]["k"])}
    panels = [("Observed", original.reshape(channels, h, w))]

    centered = original - mean
    for k in k_values:
        reconstructed = (centered @ components[:k].T @ components[:k]) + mean
        title = fr"$k={k}$" + (r"$^{\star}$" if k in selected_ks else "")
        panels.append((title, reconstructed.reshape(channels, h, w)))

    with plt.rc_context(PCA_RC):
        n_cols = len(panels)
        fig_width = 10.0
        cell_size = (fig_width - 1.2) / n_cols
        fig = plt.figure(figsize=(fig_width, cell_size + 0.4))
        grid = fig.add_gridspec(2, n_cols, height_ratios=[1.0, 0.30], hspace=0.10, wspace=0.05)

        for col, (title, mask) in enumerate(panels):
            ax = fig.add_subplot(grid[0, col])
            ax.imshow(colorize_mask(mask), interpolation="nearest", aspect="equal")
            ax.set_title(title)
            ax.set_xticks([])
            ax.set_yticks([])

        legend_ax = fig.add_subplot(grid[1, :])
        legend_ax.axis("off")
        handles = [
            plt.Line2D(
                [0],
                [0],
                marker="s",
                color="w",
                markerfacecolor=tuple(CHANNEL_COLORS[index]),
                markeredgecolor="black",
                markeredgewidth=0.4,
                markersize=10,
                label=PCA_CLASS_NAMES[index],
            )
            for index in range(len(PCA_CLASS_NAMES))
        ]
        legend_ax.legend(
            handles=handles,
            loc="center",
            ncol=len(PCA_CLASS_NAMES),
            frameon=False,
            handletextpad=0.5,
            columnspacing=1.5,
        )

        save_pdf_png(fig, pdf_path)
    pca.close()

    register_outputs(ctx, pdf_path, png_path)


def aggregate_tracking_outputs(ctx: Context) -> None:
    targets = [
        ctx.figures_dir / "multi_traj_error_timeseries_combined-aiaa-format.pdf",
        ctx.figures_dir / "multi_traj_error_timeseries_combined-aiaa-format.png",
        ctx.tables_dir / "multi_traj_error_summary.tex",
        ctx.tables_dir / "multi_traj_error_summary.csv",
    ]
    aggregate_dir = ctx.work_dir / "multi_trajectory"
    ctx.manifest["tracking_aggregate_dir"] = str(aggregate_dir)
    if skip_existing(ctx, *targets):
        register_outputs(ctx, *targets)
        return

    from calibration.aggregate_multi_trajectory_calibration import aggregate

    aggregate(
        ctx.batch_dir,
        output_dir=aggregate_dir,
        trajectory_root=ctx.trajectory_root,
    )

    copies = [
        (
            aggregate_dir / "multi_traj_error_timeseries_combined-aiaa-format.pdf",
            ctx.figures_dir / "multi_traj_error_timeseries_combined-aiaa-format.pdf",
        ),
        (
            aggregate_dir / "multi_traj_error_timeseries_combined-aiaa-format.png",
            ctx.figures_dir / "multi_traj_error_timeseries_combined-aiaa-format.png",
        ),
        (aggregate_dir / "multi_traj_error_summary.tex", ctx.tables_dir / "multi_traj_error_summary.tex"),
        (aggregate_dir / "multi_traj_error_summary.csv", ctx.tables_dir / "multi_traj_error_summary.csv"),
    ]
    copy_outputs(copies)
    register_outputs(ctx, *(target for _source, target in copies))


def render_tracking_examples_panel(ctx: Context) -> None:
    step = int(ctx.pub["tracking_examples"]["step"])
    pdf_path = ctx.figures_dir / f"tracking_examples_step_{step:04d}.pdf"
    png_path = ctx.figures_dir / f"tracking_examples_step_{step:04d}.png"
    worst_case, best_case = select_tracking_examples(ctx, step)
    ctx.manifest["tracking_examples"] = {
        "requested_step": step,
        "failure": summarize_selection(worst_case),
        "success": summarize_selection(best_case),
    }
    if skip_existing(ctx, pdf_path, png_path):
        register_outputs(ctx, pdf_path, png_path)
        return

    examples = [worst_case, best_case]
    airport = load_airport(ctx.paths["airport_pkl"])
    plane_marker = load_plane_marker(ctx.repo_root / "assets" / "airplane.svg")

    with plt.rc_context(LATEX_RC):
        fig, axes = plt.subplots(2, 4, figsize=(10.0, 3.05))
        for row, example in enumerate(examples):
            trajectory_dir = ctx.trajectory_root / example["run_dir"].name
            frame = int(example["step"])
            metadata = pd.read_csv(trajectory_dir / "metadata.csv")
            metadata_row = metadata.iloc[frame]
            rgb_path = trajectory_dir / "rgb" / f"{frame:08d}.png"
            mask_path = trajectory_dir / ctx.pub["mask_subdir"] / f"{frame:08d}.pt"

            rgb_image = np.asarray(Image.open(rgb_path).convert("RGB"))
            observed_mask = (load_mask(mask_path) > 0.5).float().numpy()
            expected_mask = render_expected_mask(airport, metadata, example["metrics"])

            axes[row, 0].imshow(rgb_image)
            axes[row, 1].imshow(colorize_mask(observed_mask), interpolation="nearest")
            axes[row, 2].imshow(colorize_mask(expected_mask), interpolation="nearest")
            draw_airport_position_panel(
                axes[row, 3],
                airport=airport,
                marker_path=plane_marker,
                metrics=example["metrics"],
                metadata_row=metadata_row,
                step=frame,
            )

        titles = ["Camera image", "Observed segmentation", "Expected segmentation", "Estimated position"]
        for ax, title in zip(axes[0], titles, strict=True):
            ax.set_title(title)
        for ax in axes[:, :3].ravel():
            ax.set_xticks([])
            ax.set_yticks([])
            ax.axis("off")

        apply_tracking_panel_layout(fig)
        save_pdf_png(fig, pdf_path)

    register_outputs(ctx, pdf_path, png_path)


def write_manifest(ctx: Context) -> None:
    path = ctx.work_dir / "publication_outputs_manifest.json"
    path.write_text(json.dumps(ctx.manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def remove_excluded_calibration_outputs(ctx: Context) -> None:
    patterns = [
        "calibration_concept*",
        "calibration_recalibration_comparison*",
        "calibration_triptych*",
        "multi_traj_calibration*",
        "per_timestep_coverage*",
        "recalibration*",
    ]
    removed: list[str] = []
    for directory in [ctx.figures_dir, ctx.tables_dir]:
        for pattern in patterns:
            for path in directory.glob(pattern):
                if path.is_file():
                    path.unlink()
                    removed.append(str(path))
    if removed:
        ctx.manifest["removed_excluded_calibration_outputs"] = removed


def load_pca_mask(path: Path) -> torch.Tensor:
    mask = torch.load(path, map_location="cpu", weights_only=True)
    if mask.shape[0] == 5:
        return reduce_to_predicted_channels(mask)
    if mask.shape[0] != 3:
        raise ValueError(f"Expected 3- or 5-channel mask, got shape {tuple(mask.shape)}")
    return mask


def downsample_pca_mask(mask: torch.Tensor, downsample_factor: int, pooling: str) -> np.ndarray:
    """Match VisualTaxiULI plotting/visualize_pca_reconstruction.py."""
    if pooling == "soft":
        if downsample_factor > 1:
            _, height, width = mask.shape
            target = (height // downsample_factor, width // downsample_factor)
            mask = F.adaptive_avg_pool2d(mask.float().unsqueeze(0), target).squeeze(0)
    elif pooling == "max":
        mask = (mask > 0.5).float()
        if downsample_factor > 1:
            mask = F.max_pool2d(mask, kernel_size=downsample_factor, stride=downsample_factor)
    else:
        raise ValueError(f"Unknown pooling: {pooling!r}")
    return mask.numpy().flatten().astype(np.float64)


def load_mask(path: Path) -> torch.Tensor:
    mask = torch.load(path, map_location="cpu", weights_only=True)
    if mask.shape[0] == 5:
        mask = reduce_to_predicted_channels(mask)
    return mask.float().clamp(0.0, 1.0)


def load_rgb(path: Path, target_height: int) -> Image.Image:
    image = Image.open(path).convert("RGB")
    width = round(image.width * target_height / image.height)
    return image.resize((width, target_height), Image.Resampling.BILINEAR)


def resize_mask(mask: np.ndarray, target_height: int) -> np.ndarray:
    tensor = torch.from_numpy(mask).float().unsqueeze(0)
    _, _, height, width = tensor.shape
    target_width = round(width * target_height / height)
    return F.interpolate(tensor, size=(target_height, target_width), mode="nearest").squeeze(0).numpy()


def colorize_mask(mask: np.ndarray) -> np.ndarray:
    mask = np.clip(mask, 0.0, 1.0)
    overlay = np.einsum("chw,cd->hwd", mask, CHANNEL_COLORS)
    return np.clip(overlay, 0.0, 1.0)


def first_mask_path(ctx: Context) -> Path:
    for trajectory in sorted(p for p in ctx.trajectory_root.iterdir() if p.is_dir()):
        masks = sorted((trajectory / ctx.pub["mask_subdir"]).glob("*.pt"))
        if masks:
            return masks[0]
    raise FileNotFoundError(f"No masks found under {ctx.trajectory_root}")


def save_figure(fig: plt.Figure, pdf_path: Path, png_path: Path) -> None:
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, dpi=300, bbox_inches="tight")
    plt.close(fig)


def copy_outputs(copies: list[tuple[Path, Path]]) -> None:
    for source, target in copies:
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)


def select_tracking_examples(ctx: Context, step: int) -> tuple[dict[str, Any], dict[str, Any]]:
    selections = []
    for run_dir in valid_run_dirs(ctx.batch_dir):
        metrics = pd.read_csv(run_dir / "per_step_metrics.csv")
        selected = metrics.loc[metrics["step"] == step]
        if selected.empty:
            selected = metrics.iloc[[min(step - 1, len(metrics) - 1)]]
        row = selected.iloc[0].to_dict()
        selections.append({"run_dir": run_dir, "metrics": row, "step": int(row["step"])})

    if len(selections) < 2:
        raise ValueError(f"Need at least two completed runs in {ctx.batch_dir} for tracking examples panel.")

    worst_case = max(selections, key=lambda item: item["metrics"]["error_norm"])
    best_case = min(selections, key=lambda item: item["metrics"]["error_norm"])
    return worst_case, best_case


def summarize_selection(selection: dict[str, Any]) -> dict[str, Any]:
    metrics = selection["metrics"]
    return {
        "trajectory": selection["run_dir"].name,
        "step": int(metrics["step"]),
        "position_error_m": float(metrics["error_norm"]),
    }


def load_airport(path: Path) -> Any:
    import data_generation.helpers as helpers

    sys.modules.setdefault("helpers", helpers)
    with path.open("rb") as handle:
        return pickle.load(handle)


def load_plane_marker(path: Path):
    _paths, attributes = svg2paths(path)
    marker_path = parse_path(attributes[0]["d"])
    marker_path.vertices -= marker_path.vertices.mean(axis=0)
    return marker_path


def render_expected_mask(airport: Any, metadata: pd.DataFrame, metrics: dict[str, Any]) -> np.ndarray:
    frame = int(metrics["step"])
    row = metadata.iloc[frame]
    camera = extract_camera_metadata(metadata)

    width = int(row.get("sim/graphics/view/window_width", 1920))
    height = int(row.get("sim/graphics/view/window_height", 1080))
    view = view_matrix(
        local_x=float(metrics["estimate_x"]),
        local_y=float(row["sim/flightmodel/position/local_y"]),
        local_z=float(metrics["estimate_z"]),
        phi=float(row["sim/flightmodel/position/phi"]),
        theta=float(row["sim/flightmodel/position/theta"]),
        psi=float(row["sim/flightmodel/position/psi"]),
        acf=camera["acf_matrix"],
    )
    rendered = render_segmentation_batch(
        airport,
        width=width,
        height=height,
        projection_matrices=[camera["projection_matrix"]],
        view_matrices=[view],
    )
    return reduce_to_predicted_channels(rendered)[0].float().numpy()


def draw_airport_position_panel(
    ax: plt.Axes,
    *,
    airport: Any,
    marker_path,
    metrics: dict[str, Any],
    metadata_row: pd.Series,
    step: int,
) -> None:
    estimate = np.array([float(metrics["estimate_x"]), float(metrics["estimate_z"])])
    covariance = np.array(
        [
            [float(metrics["cov_xx"]), float(metrics["cov_xz"])],
            [float(metrics["cov_xz"]), float(metrics["cov_zz"])],
        ],
        dtype=np.float64,
    )
    truth = np.array(
        [
            float(metadata_row["sim/flightmodel/position/local_x"]),
            float(metadata_row["sim/flightmodel/position/local_y"]),
            float(metadata_row["sim/flightmodel/position/local_z"]),
            float(metadata_row["sim/flightmodel/position/psi"]),
        ],
        dtype=np.float64,
    )

    center_x = 0.5 * (estimate[0] + truth[0])
    center_z = 0.5 * (estimate[1] + truth[2])
    xlim = (center_x - TRACKING_PANEL_ZOOM_HALF_X, center_x + TRACKING_PANEL_ZOOM_HALF_X)
    zlim = (center_z + TRACKING_PANEL_ZOOM_HALF_Z, center_z - TRACKING_PANEL_ZOOM_HALF_Z)

    ax.invert_yaxis()
    plot_pavement(airport.pavement_records, ax)
    plot_runways(airport.runway_records, ax)
    plot_lines(airport.line_records, ax)
    ax.autoscale_view()

    covariance = regularize_covariance(covariance)
    colors = ["#187171", "#2a8b8b", "#5DB3B3"]
    contours = compute_confidence_region_contours(estimate, covariance, [0.68, 0.95, 0.99])
    for contour, color in zip(contours, colors, strict=True):
        ax.plot(contour[0], contour[1], color=color, linewidth=0.8, alpha=0.8)

    ax.plot(estimate[0], estimate[1], "#0A5C5C", marker="o", markersize=8, linestyle="None", zorder=10)
    gt_marker = marker_path.transformed(matplotlib.transforms.Affine2D().rotate_deg(-truth[3] + 180))
    ax.plot(truth[0], truth[2], color="black", marker=gt_marker, markersize=20, linestyle="None", zorder=12)

    ax.set_xlim(xlim)
    ax.set_ylim(zlim)
    ax.set_aspect("equal")
    ax.set_facecolor("#e8e8e8")
    ax.set_xlabel("")
    ax.set_ylabel("")
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for spine in ax.spines.values():
        spine.set_visible(False)

    legend_handles = [
        Line2D([0], [0], marker=marker_path, color="black", markersize=8, linestyle="None", label="GT"),
        Line2D([0], [0], marker="o", color="#0A5C5C", markersize=4, linestyle="None", label="UKF mean"),
        Line2D([0], [0], color="#5DB3B3", linewidth=0.8, label=r"68/95/99\% conf."),
    ]
    ax.legend(handles=legend_handles, loc="upper left", fontsize=6, frameon=False, handletextpad=0.4, borderaxespad=0.3)


def regularize_covariance(covariance: np.ndarray) -> np.ndarray:
    eigenvalues, eigenvectors = np.linalg.eigh(covariance)
    eigenvalues = np.maximum(eigenvalues, 1.0)
    return eigenvectors @ np.diag(eigenvalues) @ eigenvectors.T


def apply_tracking_panel_layout(fig: plt.Figure) -> None:
    fig_w, fig_h = 10.0, 3.05
    left, right, top, bottom = 0.02, 0.99, 0.92, 0.02
    gap_in = 0.05
    n_cols, n_rows = 4, 2
    inner_w = (right - left) - (n_cols - 1) * gap_in / fig_w
    inner_h = (top - bottom) - (n_rows - 1) * gap_in / fig_h
    wspace = (gap_in / fig_w) / (inner_w / n_cols)
    hspace = (gap_in / fig_h) / (inner_h / n_rows)
    fig.subplots_adjust(left=left, right=right, top=top, bottom=bottom, wspace=wspace, hspace=hspace)


if __name__ == "__main__":
    main()
