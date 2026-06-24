#!/usr/bin/env python3
"""
Per-timestep calibration across many PF runs: at each t, pool N trajectories'
(mean, cov, GT) and compute one calibration curve (same rule as compute_calibration).

--check-only + --trajectory_root: verify inputs; keep trajectories matching the majority length, skip others (NOTE on stderr).
--print-valid-dirs: print one absolute path per line (stdout) for use by batch shell; messages on stderr.
--batch_output_dir: read each run's calibration_results/raw_calibration_data.json, aggregate, plot.
--output_dir: optional directory to write multi_trajectory_calibration outputs (default: <batch_output_dir>/multi_trajectory_calibration).

Also writes merged error-vs-time plots (mean ± std across runs at each timestep): position (L2), cross-track,
and along-track. The cross/along decomposition is in the centerline (track) frame: the world-frame error
is rotated by the centerline heading (psi - he) loaded from metadata.csv's `centerline_heading` column,
converted to radians before being passed to the rotation. Pass --trajectory_root so metadata.csv can
supply centerline_heading per timestep.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from calibration.calibration_utils import compute_calibration
from calibration.plot_style import (
    LATEX_RC,
    MANUSCRIPT_RC,
    PASTEL_BLUE_DARK,
    PASTEL_BLUE_LIGHT,
    save_pdf_png_native,
)
from matplotlib.lines import Line2D

CENTERLINE_HEADING_COL = "centerline_heading"  # degrees in metadata.csv; rotated to radians before use

# Backwards-compatible aliases for downstream imports (e.g., aggregate_bimodal_error_figure).
_AIAA_RC = LATEX_RC
_PASTEL_BLUE_DARK = PASTEL_BLUE_DARK
_PASTEL_BLUE_LIGHT = PASTEL_BLUE_LIGHT

PERCENTILES = list(range(5, 96, 5))           # [5, 10, 15, ..., 95]
BAND_PAIRS = [(5, 95), (10, 90), (15, 85), (20, 80), (25, 75),
              (30, 70), (35, 65), (40, 60), (45, 55)]
BAND_ALPHAS = np.linspace(0.10, 0.30, 9)
# Floor used when a panel is drawn on a log y-scale to avoid log(0) on
# percentile bands that can dip below the filter's precision floor.
LOG_FLOOR_M = 1e-3

# In-figure callout on the *top* error panel: ``inset_axes`` in axes fractions
# ``(x0, y0, width, height)`` — lower-left corner of the inset, in ``ax_top``
# transAxes.  Placed at the **top-right** of the panel with a small margin.
ERROR_DENSITY_CAPTION_BOX_WH = (0.365, 0.355)  # width, height (bit wider for right padding)
ERROR_DENSITY_CAPTION_BOX_MARGIN = (0.02, 0.04)  # from right edge, from top
ERROR_DENSITY_CAPTION_FONTSIZE_AIAA = 7.0
ERROR_DENSITY_CAPTION_FONTSIZE_STANDARD = 7.8

def _percentile_band_caption_lines() -> tuple[str, str]:
    """Outer- and inner-band text lines (after the Median/Mean legend)."""
    nd = "\u2013"
    return (
        f"Outer band: 5th{nd}95th percentiles.",
        "Inner bands: 5 pts per tail (90%, ..., 10%).",
    )


def _percentile_band_caption_lines_pgf() -> tuple[str, str, str]:
    """Outer + inner band lines for PGF: inner split across two lines so Overleaf
    does not cram the closing parenthesis against the box edge."""
    return (
        r"Outer band: 5th--95th percentiles.",
        r"Inner bands: 5 pts per tail",
        r"(90\%, \ldots, 10\%).",
    )


def _add_error_density_caption_and_legend(
    ax: plt.Axes,
    *,
    fontsize: float,
    median_lw: float,
    mean_lw: float,
) -> None:
    """Median/Mean legend in the lower-left corner of the given (bottom) panel."""
    handles = [
        Line2D([0], [0], color=PASTEL_BLUE_DARK, linewidth=median_lw, linestyle="-"),
        Line2D([0], [0], color=PASTEL_BLUE_DARK, linewidth=mean_lw, linestyle="--"),
    ]
    ax.legend(
        handles,
        ["Median", "Mean"],
        loc="lower left",
        ncol=1,
        frameon=False,
        fontsize=fontsize,
        handlelength=1.8,
        handletextpad=0.5,
    )


def _p_idx(p: int) -> int:
    return (p - 5) // 5


def _draw_density_panel(
    ax: plt.Axes,
    t: np.ndarray,
    mean: np.ndarray,
    pct: np.ndarray,
    *,
    median_lw: float,
    mean_lw: float,
    log_y: bool = False,
) -> None:
    """Shared band + median + mean drawing used by the combined 3x1 plot.

    When ``log_y`` is True, all values are clamped to ``LOG_FLOOR_M`` before
    drawing and the axis is switched to a log y-scale (used for non-negative
    quantities like the L2 position error)."""
    pct_draw = np.maximum(pct, LOG_FLOOR_M) if log_y else pct
    mean_draw = np.maximum(mean, LOG_FLOOR_M) if log_y else mean
    for (lo_p, hi_p), alpha in zip(BAND_PAIRS, BAND_ALPHAS):
        ax.fill_between(
            t, pct_draw[_p_idx(lo_p)], pct_draw[_p_idx(hi_p)],
            color=PASTEL_BLUE_DARK, alpha=float(alpha), lw=0,
        )
    ax.plot(
        t, pct_draw[_p_idx(50)], color=PASTEL_BLUE_DARK, lw=median_lw, zorder=4,
    )
    ax.plot(
        t, mean_draw, color=PASTEL_BLUE_DARK, lw=mean_lw, linestyle="--",
        zorder=4,
    )
    ax.set_xlim(float(t.min()), float(t.max()))
    if log_y:
        ax.set_yscale("log")


def _save_aiaa_density_timeseries_panels(
    t: np.ndarray,
    series: list[tuple[np.ndarray, np.ndarray, str, str, bool]],
    _n_runs: int,
    out_base: Path,
) -> None:
    """Manuscript-styled 3x1 stacked panels: top panel inset with band caption
    and Median/Mean line legend (no separate right-side legend). Times + stix,
    bold titles, constrained_layout."""
    with plt.rc_context(MANUSCRIPT_RC):
        fig, axes = plt.subplots(
            len(series), 1, figsize=(10.0, 8.0), sharex=True,
            constrained_layout=True,
        )
        fig.set_constrained_layout_pads(hspace=0.1)
        for ax, (mean_arr, pct_arr, ylabel, title, log_y) in zip(axes, series):
            _draw_density_panel(
                ax, t, mean_arr, pct_arr,
                median_lw=1.2, mean_lw=0.8, log_y=log_y,
            )
            ax.set_ylabel(ylabel)
            ax.set_title(title)
        axes[-1].set_xlabel("Time (s)")

        _add_error_density_caption_and_legend(
            axes[-1],
            fontsize=ERROR_DENSITY_CAPTION_FONTSIZE_AIAA,
            median_lw=1.2,
            mean_lw=0.8,
        )
        save_pdf_png_native(fig, out_base)


_PGFPLOTS_PREAMBLE = (
    r"""% Compile standalone with `pdflatex`, or \input{} into an AIAA paper.
\documentclass[border=2pt]{standalone}
\usepackage{tikz}
\usetikzlibrary{calc}
\usepackage{pgfplots}
\usepgfplotslibrary{groupplots,fillbetween}
\pgfplotsset{compat=1.18}
\definecolor{pastelBlueDark}{RGB}{58,107,165}
\definecolor{pastelBlueLight}{RGB}{130,170,210}
\begin{document}
"""
)


def _coords(xs: np.ndarray, ys: np.ndarray) -> str:
    return " ".join(f"({x:.6g},{y:.6g})" for x, y in zip(xs, ys))


def _pgfplots_density_panel_body(
    t: np.ndarray,
    mean: np.ndarray,
    pct: np.ndarray,
    emit_legend: bool,
    log_y: bool,
) -> list[str]:
    """\\addplot lines for one density panel. Percentile bands omit legend
    entries; only the panel with ``emit_legend`` wires Median and Mean into the
    legend host."""
    pct_draw = np.maximum(pct, LOG_FLOOR_M) if log_y else pct
    mean_draw = np.maximum(mean, LOG_FLOOR_M) if log_y else mean
    body: list[str] = []
    for (lo_p, hi_p), alpha in zip(BAND_PAIRS, BAND_ALPHAS):
        lo_name = f"q{lo_p:02d}"
        hi_name = f"q{hi_p:02d}"
        body.append(rf"\addplot[draw=none, name path={hi_name}, forget plot] coordinates {{")
        body.append("  " + _coords(t, pct_draw[_p_idx(hi_p)]))
        body.append(r"};")
        body.append(rf"\addplot[draw=none, name path={lo_name}, forget plot] coordinates {{")
        body.append("  " + _coords(t, pct_draw[_p_idx(lo_p)]))
        body.append(r"};")
        fill_opts = (
            rf"\addplot[fill=pastelBlueDark, fill opacity={float(alpha):.3f}, draw=none, forget plot"
        )
        body.append(
            rf"{fill_opts}] fill between[of={hi_name} and {lo_name}];"
        )
    median_opts = "pastelBlueDark, line width=1.2pt"
    if not emit_legend:
        median_opts += ", forget plot"
    body.append(rf"\addplot[{median_opts}] coordinates {{")
    body.append("  " + _coords(t, pct_draw[_p_idx(50)]))
    body.append(r"};")
    if emit_legend:
        body.append(r"\addlegendentry{Median}")
    mean_opts = "pastelBlueDark, dashed, line width=0.8pt"
    if not emit_legend:
        mean_opts += ", forget plot"
    body.append(rf"\addplot[{mean_opts}] coordinates {{")
    body.append("  " + _coords(t, mean_draw))
    body.append(r"};")
    if emit_legend:
        body.append(r"\addlegendentry{Mean}")
    return body


def _write_pgfplots_density_timeseries_panels(
    t: np.ndarray,
    series: list[tuple[np.ndarray, np.ndarray, str, str, bool]],
    _n_runs: int,
    out_path: Path,
) -> None:
    """3-row groupplot matching the matplotlib AIAA figure: no external legend;
    top-panel inset with Median/Mean line handles plus outer/inner band lines.

    Each ``series`` entry is ``(mean, pct, ylabel, title, log_y)``; ``log_y``
    panels get ``ymode=log`` plus a small positive floor on plotted values."""
    lines: list[str] = [_PGFPLOTS_PREAMBLE, r"\begin{tikzpicture}"]
    lines.append(r"\begin{groupplot}[")
    lines.append(
        rf"  group style={{group size=1 by {len(series)}, vertical sep=0.7cm, "
        r"xticklabels at=edge bottom, xlabels at=edge bottom},"
    )
    lines.append(r"  width=10cm, height=3.6cm,")
    lines.append(rf"  xmin={float(t.min()):.6g}, xmax={float(t.max()):.6g},")
    lines.append(r"  axis y line=left, axis x line=bottom,")
    lines.append(r"  axis line style={line width=0.5pt},")
    lines.append(r"  tick align=inside,")
    lines.append(r"  every tick/.append style={line width=0.5pt},")
    lines.append(r"  label style={font=\footnotesize},")
    lines.append(r"  tick label style={font=\scriptsize},")
    lines.append(r"  title style={font=\footnotesize\bfseries},")
    lines.append(r"  legend cell align=left,")
    lines.append(
        r"  legend style={font=\scriptsize, draw=none, fill=none, cells={anchor=west}},"
    )
    lines.append(r"]")
    last = len(series) - 1
    outer_tex, inner_a, inner_b = _percentile_band_caption_lines_pgf()

    def _latexify_label(s: str) -> str:
        # In pdfLaTeX OT1 text mode, a literal "|" maps to em-dash "—".
        # Substitute the LaTeX text-mode vertical bar instead. Matplotlib labels
        # use the same series tuple but render the literal "|" correctly via
        # the Unicode font, so this substitution only happens in the PGFPlots
        # writer.
        return s.replace("|", r"\textbar{}")

    for k, (mean_arr, pct_arr, ylabel, title, log_y) in enumerate(series):
        opts = [
            f"ylabel={{{_latexify_label(ylabel)}}}",
            f"title={{{_latexify_label(title)}}}",
        ]
        if log_y:
            opts.append(r"ymode=log")
        if k == last:
            opts.append(r"xlabel={Time (s)}")
        lines.append(rf"\nextgroupplot[{', '.join(opts)}]")
        lines.extend(
            _pgfplots_density_panel_body(
                t, mean_arr, pct_arr,
                emit_legend=False,
                log_y=log_y,
            )
        )
    lines.append(r"\end{groupplot}")
    lines.append(
        r"\node["
        r"anchor=north east, inner sep=4.2pt, outer sep=0pt, "
        r"fill=white, fill opacity=0.96, draw=gray!72, line width=0.45pt, "
        r"rounded corners=2pt"
        r"] at ($(group c1r1.north east)+(-0.8mm,-2mm)$) {"
        r"\begin{minipage}{4.68cm}"
        r"\raggedright\fontsize{6.35}{7.65}\selectfont"
        r"\setlength{\tabcolsep}{2pt}"
        r"\begin{tabular}{@{}c@{\hspace{0.22em}}l@{\hspace{0.65em}}"
        r"c@{\hspace{0.22em}}l@{}}"
        r"\tikz[baseline=-0.14ex]\draw[pastelBlueDark,line width=1.05pt] (0,0) -- (0.30,0);"
        r" & Median & "
        r"\tikz[baseline=-0.14ex]\draw[pastelBlueDark,dashed,line width=0.7pt] (0,0) -- (0.30,0);"
        r" & Mean \\"
        r"\end{tabular}\par\vspace{0.80em}"
        + outer_tex
        + r"\par\vspace{0.40em}"
        + inner_a
        + r"\par\vspace{0.15ex}"
        + inner_b
        + r"\end{minipage}"
        + r"};"
    )
    lines.append(r"\end{tikzpicture}")
    lines.append(r"\end{document}")
    out_path.write_text("\n".join(lines) + "\n")


def _track_frame_errors(
    means: list[np.ndarray],
    gts: list[np.ndarray],
    headings_rad: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """World-frame error decomposed in the centerline (track) frame.

    ``headings_rad`` is the per-timestep centerline heading in radians
    (== psi - he, converted from degrees by `_resolve_headings_centerline`).
    """

    def _rotate_world_vec_to_track(vec_world, heading_rad):
        """[x, z] in world -> [cross, along] in track frame.

        Same rotation matrix as `_rotate_diag_to_world` in
        ukf.run_ukf (verified empirically against the rendered
        UKF prior-ellipse for diag(0.01, 100)): index 0 = cross-track,
        index 1 = along-track.
        """
        c, s = np.cos(heading_rad), np.sin(heading_rad)
        R = np.array([[c, s], [-s, c]], dtype=np.float64)
        return R @ vec_world

    magnitude: list[float] = []
    cross: list[float] = []
    along: list[float] = []
    for mean, truth, h in zip(means, gts, headings_rad):
        err = mean - truth
        magnitude.append(float(np.linalg.norm(err)))
        te = _rotate_world_vec_to_track(err, float(h))
        cross.append(float(te[0]))
        along.append(float(te[1]))
    return (
        np.asarray(magnitude, dtype=np.float64),
        np.asarray(cross, dtype=np.float64),
        np.asarray(along, dtype=np.float64),
    )


def _load_headings_centerline_rad(
    run_dir: Path, trajectory_root: Path | None, T: int
) -> np.ndarray:
    """Load centerline heading (psi - he) per timestep from metadata.csv, in radians."""
    if trajectory_root is None:
        sys.exit("ERROR: --trajectory_root is required to load centerline_heading from metadata.csv")
    meta = trajectory_root.resolve() / run_dir.name / "metadata.csv"
    df = pd.read_csv(meta)
    if len(df) < T + 1:
        sys.exit(f"ERROR: {meta} has {len(df)} rows; need >= {T + 1} for timestep alignment")
    return np.deg2rad(
        df[CENTERLINE_HEADING_COL].iloc[1 : 1 + T].to_numpy(dtype=np.float64)
    )


def _resolve_headings_psi(
    raw: dict,
    run_dir: Path,
    trajectory_root: Path | None,
    T: int,
) -> np.ndarray:
    """Resolve per-timestep track headings in radians for recalibration."""
    for key in ("headings_centerline_rad", "headings_psi_rad", "headings_rad"):
        if key in raw:
            headings = np.asarray(raw[key], dtype=np.float64)
            if len(headings) != T:
                sys.exit(f"ERROR: {run_dir.name} {key} has {len(headings)} rows; expected {T}")
            return headings

    for key in ("headings_centerline", "headings_psi"):
        if key in raw:
            headings = np.asarray(raw[key], dtype=np.float64)
            if len(headings) != T:
                sys.exit(f"ERROR: {run_dir.name} {key} has {len(headings)} rows; expected {T}")
            if np.nanmax(np.abs(headings)) > 2 * np.pi:
                return np.deg2rad(headings)
            return headings

    return _load_headings_centerline_rad(run_dir, trajectory_root, T)


def _plot_density_timeseries_panels(
    t: np.ndarray,
    series: list[tuple[np.ndarray, np.ndarray, str, str, bool]],
    _n_runs: int,
    out_base: Path,
) -> None:
    """Standard 3x1 stacked panels: top-panel inset with band caption + median/
    mean legend (no separate right-side legend).

    Each ``series`` entry is ``(mean, pct, ylabel, title, log_y)``; ``log_y``
    switches that panel to a log y-axis (with a small positive floor)."""
    with plt.rc_context(MANUSCRIPT_RC):
        fig, axes = plt.subplots(
            len(series), 1, figsize=(11.0, 7.5), dpi=120, sharex=True,
            constrained_layout=True,
        )
        fig.set_constrained_layout_pads(hspace=0.1)
        for ax, (mean_arr, pct_arr, ylabel, title, log_y) in zip(axes, series):
            _draw_density_panel(
                ax, t, mean_arr, pct_arr,
                median_lw=1.5, mean_lw=1.0, log_y=log_y,
            )
            ax.set_ylabel(ylabel)
            ax.set_title(title)
            ax.grid(True, alpha=0.3, which="both" if log_y else "major")
        axes[-1].set_xlabel("Time (s)")

        _add_error_density_caption_and_legend(
            axes[-1],
            fontsize=ERROR_DENSITY_CAPTION_FONTSIZE_STANDARD,
            median_lw=1.5,
            mean_lw=1.0,
        )
        save_pdf_png_native(fig, out_base)


_CONV_KEY_BY_METRIC: dict[str, dict[str, dict[str, str]]] = {
    "abs_cross_track": {
        "all": {
            "mean":   "final_window_mean_abs_ct",
            "median": "final_window_median_abs_ct",
            "p75":    "final_window_p75_abs_ct",
            "p95":    "final_window_p95_abs_ct",
        },
        "conv": {
            "mean":   "final_window_mean_abs_ct_conv",
            "median": "final_window_median_abs_ct_conv",
            "p75":    "final_window_p75_abs_ct_conv",
            "p95":    "final_window_p95_abs_ct_conv",
        },
    },
    "abs_along_track": {
        "all": {
            "mean":   "final_window_mean_abs_at",
            "median": "final_window_median_abs_at",
            "p75":    "final_window_p75_abs_at",
            "p95":    "final_window_p95_abs_at",
        },
        "conv": {
            "mean":   "final_window_mean_abs_at_conv",
            "median": "final_window_median_abs_at_conv",
            "p75":    "final_window_p75_abs_at_conv",
            "p95":    "final_window_p95_abs_at_conv",
        },
    },
    "position": {
        "all": {
            "mean":   "final_window_mean_pos",
            "median": "final_window_median_pos",
            "p75":    "final_window_p75_pos",
            "p95":    "final_window_p95_pos",
        },
        "conv": {
            "mean":   "final_window_mean_pos_conv",
            "median": "final_window_median_pos_conv",
            "p75":    "final_window_p75_pos_conv",
            "p95":    "final_window_p95_pos_conv",
        },
    },
}

_SUBSETS: list[tuple[str, str]] = [
    ("all", r"{all}"),
    ("conv", r"{converged}"),
]


def _write_error_summary_table(
    out: Path,
    table_series: list[tuple[str, str]],
    n_runs: int,
    convergence: dict,
) -> None:
    """Write last-window absolute-error stats as one merged LaTeX table plus a
    CSV. Per metric, the table reports two rows — \"all\" runs and the
    \"converged\" subset — each giving the cross-run mean, median, 75th, and
    95th percentiles of the per-run trailing-window mean (over the last
    ``convergence['final_window_steps']`` timesteps). The bottom row of the
    LaTeX table reports the convergence rate.

    ``table_series`` entries are ``(csv_key, latex_label)`` selecting which
    metrics to include (lookups go through ``_CONV_KEY_BY_METRIC``)."""
    fw = int(convergence["final_window_steps"])
    thr = float(convergence["convergence_threshold_m"])
    n_conv = int(convergence["n_converged"])
    n_total = int(convergence["n_total"])
    rate_pct = float(convergence["convergence_rate"]) * 100.0

    rows: list[dict] = []
    for csv_key, _label in table_series:
        for subset_name, _ in _SUBSETS:
            keys = _CONV_KEY_BY_METRIC[csv_key][subset_name]
            rows.append({
                "metric": csv_key,
                "subset": subset_name,
                "mean_abs": float(convergence[keys["mean"]]),
                "median_abs": float(convergence[keys["median"]]),
                "p75_abs": float(convergence[keys["p75"]]),
                "p95_abs": float(convergence[keys["p95"]]),
            })
    pd.DataFrame(rows).to_csv(out / "multi_traj_error_summary.csv", index=False)

    s_col = (
        r"S[round-mode=places, round-precision=2, "
        r"table-format=3.2, detect-weight]"
    )

    def _fmt(x: float) -> str:
        return r"{n/a}" if not np.isfinite(x) else f"{x:.4f}"

    lines: list[str] = [
        r"% Auto-generated by calibration/aggregate_multi_trajectory_calibration.py",
        r"% Requires \usepackage{booktabs}, \usepackage{multirow}, and "
        r"\usepackage{siunitx} in the document preamble.",
        r"\begin{table}[htbp]",
        r"\centering",
        (
            rf"\caption{{Multi-trajectory absolute-error summary across "
            rf"$N={n_runs}$ runs. Per metric, the table reports two rows: "
            rf"\texttt{{all}} aggregates over all $N={n_runs}$ runs; "
            rf"\texttt{{converged}} restricts to the runs whose "
            rf"final-timestep $|\mathrm{{pos}}|<{thr:g}$~m. "
            rf"{n_conv} of {n_total} runs converged ({rate_pct:.1f}\%). "
            rf"Each row reports the cross-run mean, median, 75th, and 95th "
            rf"percentiles of the per-run last-{fw}-timestep mean. "
            r"Cross-track and along-track values are computed as "
            r"$|\,\mathrm{error}\,|$ before aggregation so signed errors do "
            r"not cancel; position error is already an L2 norm. All values "
            r"in metres unless otherwise noted.}"
        ),
        r"\label{tab:multi_traj_error_summary}",
        rf"\begin{{tabular}}{{l l {s_col} {s_col} {s_col} {s_col}}}",
        r"\toprule",
        (
            r"{Metric} & {Subset} & {Mean $\downarrow$} & {Median $\downarrow$} "
            r"& {75th pct} & {95th pct} \\"
        ),
        r"\midrule",
    ]

    for i, (csv_key, label) in enumerate(table_series):
        for j, (subset_name, subset_label) in enumerate(_SUBSETS):
            keys = _CONV_KEY_BY_METRIC[csv_key][subset_name]
            row_label = rf"\multirow{{2}}{{*}}{{{label}}}" if j == 0 else ""
            lines.append(
                f"{row_label} & {subset_label} & "
                f"{_fmt(float(convergence[keys['mean']]))} & "
                f"{_fmt(float(convergence[keys['median']]))} & "
                f"{_fmt(float(convergence[keys['p75']]))} & "
                f"{_fmt(float(convergence[keys['p95']]))} \\\\"
            )
        if i < len(table_series) - 1:
            lines.append(r"\midrule")

    lines += [
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ]
    (out / "multi_traj_error_summary.tex").write_text("\n".join(lines) + "\n")


def _write_convergence_summary_table(
    out: Path,
    pos: np.ndarray,
    abs_ct: np.ndarray,
    abs_at: np.ndarray,
    threshold: float,
    final_window: int,
    n_runs: int,
    T: int,
) -> dict:
    """Compute & write the convergence summary.

    A run is "converged" iff ``|pos|(T-1)`` is below ``threshold`` — a
    snapshot at the final timestep, not a trailing-window check. The
    trailing-window mean/median/p75/p95 are still returned (over the last
    ``fw`` timesteps) for the per-metric table rows; that window is
    independent of the convergence criterion.

    Returns a dict of the computed scalars so the caller can echo them to
    stdout for spot-checking."""
    fw = max(1, min(int(final_window), T))
    fw_pos = pos[:, T - fw: T].mean(axis=1)
    fw_ct = abs_ct[:, T - fw: T].mean(axis=1)
    fw_at = abs_at[:, T - fw: T].mean(axis=1)

    final_pos = pos[:, T - 1]
    converged_mask = final_pos < threshold
    n_converged = int(converged_mask.sum())
    rate = float(n_converged) / float(n_runs) if n_runs else 0.0

    fw_pos_c = fw_pos[converged_mask]
    fw_ct_c = fw_ct[converged_mask]
    fw_at_c = fw_at[converged_mask]

    def _agg_mean(a: np.ndarray) -> float:
        return float(a.mean()) if a.size else float("nan")

    def _agg_med(a: np.ndarray) -> float:
        return float(np.median(a)) if a.size else float("nan")

    def _agg_pct(a: np.ndarray, q: float) -> float:
        return float(np.percentile(a, q)) if a.size else float("nan")

    summary = {
        "n_total": n_runs,
        "final_window_steps": int(fw),
        "convergence_threshold_m": float(threshold),
        # All-runs stats (last-fw means, aggregated cross-run)
        "final_window_mean_pos": float(fw_pos.mean()),
        "final_window_median_pos": float(np.median(fw_pos)),
        "final_window_p75_pos": float(np.percentile(fw_pos, 75)),
        "final_window_p95_pos": float(np.percentile(fw_pos, 95)),
        "final_window_mean_abs_ct": float(fw_ct.mean()),
        "final_window_median_abs_ct": float(np.median(fw_ct)),
        "final_window_p75_abs_ct": float(np.percentile(fw_ct, 75)),
        "final_window_p95_abs_ct": float(np.percentile(fw_ct, 95)),
        "final_window_mean_abs_at": float(fw_at.mean()),
        "final_window_median_abs_at": float(np.median(fw_at)),
        "final_window_p75_abs_at": float(np.percentile(fw_at, 75)),
        "final_window_p95_abs_at": float(np.percentile(fw_at, 95)),
        # Converged-subset stats (same window, restricted to runs with |pos|(T-1) < threshold)
        "final_window_mean_pos_conv": _agg_mean(fw_pos_c),
        "final_window_median_pos_conv": _agg_med(fw_pos_c),
        "final_window_p75_pos_conv": _agg_pct(fw_pos_c, 75),
        "final_window_p95_pos_conv": _agg_pct(fw_pos_c, 95),
        "final_window_mean_abs_ct_conv": _agg_mean(fw_ct_c),
        "final_window_median_abs_ct_conv": _agg_med(fw_ct_c),
        "final_window_p75_abs_ct_conv": _agg_pct(fw_ct_c, 75),
        "final_window_p95_abs_ct_conv": _agg_pct(fw_ct_c, 95),
        "final_window_mean_abs_at_conv": _agg_mean(fw_at_c),
        "final_window_median_abs_at_conv": _agg_med(fw_at_c),
        "final_window_p75_abs_at_conv": _agg_pct(fw_at_c, 75),
        "final_window_p95_abs_at_conv": _agg_pct(fw_at_c, 95),
        "n_converged": n_converged,
        "convergence_rate": rate,
    }
    pd.DataFrame(
        list(summary.items()), columns=["metric", "value"]
    ).to_csv(out / "multi_traj_convergence_summary.csv", index=False)

    # Older versions of this script wrote a separate
    # ``multi_traj_convergence_summary.tex`` next to the per-timestep table.
    # The two have since been merged into ``multi_traj_error_summary.tex`` so
    # the manuscript only imports one file; clean up any stale standalone
    # convergence tex from prior runs.
    stale_tex = out / "multi_traj_convergence_summary.tex"
    if stale_tex.exists():
        stale_tex.unlink()

    return summary


def aggregate_errors_across_runs(
    run_dirs: list[Path],
    trajectory_root: Path | None,
    out: Path,
    convergence_threshold_m: float = 10.0,
    final_window_steps: int = 100,
) -> None:
    """Stack per-run per-timestep errors, then mean/std across runs at each t."""
    T: int | None = None
    run_names: list[str] = []
    rows_pos: list[np.ndarray] = []
    rows_ct: list[np.ndarray] = []
    rows_at: list[np.ndarray] = []

    for rd in run_dirs:
        path = rd / "calibration_results" / "raw_calibration_data.json"
        with open(path) as f:
            raw = json.load(f)
        means = [np.array(x, dtype=np.float64) for x in raw["particle_means"]]
        gts = [np.array(x, dtype=np.float64) for x in raw["ground_truth_positions"]]
        n = len(means)
        if T is None:
            T = n
        elif n != T:
            print(
                f"ERROR: timestep mismatch in aggregate_errors: {rd.name} has {n}, expected {T}",
                file=sys.stderr,
            )
            sys.exit(1)
        headings_rad = _load_headings_centerline_rad(rd, trajectory_root, T)
        mag, ct, at = _track_frame_errors(means, gts, headings_rad)
        run_names.append(rd.name)
        rows_pos.append(mag)
        rows_ct.append(ct)
        rows_at.append(at)

    assert T is not None
    pos = np.stack(rows_pos, axis=0)
    ct = np.stack(rows_ct, axis=0)
    at = np.stack(rows_at, axis=0)
    n_runs = pos.shape[0]
    ddof = 1 if n_runs > 1 else 0
    t_axis = np.arange(T, dtype=np.float64)

    m_pos, s_pos = pos.mean(axis=0), pos.std(axis=0, ddof=ddof)
    m_ct, s_ct = ct.mean(axis=0), ct.std(axis=0, ddof=ddof)
    m_at, s_at = at.mean(axis=0), at.std(axis=0, ddof=ddof)

    pct_pos = np.percentile(pos, PERCENTILES, axis=0)
    pct_ct = np.percentile(ct, PERCENTILES, axis=0)
    pct_at = np.percentile(at, PERCENTILES, axis=0)

    # Absolute (magnitude) versions of CT/AT. The plot and the summary table
    # both display these — signed CT/AT have positive and negative samples that
    # roughly cancel in the cross-run mean/median, which makes a signed-mean
    # line hug zero even when individual runs are far off-track. Position is
    # already the L2 norm so it is non-negative by construction.
    abs_ct = np.abs(ct)
    abs_at = np.abs(at)
    m_abs_ct = abs_ct.mean(axis=0)
    m_abs_at = abs_at.mean(axis=0)
    s_abs_ct = abs_ct.std(axis=0, ddof=ddof)
    s_abs_at = abs_at.std(axis=0, ddof=ddof)
    pct_abs_ct = np.percentile(abs_ct, PERCENTILES, axis=0)
    pct_abs_at = np.percentile(abs_at, PERCENTILES, axis=0)

    # Long-format per-(run, timestep) CSV for spot-checking the aggregator's
    # downstream computations against the raw per-trajectory errors.
    per_run_df = pd.DataFrame({
        "run_name":              np.repeat(run_names, T),
        "timestep":              np.tile(np.arange(T, dtype=np.int64), n_runs),
        "position_error":        pos.flatten(),
        "cross_track_error":     ct.flatten(),
        "along_track_error":     at.flatten(),
        "abs_cross_track_error": abs_ct.flatten(),
        "abs_along_track_error": abs_at.flatten(),
    })
    per_run_df.to_csv(out / "multi_traj_error_per_run.csv", index=False)
    print(
        f"Wrote per-(run,timestep) errors to {out / 'multi_traj_error_per_run.csv'} "
        f"({n_runs}x{T} = {n_runs * T} rows)."
    )

    npz_kwargs: dict = {
        "timestep": t_axis,
        "position_error_mean": m_pos,
        "position_error_std": s_pos,
        "cross_track_error_mean": m_ct,
        "cross_track_error_std": s_ct,
        "along_track_error_mean": m_at,
        "along_track_error_std": s_at,
        "abs_cross_track_error_mean": m_abs_ct,
        "abs_cross_track_error_std": s_abs_ct,
        "abs_along_track_error_mean": m_abs_at,
        "abs_along_track_error_std": s_abs_at,
        "num_runs": n_runs,
    }
    csv_cols: dict = {
        "timestep": t_axis.astype(int),
        "position_error_mean": m_pos,
        "position_error_std": s_pos,
        "cross_track_error_mean": m_ct,
        "cross_track_error_std": s_ct,
        "along_track_error_mean": m_at,
        "along_track_error_std": s_at,
        "abs_cross_track_error_mean": m_abs_ct,
        "abs_cross_track_error_std": s_abs_ct,
        "abs_along_track_error_mean": m_abs_at,
        "abs_along_track_error_std": s_abs_at,
    }
    for prefix, pct_arr in (
        ("position_error", pct_pos),
        ("cross_track_error", pct_ct),
        ("along_track_error", pct_at),
        ("abs_cross_track_error", pct_abs_ct),
        ("abs_along_track_error", pct_abs_at),
    ):
        for p in PERCENTILES:
            key = f"{prefix}_q{p:02d}"
            npz_kwargs[key] = pct_arr[_p_idx(p)]
            csv_cols[key] = pct_arr[_p_idx(p)]

    np.savez(out / "multi_traj_error_timeseries.npz", **npz_kwargs)
    pd.DataFrame(csv_cols).to_csv(
        out / "multi_traj_error_timeseries.csv", index=False
    )

    # Plot magnitudes only (|CT|, |AT|, |pos|): without taking absolute values
    # the cross-run signed mean cancels positives against negatives and the
    # CT/AT panels would visually hug zero even when |error| is large. The CSV
    # and NPZ above retain the signed columns alongside abs_* columns for
    # downstream use.
    series: list[tuple[np.ndarray, np.ndarray, str, str, bool]] = [
        (m_abs_ct, pct_abs_ct, "Absolute cross-track error (m)", "Cross-track error", True),
        (m_abs_at, pct_abs_at, "Absolute along-track error (m)", "Along-track error", True),
        (m_pos,    pct_pos,    "Absolute position error (m)", "Position error",    True),
    ]

    combined_stem = "multi_traj_error_timeseries_combined"
    aiaa_stem = f"{combined_stem}-aiaa-format"
    # Timesteps are 0.1 s apart; plot x-axis is in seconds. The CSV/NPZ keep
    # the integer timestep index.
    t_seconds = t_axis * 0.1
    _plot_density_timeseries_panels(t_seconds, series, n_runs, out / combined_stem)
    _save_aiaa_density_timeseries_panels(t_seconds, series, n_runs, out / aiaa_stem)
    _write_pgfplots_density_timeseries_panels(
        t_seconds, series, n_runs, (out / aiaa_stem).with_suffix(".tex"),
    )

    print(
        f"Wrote combined 3x1 error timeseries plot of |CT|/|AT|/|pos| "
        f"(mean/std + percentiles 5..95 step 5 across {n_runs} runs, T={T}) under {out}."
    )

    table_series = [
        ("abs_cross_track", "Absolute cross-track error"),
        ("abs_along_track", "Absolute along-track error"),
        ("position",        "Absolute position error"),
    ]

    # Compute final-window + convergence-rate stats first so they can be folded
    # into the single merged LaTeX table. The CSV is still emitted as a
    # standalone file by ``_write_convergence_summary_table``.
    conv = _write_convergence_summary_table(
        out, pos, abs_ct, abs_at,
        threshold=convergence_threshold_m,
        final_window=final_window_steps,
        n_runs=n_runs,
        T=T,
    )

    _write_error_summary_table(
        out, table_series, n_runs, convergence=conv,
    )
    print(
        f"Wrote merged absolute-error + convergence summary to "
        f"{out / 'multi_traj_error_summary.tex'} "
        f"(summary CSV: {out / 'multi_traj_error_summary.csv'}; "
        f"convergence CSV: {out / 'multi_traj_convergence_summary.csv'})."
    )
    fw = conv['final_window_steps']
    for csv_key, _label in table_series:
        for subset_name, _ in _SUBSETS:
            keys = _CONV_KEY_BY_METRIC[csv_key][subset_name]
            print(
                f"  {csv_key:<16s} {subset_name:<9s} last-{fw}  "
                f"mean={conv[keys['mean']]:8.3f}  "
                f"median={conv[keys['median']]:8.3f}  "
                f"p75={conv[keys['p75']]:8.3f}  "
                f"p95={conv[keys['p95']]:8.3f}"
            )

    print(
        f"  final-window/convergence "
        f"(window={conv['final_window_steps']} steps, "
        f"X={conv['convergence_threshold_m']:g} m):"
    )
    print(
        f"  final-window  pos: mean={conv['final_window_mean_pos']:7.3f}  "
        f"median={conv['final_window_median_pos']:7.3f}  "
        f"|CT|: mean={conv['final_window_mean_abs_ct']:7.3f}  "
        f"median={conv['final_window_median_abs_ct']:7.3f}  "
        f"|AT|: mean={conv['final_window_mean_abs_at']:7.3f}  "
        f"median={conv['final_window_median_abs_at']:7.3f}"
    )
    print(
        f"  convergence:  {conv['n_converged']}/{conv['n_total']} "
        f"({conv['convergence_rate'] * 100:.1f}%)  "
        f"[|pos|(T) < {conv['convergence_threshold_m']:g} m]"
    )


def discover_trajectory_dirs(trajectory_root: Path) -> list[Path]:
    return sorted(p for p in trajectory_root.glob("trajectory_*") if p.is_dir())


def _classify_input_trajectories(trajectory_root: Path) -> tuple[list[Path], int]:
    """
    Return (valid_dirs, majority_row_count). Trajectories whose length != majority are skipped
    (stderr). Incomplete dirs (missing files or png/row mismatch) are skipped with stderr.
    """
    trajectory_root = trajectory_root.resolve()
    dirs = discover_trajectory_dirs(trajectory_root)
    if not dirs:
        print(f"ERROR: No trajectory_* directories under {trajectory_root}", file=sys.stderr)
        sys.exit(1)

    complete: list[tuple[Path, int]] = []
    for d in dirs:
        meta = d / "metadata.csv"
        if not meta.exists():
            print(f"NOTE: Skipping {d.name} (missing metadata.csv)", file=sys.stderr)
            continue
        rgb = d / "rgb"
        if not rgb.is_dir():
            print(f"NOTE: Skipping {d.name} (missing rgb/)", file=sys.stderr)
            continue
        df = pd.read_csv(meta)
        n = len(df)
        n_png = len(list(rgb.glob("*.png")))
        if n_png != n:
            print(
                f"NOTE: Skipping {d.name} (metadata rows {n} != rgb png count {n_png})",
                file=sys.stderr,
            )
            continue
        complete.append((d, n))

    if not complete:
        print("ERROR: No trajectories with valid metadata.csv + matching rgb/", file=sys.stderr)
        sys.exit(1)

    majority_n, _ = Counter(n for _, n in complete).most_common(1)[0]
    valid = [d for d, n in complete if n == majority_n]
    for d, n in complete:
        if n != majority_n:
            print(
                f"NOTE: Skipping {d.name} ({n} rows != majority length {majority_n}; not used in batch)",
                file=sys.stderr,
            )

    if not valid:
        print("ERROR: No trajectories left after majority-length filter.", file=sys.stderr)
        sys.exit(1)

    return valid, majority_n


def check_trajectory_inputs(trajectory_root: Path) -> None:
    trajectory_root = trajectory_root.resolve()
    n_total = len(discover_trajectory_dirs(trajectory_root))
    valid, majority_n = _classify_input_trajectories(trajectory_root)
    skipped = n_total - len(valid)
    msg = (
        f"OK: {len(valid)} trajectories at majority length {majority_n} metadata rows "
        f"(skipped {skipped} incomplete or non-matching)."
    )
    print(msg)
    print(
        "REMINDER: Any skipped trajectory was excluded from the batch; see NOTE lines above.",
        file=sys.stderr,
    )


def discover_batch_run_dirs(batch_dir: Path) -> list[Path]:
    """Runs whose timestep count matches the majority (skip outliers with stderr)."""
    candidates = sorted(
        p
        for p in batch_dir.iterdir()
        if p.is_dir() and (p / "calibration_results" / "raw_calibration_data.json").is_file()
    )
    if not candidates:
        return []
    lengths: list[tuple[Path, int]] = []
    for p in candidates:
        with open(p / "calibration_results" / "raw_calibration_data.json") as f:
            raw = json.load(f)
        lengths.append((p, len(raw["particle_means"])))
    majority_t, _ = Counter(L for _, L in lengths).most_common(1)[0]
    valid = [p for p, L in lengths if L == majority_t]
    for p, L in lengths:
        if L != majority_t:
            print(
                f"NOTE: Skipping {p.name} in aggregate ({L} timesteps != majority {majority_t})",
                file=sys.stderr,
            )
    return valid


def aggregate(
    batch_dir: Path,
    out_subdir: str = "multi_trajectory_calibration_new",
    output_dir: Path | None = None,
    trajectory_root: Path | None = None,
    convergence_threshold_m: float = 10.0,
    final_window_steps: int = 100,
) -> None:
    batch_dir = batch_dir.resolve()
    run_dirs = discover_batch_run_dirs(batch_dir)
    if len(run_dirs) < 2:
        print(
            f"ERROR: need >=2 runs with calibration_results/raw_calibration_data.json under {batch_dir}",
            file=sys.stderr,
        )
        sys.exit(1)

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
            print(
                f"ERROR: timestep count mismatch: {rd.name} has {n}, expected {T}",
                file=sys.stderr,
            )
            sys.exit(1)
        raw_list.append(raw)

    assert T is not None
    levels_display = np.linspace(0.0, 1.0, 100)
    levels_compute = np.clip(levels_display, 1e-9, 1.0 - 1e-9).tolist()

    coverage = np.zeros((T, 100), dtype=np.float64)
    for t in range(T):
        means = [np.array(raw["particle_means"][t], dtype=np.float64) for raw in raw_list]
        covs = [np.array(raw["particle_covariances"][t], dtype=np.float64) for raw in raw_list]
        gts = [np.array(raw["ground_truth_positions"][t], dtype=np.float64) for raw in raw_list]
        res = compute_calibration(means, covs, gts, confidence_levels=levels_compute)
        coverage[t, :] = np.array(res["actual_coverage"], dtype=np.float64)

    out = output_dir.resolve() if output_dir is not None else (batch_dir / out_subdir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    np.savez(
        out / "multi_traj_calibration.npz",
        confidence_levels=levels_display,
        coverage=coverage,
        num_runs=len(run_dirs),
    )

    df_wide = pd.DataFrame(coverage, columns=[f"coverage_{j:03d}" for j in range(100)])
    df_wide.insert(0, "timestep", np.arange(T))
    for j, lv in enumerate(levels_display):
        df_wide.attrs[f"confidence_{j:03d}"] = float(lv)
    df_wide.to_csv(out / "per_timestep_coverage_wide.csv", index=False)
    with open(out / "confidence_levels.txt", "w") as f:
        for j, lv in enumerate(levels_display):
            f.write(f"{j}\t{lv:.10f}\n")

    long_rows = []
    for t in range(T):
        for j in range(100):
            long_rows.append(
                {
                    "timestep": t,
                    "confidence_level": float(levels_display[j]),
                    "actual_coverage": float(coverage[t, j]),
                }
            )
    pd.DataFrame(long_rows).to_csv(out / "per_timestep_coverage_long.csv", index=False)

    print(f"Wrote outputs under {out} (N={len(run_dirs)} runs after majority-length filter).")

    aggregate_errors_across_runs(
        run_dirs, trajectory_root, out,
        convergence_threshold_m=convergence_threshold_m,
        final_window_steps=final_window_steps,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--trajectory_root",
        type=str,
        default="",
        help="Directory containing trajectory_*/ (for --check-only / --print-valid-dirs). "
        "Optional with --batch_output_dir: used to load centerline_heading from metadata.csv if raw_calibration_data.json has no headings_centerline key.",
    )
    ap.add_argument(
        "--batch_output_dir",
        type=str,
        default="",
        help="experiments_128trajs_* output: one subfolder per run with calibration_results/",
    )
    ap.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Where to write multi_trajectory_calibration/ artifacts (default: under --batch_output_dir).",
    )
    ap.add_argument(
        "--check-only",
        action="store_true",
        help="Only validate trajectory inputs (requires --trajectory_root)",
    )
    ap.add_argument(
        "--print-valid-dirs",
        action="store_true",
        help="Print absolute paths of majority-length trajectories (stdout); requires --trajectory_root",
    )
    ap.add_argument(
        "--convergence_threshold_m",
        type=float,
        default=10.0,
        help="Position-error threshold X (m) for the convergence summary. A run "
        "is counted as converged iff |pos| at the final timestep is below X. "
        "Default: 10.",
    )
    ap.add_argument(
        "--final_window_steps",
        type=int,
        default=100,
        help="Number of trailing timesteps over which to average per-run "
        "|pos|/|CT|/|AT| in the table stats. Independent of the convergence "
        "criterion. Default: 100.",
    )
    args = ap.parse_args()

    if args.print_valid_dirs:
        if not args.trajectory_root:
            print("ERROR: --print-valid-dirs requires --trajectory_root", file=sys.stderr)
            sys.exit(1)
        valid, _ = _classify_input_trajectories(Path(args.trajectory_root))
        for p in valid:
            print(p.resolve())
        return

    if args.check_only:
        if not args.trajectory_root:
            print("ERROR: --check-only requires --trajectory_root", file=sys.stderr)
            sys.exit(1)
        check_trajectory_inputs(Path(args.trajectory_root))
        return

    if not args.batch_output_dir:
        print(
            "ERROR: pass --batch_output_dir to aggregate, or --check-only with --trajectory_root",
            file=sys.stderr,
        )
        sys.exit(1)
    out_opt = Path(args.output_dir) if args.output_dir else None
    traj_opt = Path(args.trajectory_root) if args.trajectory_root else None
    aggregate(
        Path(args.batch_output_dir),
        output_dir=out_opt,
        trajectory_root=traj_opt,
        convergence_threshold_m=args.convergence_threshold_m,
        final_window_steps=args.final_window_steps,
    )


if __name__ == "__main__":
    main()
