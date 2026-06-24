#!/usr/bin/env python3
"""Pooled recalibration using only the last 100 timesteps.

Pool all samples from timesteps 49–148 across all runs as i.i.d. samples,
then grid-search the degrees-of-freedom parameter nu to transfer from the
model's Gaussian output to a Student-t distribution, minimizing ECE.
"""
N_STEPS = 149   # we assert on this as quality control
LAST100_START_IDX = 49  # timesteps 49..148 inclusive = last 100

# ---------------------------------------------------------------------------
# AIAA Manuscript Style: matching aggregate_multi_trajectory_calibration.py
# ---------------------------------------------------------------------------
_PASTEL_BLUE_DARK = "#3A6BA5"   # darkened SISL pastelBlue, for foreground lines
_PASTEL_BLUE_LIGHT = "#82AAD2"  # SISL pastelBlue, for ±1 std fill
_PASTEL_ORANGE_DARK = "#C97A40"
_PASTEL_ORANGE_LIGHT = "#E8B68A"
_PASTEL_GREEN_DARK = "#4F8C5C"
_PASTEL_GREEN_LIGHT = "#9BC4A3"
_PASTEL_PURPLE_DARK = "#8662A8"
_PASTEL_PURPLE_LIGHT = "#BCA3D2"

_AIAA_RC = {
    "text.usetex": True,
    "font.family": "serif",
    # "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    # "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 9,
    "ytick.labelsize": 9,
    "legend.fontsize": 9,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "xtick.direction": "in",
    "ytick.direction": "in",
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 3.0,
    "ytick.major.size": 3.0,
    "lines.linewidth": 1.0,
    "legend.frameon": False,
    "savefig.dpi": 300,
    "savefig.bbox": "tight",
    "pdf.fonttype": 42,  # TrueType (required by AIAA submission)
    "ps.fonttype": 42,
}


config = {
    # "PF":{"name":"PF",
    #             "calibration_dataset_path": "/home/oliviabb/nasauli/VisualTaxiULI/results/experiments_20260504_130206/exp01_pf_pca_k37_ds10_N305",  # 28 trajectories
    #             "test_dataset_path": "/home/oliviabb/nasauli/VisualTaxiULI/results/experiments_20260504_034256/exp01_pf_pca_k37_ds10_N305/",   #100 trajectories
    #             # "test_dataset_path": "/home/oliviabb/nasauli/VisualTaxiULI/results/experiments_20260504_130206/exp01_pf_pca_k37_ds10_N305",  # 28 trajectories
    #             # "calibration_dataset_path": "/home/oliviabb/nasauli/VisualTaxiULI/results/experiments_20260504_034256/exp01_pf_pca_k37_ds10_N305/",   #100 trajectories
    #             # (x, y) in data coords for ECE_raw / ECE_cal text in the t=3 calibration subplot;
    #             # set to None to auto-place at centroid of each shaded area
    #             "area_label_pos": {"raw": (0.6, 0.3), "cal": (0.8, 0.6)},
    #             # bbox_to_anchor: (x, y) in axes-fraction coords (0–1); loc: which corner
    #             # of the legend box sits at that point, e.g. "upper left", "center right"
    #             "dynamics_legend": {"bbox_to_anchor": (0.25, 0.9), "loc": "center"}},
    "UKF":{"name":"UKF",
            "calibration_dataset_path": "/home/oliviabb/nasauli/VisualTaxiULI/results/experiments_20260507_104331_best_config/exp01_ukf_pca_k21_ds20",
            "test_dataset_path": "/home/oliviabb/nasauli/VisualTaxiULI/results/experiments_20260507_132145_best_config_test/exp01_ukf_pca_k21_ds20",
            # "test_dataset_path": "/home/oliviabb/nasauli/VisualTaxiULI/results/experiments_20260504_113031/exp01_ukf_Woodbury_pca_k29_ds10",
            # "calibration_dataset_path": "/home/oliviabb/nasauli/VisualTaxiULI/results/experiments_20260504_034302/exp01_ukf_Woodbury_pca_k29_ds10",
            "area_label_pos": {"raw": (0.8, 0.73), "cal": (0.754, 0.6)}}}

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from scipy.stats import chi2, f as f_dist

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))


def load_pooled_last100(dataset_path):
    """Load and pool timesteps 49–148 across all trajectories."""
    trajectory_folders = sorted(Path(dataset_path).glob('trajectory_0*'))
    raw_paths = [str(folder / 'calibration_results' / 'raw_calibration_data.json')
                 for folder in trajectory_folders]

    all_means, all_covs, all_gts = [], [], []
    for p in raw_paths:
        with open(p, 'r') as f:
            d = json.loads(f.read())

        assert len(d['timesteps']) == N_STEPS
        assert len(d['ground_truth_positions']) == N_STEPS
        assert len(d['particle_means']) == N_STEPS
        assert len(d['particle_covariances']) == N_STEPS

        for t in range(LAST100_START_IDX, N_STEPS):
            all_means.append(d['particle_means'][t])
            all_covs.append(d['particle_covariances'][t])
            all_gts.append(d['ground_truth_positions'][t])

    return (np.asarray(all_means, dtype=np.float64),
            np.asarray(all_covs, dtype=np.float64),
            np.asarray(all_gts, dtype=np.float64))


def calibration_recalibration_pooled(means, covs, gts, nu=None, alpha=None):
    """Run calibration and recalibration on pooled data.

    If nu is None, grid-search for optimal (nu, alpha). Otherwise evaluate at given values.
    """
    before_exp, before_emp, before_area, before_ece, before_mce = \
        compute_calibration_gaussian(means, covs, gts)

    if nu is None:
        d2 = _mahal_sq(means, covs, gts)

        def objective(x):
            nv, av = np.exp(x[0]), np.exp(x[1])
            quantiles = f_dist.cdf(d2 / (av * 2), dfn=2, dfd=nv)
            return _ece(*_make_coverage(quantiles))

        res = minimize(objective, x0=[np.log(3.0), np.log(1.0)], method='Nelder-Mead')
        nu_best, alpha_best = np.exp(res.x[0]), np.exp(res.x[1])
    else:
        nu_best = nu
        alpha_best = alpha if alpha is not None else 1.0

    after_exp, after_emp, after_area, after_ece, after_mce = \
        compute_calibration_student_t(means, covs, gts, nu=nu_best, alpha=alpha_best)

    return {
        "nu_best": nu_best, "alpha_best": alpha_best,
        "before_expected": before_exp, "before_empirical": before_emp,
        "before_area": before_area, "before_ece": before_ece, "before_mce": before_mce,
        "after_expected": after_exp, "after_empirical": after_emp,
        "after_area": after_area, "after_ece": after_ece, "after_mce": after_mce,
    }


def load_per_timestep_all(dataset_path):
    """Load data split by timestep for all timesteps."""
    means = {t: [] for t in range(N_STEPS)}
    covs = {t: [] for t in range(N_STEPS)}
    gts = {t: [] for t in range(N_STEPS)}

    trajectory_folders = sorted(Path(dataset_path).glob('trajectory_0*'))
    raw_paths = [str(folder / 'calibration_results' / 'raw_calibration_data.json')
                 for folder in trajectory_folders]

    for p in raw_paths:
        with open(p, 'r') as f:
            d = json.loads(f.read())
        assert len(d['timesteps']) == N_STEPS
        for t in range(N_STEPS):
            means[t].append(d['particle_means'][t])
            covs[t].append(d['particle_covariances'][t])
            gts[t].append(d['ground_truth_positions'][t])

    for t in range(N_STEPS):
        means[t] = np.asarray(means[t], dtype=np.float64)
        covs[t] = np.asarray(covs[t], dtype=np.float64)
        gts[t] = np.asarray(gts[t], dtype=np.float64)

    return means, covs, gts


def compute_per_timestep_metrics(means_all, covs_all, gts_all):
    """Compute raw (Gaussian) ECE and MCE at each timestep."""
    timesteps = sorted(means_all.keys())
    eces, mces = {}, {}
    for t in timesteps:
        _, _, _, ece, mce = compute_calibration_gaussian(means_all[t], covs_all[t], gts_all[t])
        eces[t] = ece
        mces[t] = mce
    return eces, mces


def compute_per_timestep_metrics_student_t(means_all, covs_all, gts_all, nu, alpha):
    """Compute recalibrated (Student-t) ECE and MCE at each timestep."""
    timesteps = sorted(means_all.keys())
    eces, mces = {}, {}
    for t in timesteps:
        _, _, _, ece, mce = compute_calibration_student_t(
            means_all[t], covs_all[t], gts_all[t], nu=nu, alpha=alpha)
        eces[t] = ece
        mces[t] = mce
    return eces, mces


def _area(expected_coverage, empirical_coverage):
    return float(np.trapezoid(np.abs(empirical_coverage - expected_coverage), x=expected_coverage))

def _ece(expected_coverage, empirical_coverage):
    return float(np.mean(np.abs(empirical_coverage - expected_coverage)))

def _mce(expected_coverage, empirical_coverage):
    return float(np.max(np.abs(empirical_coverage - expected_coverage)))

def _mahal_sq(pred_means, pred_covs, gts):
    diff = gts - pred_means
    eps = 1e-9
    cov_reg = pred_covs + eps * np.eye(2)
    solved = np.linalg.solve(cov_reg, diff[..., None])[..., 0]
    return np.einsum('ni,ni->n', diff, solved)


def _make_coverage(quantiles):
    sorted_q = np.sort(quantiles)
    n = len(sorted_q)
    expected = np.concatenate([[0], sorted_q, [1]])
    empirical = np.concatenate([[0], np.arange(1, n + 1) / n, [1]])
    return expected, empirical


def _coverage_metrics(quantiles):
    expected, empirical = _make_coverage(quantiles)
    return expected, empirical, _area(expected, empirical), _ece(expected, empirical), _mce(expected, empirical)


def compute_calibration_gaussian(pred_means, pred_covs, gts):
    d2 = _mahal_sq(pred_means, pred_covs, gts)
    quantiles = chi2.cdf(d2, df=2)
    return _coverage_metrics(quantiles)


def compute_calibration_student_t(pred_means, pred_covs, gts, nu, alpha=1.0):
    d2 = _mahal_sq(pred_means, pred_covs, gts)
    quantiles = f_dist.cdf(d2 / (alpha * 2), dfn=2, dfd=nu)
    return _coverage_metrics(quantiles)


def _write_latex_table(all_results, out_dir):
    _S = r"S[round-mode=places, round-precision=3, table-format=1.3]"

    for exp, r in all_results.items():
        name = config[exp]["name"]
        ece_r = r["before_ece"] / r["after_ece"] if r["after_ece"] > 0 else float('inf')
        mce_r = r["before_mce"] / r["after_mce"] if r["after_mce"] > 0 else float('inf')

        rows = [
            (r"$\nu^*$",                                                       f"{r['nu_best']:.2f}"),
            (r"$\kappa^*$",                                                    f"{r['alpha_best']:.3f}"),
            (r"$\mathrm{ECE}_{\mathrm{raw}}$",                                 f"{r['before_ece']:.4f}"),
            (r"$\mathrm{ECE}_{\mathrm{cal}}$",                                 f"{r['after_ece']:.4f}"),
            (r"$\mathrm{ECE}_{\mathrm{raw}}/\mathrm{ECE}_{\mathrm{cal}}$",     f"{ece_r:.2f}"),
            (r"$\mathrm{MCE}_{\mathrm{raw}}$",                                 f"{r['before_mce']:.4f}"),
            (r"$\mathrm{MCE}_{\mathrm{cal}}$",                                 f"{r['after_mce']:.4f}"),
            (r"$\mathrm{MCE}_{\mathrm{raw}}/\mathrm{MCE}_{\mathrm{cal}}$",     f"{mce_r:.2f}"),
        ]

        lines = [
            r"% Auto-generated by paper_recalibration_last100.py",
            r"\begin{table}[htbp]",
            r"\centering",
            rf"\caption{{Recalibration metrics for {name} (Gaussian $\to$ Student-$t$, pooled, last 100 timesteps).}}",
            r"\label{tab:recal_last100}",
            rf"\begin{{tabular}}{{l {_S}}}",
            r"\toprule",
            rf"{{Metric}} & {{{name}}} \\",
            r"\midrule",
        ]
        for label, val in rows:
            lines.append(f"{label} & {val} \\\\")
        lines += [
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ]

        tex_path = out_dir / "recalibration_last100_table.tex"
        tex_path.write_text("\n".join(lines))
        print(f"Wrote LaTeX table to {tex_path}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--batch_output_dir", default='./', help="Experiment folder")
    args = ap.parse_args()

    out = Path('./recal_results')
    out.mkdir(parents=True, exist_ok=True)

    all_results = {}

    for experiment in config.keys():
        # Calibration: find nu_best on pooled last-100 data
        cal_means, cal_covs, cal_gts = load_pooled_last100(
            config[experiment]["calibration_dataset_path"])
        cal_result = calibration_recalibration_pooled(cal_means, cal_covs, cal_gts)
        nu_best = cal_result["nu_best"]
        alpha_best = cal_result["alpha_best"]

        # Evaluation: apply nu_best, alpha_best to test set
        test_means, test_covs, test_gts = load_pooled_last100(
            config[experiment]["test_dataset_path"])
        result = calibration_recalibration_pooled(test_means, test_covs, test_gts,
                                                  nu=nu_best, alpha=alpha_best)

        all_results[experiment] = result

        # Per-timestep metrics for dynamics plot (all timesteps)
        ts_means, ts_covs, ts_gts = load_per_timestep_all(
            config[experiment]["test_dataset_path"])
        ts_eces, ts_mces = compute_per_timestep_metrics(ts_means, ts_covs, ts_gts)
        all_results[experiment]["ts_eces"] = ts_eces
        all_results[experiment]["ts_mces"] = ts_mces

        ts_eces_cal, ts_mces_cal = compute_per_timestep_metrics_student_t(
            ts_means, ts_covs, ts_gts, nu=nu_best, alpha=alpha_best)
        all_results[experiment]["ts_eces_cal"] = ts_eces_cal
        all_results[experiment]["ts_mces_cal"] = ts_mces_cal

        print(f"{experiment}  nu*={result['nu_best']:.1f}  alpha*={result['alpha_best']:.3f}  "
              f"ECE_raw={result['before_ece']:.4f}  ECE_cal={result['after_ece']:.4f}  "
              f"MCE_raw={result['before_mce']:.4f}  MCE_cal={result['after_mce']:.4f}  "
              f"ECE_ratio={result['before_ece']/result['after_ece']:.2f}")

    # Plot
    for experiment in config.keys():
        r = all_results[experiment]
        area_label_pos = config[experiment]["area_label_pos"]

        with plt.rc_context(_AIAA_RC):
            fig = plt.figure(figsize=(9, 3.5), constrained_layout=True)
            gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.4])
            ax_l = fig.add_subplot(gs[0, 0])
            ax_r = fig.add_subplot(gs[0, 1])

            # --- Left: raw calibration curve (pooled, no recalibration) ---
            bx = r["before_expected"]
            by = r["before_empirical"]

            ax_l.plot([0, 1], [0, 1], linestyle="--", color="black", lw=0.75,
                      label="Ideal", zorder=1)
            ax_l.fill_between(bx, bx, by, alpha=0.15, color=_PASTEL_BLUE_DARK, zorder=2)
            ax_l.plot(bx, by, color=_PASTEL_BLUE_DARK, lw=1.2, label="Raw (Gaussian)", zorder=4)

            # --- Recalibrated (Student-t) curve ---
            ax_ = r["after_expected"]
            ay = r["after_empirical"]
            ax_l.fill_between(ax_, ax_, ay, alpha=0.15, color=_PASTEL_ORANGE_DARK, zorder=2)
            ax_l.plot(ax_, ay, color=_PASTEL_ORANGE_DARK, lw=1.2,
                      label=rf"Recalibrated (Student-$t$, $\nu$={r['nu_best']:.2f}, $\kappa$={r['alpha_best']:.2f})", zorder=5)

            ax_l.set_xlim(0, 1)
            ax_l.set_ylim(0, 1)
            ax_l.set_aspect('equal', adjustable='box')
            ax_l.set_xticks([0.0, 0.25, 0.5, 0.75, 1.0])
            ax_l.set_yticks([0.25, 0.5, 0.75, 1.0])
            ax_l.set_xlabel("Expected coverage")
            ax_l.set_ylabel("Empirical coverage")
            ax_l.legend(loc="upper left", handlelength=1.4, borderaxespad=0.4, fontsize=7)
            ax_l.set_title("Recalibration (Gaussian → Student-$t$)", fontweight="bold")

            # --- Right: per-timestep ECE and MCE dynamics (all timesteps) ---
            ts = np.arange(0, N_STEPS * 0.1, 0.1)
            LAST100_START = ts[LAST100_START_IDX]
            ece_vals = [r["ts_eces"][t] for t,_ in enumerate(ts)]
            mce_vals = [r["ts_mces"][t] for t,_ in enumerate(ts)]

            ece_cal_vals = [r["ts_eces_cal"][t] for t,_ in enumerate(ts)]
            mce_cal_vals = [r["ts_mces_cal"][t] for t,_ in enumerate(ts)]

            ax_r.axvspan(LAST100_START, N_STEPS - 1, color='#E0E0E0', zorder=0)
            ax_r.plot(ts, ece_vals, color=_PASTEL_BLUE_DARK, lw=1.2, label="ECE (raw)")
            ax_r.plot(ts, mce_vals, color=_PASTEL_BLUE_DARK, lw=1.2, linestyle="--", label="MCE (raw)")
            ax_r.plot(ts, ece_cal_vals, color=_PASTEL_ORANGE_DARK, lw=1.2, label="ECE (recal)")
            ax_r.plot(ts, mce_cal_vals, color=_PASTEL_ORANGE_DARK, lw=1.2, linestyle="--", label="MCE (recal)")
            ax_r.set_xlabel("Time (s)")
            ax_r.set_ylabel("Calibration error")
            ax_r.set_xlim(0, 14.8)
            ax_r.set_ylim(top=0.35)
            ax_r.legend(loc="upper right", handlelength=1.4, borderaxespad=0.4, fontsize=7)
            ax_r.text(LAST100_START + 0.2, ax_r.get_ylim()[1] * 0.97, "final 100 timesteps",
                      fontsize=7, color='#888888', va='top', ha='left')
            ax_r.set_title("Calibration metrics over time", fontweight="bold")

            fig.savefig(out / f'{experiment}_calibration_last100.pdf')
            # fig.savefig(out / f'{experiment}_calibration_last100.png')
            plt.close(fig)

        print(f"Saved {experiment} calibration plot to {out}")

    _write_latex_table(all_results, out)


if __name__ == "__main__":
    main()
