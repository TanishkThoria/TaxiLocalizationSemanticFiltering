"""Shared matplotlib style for calibration plots.

LaTeX-rendered fonts (Latin Modern via the PGF backend + pdflatex) and a
``save_pdf_png`` helper that writes both PDF and PNG variants of a figure.
Requires a working ``pdflatex`` on PATH plus ``texlive-fonts-recommended``
(provides ``lmodern``); this avoids the ``cm-super`` dependency that
matplotlib's default ``text.usetex=True`` Agg path requires.

The PGF backend is chosen at savefig time per-figure, so the global
matplotlib backend used elsewhere in the project remains untouched.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

PASTEL_BLUE_DARK = "#3A6BA5"
PASTEL_BLUE_LIGHT = "#82AAD2"
PASTEL_ORANGE_DARK = "#C97A40"
PASTEL_ORANGE_LIGHT = "#E8B68A"
PASTEL_GREEN_DARK = "#4F8C5C"
PASTEL_GREEN_LIGHT = "#9BC4A3"
PASTEL_PURPLE_DARK = "#8662A8"
PASTEL_PURPLE_LIGHT = "#BCA3D2"

PALETTE_DARK = [
    PASTEL_BLUE_DARK,
    PASTEL_ORANGE_DARK,
    PASTEL_GREEN_DARK,
    PASTEL_PURPLE_DARK,
]
PALETTE_LIGHT = [
    PASTEL_BLUE_LIGHT,
    PASTEL_ORANGE_LIGHT,
    PASTEL_GREEN_LIGHT,
    PASTEL_PURPLE_LIGHT,
]

# Latin Modern (provided by texlive-fonts-recommended) avoids the cm-super
# dependency that the matplotlib default usetex preamble pulls in via
# `\usepackage[T1]{fontenc}` + Computer Modern.
LATEX_RC = {
    # PGF backend handles LaTeX via pdflatex on its own — no Agg+usetex.
    "pgf.texsystem": "pdflatex",
    "pgf.rcfonts": False,
    "pgf.preamble": r"\usepackage{lmodern}\usepackage{amsmath}",
    "font.family": "serif",
    "font.serif": ["Latin Modern Roman"],
    "mathtext.fontset": "cm",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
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
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}

# Manuscript style used by the AIAA paper's calibration section
# (calibration/paper_recalibration.py): Times New Roman with stix mathtext,
# rendered through matplotlib's default backend (no pdflatex/PGF). Use this
# when a figure needs to visually match the paper's recalibration plots.
MANUSCRIPT_RC = {
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "xtick.labelsize": 8,
    "ytick.labelsize": 8,
    "legend.fontsize": 8,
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
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
}


def save_pdf_png(fig: plt.Figure, base_path: Path) -> None:
    """Save ``fig`` to ``base_path.pdf`` and ``base_path.png`` via PGF, then close it."""
    base_path = Path(base_path).with_suffix("")
    # backend='pgf' routes through pdflatex so LaTeX renders titles/labels and
    # embeds Latin Modern fonts. PNG is rasterized from the same PGF output.
    fig.savefig(base_path.with_suffix(".pdf"), backend="pgf")
    fig.savefig(base_path.with_suffix(".png"), backend="pgf")
    plt.close(fig)


def save_pdf_png_native(fig: plt.Figure, base_path: Path) -> None:
    """Save ``fig`` to ``base_path.{pdf,png}`` using matplotlib's default
    backend (no PGF/pdflatex), then close it.

    Use with ``MANUSCRIPT_RC`` when you want the AIAA paper's Times-based look
    rendered via matplotlib's mathtext rather than going through pdflatex."""
    base_path = Path(base_path).with_suffix("")
    fig.savefig(base_path.with_suffix(".pdf"))
    fig.savefig(base_path.with_suffix(".png"))
    plt.close(fig)


def tex_escape(s: str) -> str:
    """Escape ``_`` and ``%`` so user-supplied strings render under LaTeX."""
    return (
        s.replace("\\", r"\textbackslash{}")
         .replace("_", r"\_")
         .replace("%", r"\%")
         .replace("&", r"\&")
    )
