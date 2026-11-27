#!/usr/bin/env python3
"""Supplementary figure: critical environmental-noise variance for phenotypic branching.

Analytic (no simulation). Two resources, random D, fixed c; symmetric transition probabilities.
Local instability of the homogeneous optimum to within-genotype phenotypic variability occurs for
    sigma_zeta^2 > sigma_zeta,crit^2 = (1/dbar) [2 + lambda_opt lag''(lambda_opt) / lag'(lambda_opt)]
which gives, for the two lag functions of the supplement,
    glycolytic lag      (theta=1): sigma_crit^2 = 1/dbar + 1/(lambda_* tau_0)
    gluconeogenic lag   (theta=2): sigma_crit^2 = (2/dbar) [1 + sqrt(dbar lambda_max / ((lambda_max-lambda_*) lambda_* tau_0))]
with dbar the mean log growth factor. The shaded region is where the homogeneous optimum is pinned at
f_opt = 1/2 (no interior branching criterion).

Writes data/supporting/critical_variance_theta_comparison.csv and figures/critical_variance.{pdf,png}.
Run from the repository root: python analysis/figS_critical_variance.py
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

DATA_DIR = ROOT / "data" / "supporting"
FIG_DIR = ROOT / "figures"

LAMBDA_MAX = 2.85
LAMBDA_STAR = 1.1
TAU0 = 1.0

COLORS = {1: "#2A6F73", 2: "#9A5B78"}  # glycolytic lag (teal), gluconeogenic lag (plum)
NEUTRAL = "0.35"
SHADE = "0.92"


def set_style() -> None:
    sns.set_theme(style="ticks", context="talk")
    plt.rcParams.update(
        {
            "text.usetex": False,
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.labelsize": 19,
            "axes.titlesize": 19,
            "xtick.labelsize": 17,
            "ytick.labelsize": 17,
            "legend.fontsize": 14,
            "lines.linewidth": 3.2,
            "axes.linewidth": 1.2,
            "xtick.major.size": 5,
            "ytick.major.size": 5,
            "xtick.major.width": 1.2,
            "ytick.major.width": 1.2,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def allocation_from_growth_rate(lmbda):
    """Invert lambda(f) of the two-resource growth law: f as a function of the growth rate."""
    return lmbda * (LAMBDA_MAX - LAMBDA_STAR) / (LAMBDA_STAR * (LAMBDA_MAX - lmbda))


def lambda_ess(delta, theta: int):
    """Homogeneous optimum growth rate (interior solution)."""
    if theta == 1:
        return LAMBDA_STAR / (1.0 + TAU0 * LAMBDA_STAR / delta)
    if theta == 2:
        scale = TAU0 * LAMBDA_STAR * (LAMBDA_MAX - LAMBDA_STAR) / (delta * LAMBDA_MAX)
        return LAMBDA_STAR / (1.0 + np.sqrt(scale))
    raise ValueError("theta must be 1 or 2")


def sigma_crit_sq(delta, theta: int):
    if theta == 1:
        return 1.0 / delta + 1.0 / (LAMBDA_STAR * TAU0)
    if theta == 2:
        return (2.0 / delta) * (
            1.0 + np.sqrt(delta * LAMBDA_MAX) / np.sqrt((LAMBDA_MAX - LAMBDA_STAR) * LAMBDA_STAR * TAU0)
        )
    raise ValueError("theta must be 1 or 2")


def boundary_delta() -> float:
    """Mean log growth factor below which f_opt is pinned at 1/2 (same boundary for both lags)."""
    return LAMBDA_MAX * LAMBDA_STAR * TAU0 / (LAMBDA_MAX - LAMBDA_STAR)


def build_table(delta: np.ndarray) -> pd.DataFrame:
    delta_boundary = boundary_delta()
    rows = []
    for theta in (1, 2):
        lam = lambda_ess(delta, theta)
        f_raw = allocation_from_growth_rate(lam)
        raw = sigma_crit_sq(delta, theta)
        interior = f_raw > 0.5
        rows.append(
            pd.DataFrame(
                {
                    "theta": theta,
                    "delta_bar": delta,
                    "lambda_ess": lam,
                    "f_ess_raw": f_raw,
                    "has_interior_optimum": interior,
                    "sigma_crit_sq_raw": raw,
                    "sigma_crit_sq_interior": np.where(interior, raw, np.nan),
                    "delta_boundary": delta_boundary,
                }
            )
        )
    return pd.concat(rows, ignore_index=True)


def main() -> int:
    set_style()
    delta = np.linspace(0.35, 20.0, 1200)
    delta_boundary = boundary_delta()
    table = build_table(delta)
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    csv = DATA_DIR / "critical_variance_theta_comparison.csv"
    table.to_csv(csv, index=False)

    fig, ax = plt.subplots(figsize=(7.8, 5.0), layout="constrained")
    ax.axvspan(delta.min(), delta_boundary, color=SHADE, zorder=0)
    ax.axvline(delta_boundary, color=NEUTRAL, linestyle=(0, (4, 3)), linewidth=2.0, zorder=1)
    for theta in (1, 2):
        sub = table[table["theta"] == theta]
        ax.plot(sub["delta_bar"], sub["sigma_crit_sq_interior"], color=COLORS[theta], zorder=3)
    ax.axhline(1.0 / (LAMBDA_STAR * TAU0), color=COLORS[1], linestyle=":", linewidth=2.2, zorder=2)
    ax.text(9.6, 1.10, r"glycolytic lag ($\theta=1$)", color=COLORS[1], fontsize=18)
    ax.text(4.25, 1.82, r"gluconeogenic lag ($\theta=2$)", color=COLORS[2], fontsize=18)

    ax.set_xlabel(r"mean log growth factor $\bar\delta$")
    ax.set_ylabel(r"critical variance $\sigma_{\zeta,\mathrm{crit}}^2$")
    ax.set_xlim(delta.min(), delta.max())
    ax.set_ylim(0.0, 3.15)
    sns.despine(ax=ax)

    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"critical_variance.{ext}", bbox_inches="tight")
    print(csv)
    print(FIG_DIR / "critical_variance.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
