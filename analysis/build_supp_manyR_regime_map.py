#!/usr/bin/env python3
"""Supplementary figure: local stability map of the homogeneous resident for M > 2 resources.

Analytic, no simulation data. For the smooth branch (supplementary S4):
  glycolytic lag      z block > 0  <=>  x = lambda_opt tau_0   > 1,   epsilon block > 0  <=>  sigma_zeta^2 x   > 1
  gluconeogenic lag   z block > 0  <=>  x = lambda_opt tau_0/r > 2,   epsilon block > 0  <=>  sigma_zeta^2 x   > 2
The two boundaries meet at sigma_zeta = 1 and delimit four regions: neither block, only the epsilon
(now-or-later) block, only the z (all-in) block, and both.

Output: figures/supp_manyR_regime_map.{pdf,png}
"""
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns

FIG_DIR = ROOT / "figures"
FIG_BASENAME = "supp_manyR_regime_map"

GLYC = "#2A6F73"  # glycolytic lag (dark teal)
GNEO = "#9A5B78"  # gluconeogenic lag (muted plum)
NEITHER = "#EDEDED"
NOW_OR_LATER = "#0E56F5"  # strategy colours of main Fig. 4C (now-or-later blue, all-in magenta, mixed violet)
ALL_IN = "#FC4AAA"
BOTH = "#8424A2"
LIGHTEN = 0.82  # share of white, as in the regions of main Fig. 4C
TEXT = "#2F3437"
FONT = 14.0


def set_style() -> None:
    sns.set_theme(style="ticks", context="talk")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": FONT,
            "axes.labelsize": FONT,
            "axes.titlesize": FONT,
            "xtick.labelsize": FONT,
            "ytick.labelsize": FONT,
            "legend.fontsize": FONT,
            "axes.linewidth": 1.4,
            "xtick.major.width": 1.4,
            "ytick.major.width": 1.4,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "savefig.dpi": 300,
        }
    )


def lighten(color: str, amount: float = LIGHTEN) -> tuple[float, float, float]:
    """Mix a colour with white (amount = share of white)."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple(rgb + (1.0 - rgb) * amount)


def draw_map(ax: plt.Axes, x0: float, xlim: tuple[float, float], ylim: tuple[float, float], color: str,
             ticks: list[float], lw: float = 3.2, zorder: float = 2, mark_crossing: bool = True,
             region_colors: tuple[str, str, str, str] | None = None, curve_x0: float | None = None) -> None:
    """Four regions in the plane (x, sigma_zeta); x0 is the all-in threshold (1 or 2) and the
    epsilon block is positive above sigma_zeta = sqrt(x0/x)."""
    ymax = ylim[1]
    cx0 = x0 if curve_x0 is None else curve_x0      # the curve sigma = sqrt(cx0 / x) can differ from the vertical line x = x0 (non-symmetric transitions)
    left = np.logspace(np.log10(xlim[0]), np.log10(x0), 400)
    right = np.logspace(np.log10(x0), np.log10(xlim[1]), 400)
    curve = lambda x: np.minimum(np.sqrt(cx0 / x), ymax)  # noqa: E731

    if region_colors is None:      # default: the colours of the supplementary regime map
        ax.fill_between(left, 0, curve(left), color=NEITHER, lw=0)
        ax.fill_between(left, curve(left), ymax, color=NOW_OR_LATER, alpha=0.55, lw=0)
        ax.fill_between(right, 0, curve(right), color=ALL_IN, alpha=0.55, lw=0)
        ax.fill_between(right, curve(right), ymax, color=BOTH, alpha=0.55, lw=0)
    else:                          # opaque colours (neither, now-or-later, all-in, both)
        for xs_, lo_, hi_, c_ in ((left, 0, curve(left), region_colors[0]), (left, curve(left), ymax, region_colors[1]),
                                  (right, 0, curve(right), region_colors[2]), (right, curve(right), ymax, region_colors[3])):
            ax.fill_between(xs_, lo_, hi_, color=c_, lw=0)

    xs = np.logspace(np.log10(xlim[0]), np.log10(xlim[1]), 600)
    ax.plot(xs, np.where(np.sqrt(cx0 / xs) <= ymax, np.sqrt(cx0 / xs), np.nan), color=color, lw=lw, solid_capstyle="round", zorder=zorder)
    ax.plot([x0, x0], [0, ymax], color=color, lw=lw, solid_capstyle="round", zorder=zorder)
    if mark_crossing:
        ax.plot([x0], [1.0], marker="o", ms=9, color=color, mec="white", mew=1.5, zorder=max(zorder, 5))

    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.set_ylim(*ylim)
    ax.set_xticks(ticks)
    ax.set_xticklabels([f"{t:g}" for t in ticks])
    ax.minorticks_off()
    sns.despine(ax=ax)


def main() -> int:
    set_style()
    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.6), sharey=True)
    ylim = (0.0, 2.5)

    ax = axes[0]
    regions = (NEITHER, lighten(NOW_OR_LATER), lighten(ALL_IN), lighten(BOTH))
    draw_map(ax, 1.0, (0.2, 8.0), ylim, GLYC, [0.25, 0.5, 1, 2, 4, 8], region_colors=regions)
    ax.set_xlabel(r"$\lambda_{\rm opt}\tau_0$")
    ax.set_ylabel(r"$\sigma_\zeta$")
    ax.set_title("glycolytic lag", color=GLYC, pad=10)
    ax.text(0.27, 0.45, "neither", color=TEXT, ha="left", va="center")
    ax.text(0.27, 2.12, "now-or-later\nonly", color=TEXT, ha="left", va="center")
    ax.text(1.32, 0.28, "all-in\nonly", color=TEXT, ha="left", va="center")
    ax.text(5.9, 2.0, "both", color=TEXT, ha="right", va="center")

    ax = axes[1]
    draw_map(ax, 2.0, (0.4, 16.0), ylim, GNEO, [0.5, 1, 2, 4, 8, 16], region_colors=regions)
    ax.set_xlabel(r"$\lambda_{\rm opt}\tau_0\,/\,r^{\rm opt}$")
    ax.set_title("gluconeogenic lag", color=GNEO, pad=10)
    ax.text(0.54, 0.45, "neither", color=TEXT, ha="left", va="center")
    ax.text(0.54, 2.12, "now-or-later\nonly", color=TEXT, ha="left", va="center")
    ax.text(2.65, 0.28, "all-in\nonly", color=TEXT, ha="left", va="center")
    ax.text(11.8, 2.0, "both", color=TEXT, ha="right", va="center")

    fig.tight_layout(w_pad=2.0)
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{FIG_BASENAME}.{ext}", bbox_inches="tight", pad_inches=0.04)
    print(FIG_DIR / f"{FIG_BASENAME}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
