#!/usr/bin/env python3
"""Main Fig. 5: joint evolution of mean allocation, sigma_f and sigma_q in the four regions of the map of Fig. 4C (M = 5, glycolytic lag, deltabar = 3.5), from four initial
conditions (sigma_f, sigma_q) = (0.01, 0.1), (0.15, 0.1), (0.01, 3), (0.15, 3), two histories each (data/sims/supp_manyR_fig5_long_v01__*).
Light data: data/supporting/<prefix>_trajectories.csv (biomass-weighted sigma_f^B, sigma_q^B every `--every` cycles), built from data/sims/<prefix>__*.
Layouts: 'grid' (2 x 2, one colour per region, one shade per initial condition; the figure of the paper, written to figures/main_fig5_evolution.{pdf,png}),
'single' (one panel, all regions), 'time' (sigma_f(d), sigma_q(d)); the last two are previews written to figures/main_fig5_<layout>.png.
usage: build_main_fig5_evolution_figure.py [--prefix supp_manyR_fig5_long_v01] [--every 1000] [--prepare] [--layout grid|single|time|all]"""
from __future__ import annotations
import argparse, glob, os, sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import seaborn as sns
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_main_manyR_strategies_figure as fig4
evo, base = fig4.evo, fig4.base

DEFAULT_PREFIX = "supp_manyR_fig5_long_v01"
LIGHT = ROOT / "data" / "supporting"
REGIONS = {"neither": "homogeneous", "allin": "all_in", "nol": "now_or_later", "mixed": "both"}      # run tag -> strategy colour of Fig. 4C
LABEL = {"neither": "neither", "allin": "all-in", "nol": "now-or-later", "mixed": "mixed"}
INITS = ["ll", "hl", "lh", "hh"]
CAP = 10.0


def csv_path(prefix: str) -> Path:
    return LIGHT / f"{prefix}_trajectories.csv"


def prepare(prefix: str = DEFAULT_PREFIX, every: int = 1000) -> None:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from analyze_supp_manyR_fq_both_evolution import snapshots
    rows = []
    for d in sorted(glob.glob(str(ROOT / "data" / "sims" / f"{prefix}__*"))):
        raws = list(Path(d).glob("raw_sigmazeta_*.csv"))
        if not raws:
            continue
        tag = Path(d).name.split("__", 1)[1].split("_"); sn = snapshots(raws[0], every)
        for r in sn.itertuples():
            rows.append(dict(region=tag[1], init=tag[2], rep=int(tag[3][3:]), cycle=r.cycle, sf=r.sf, sq=r.sq, f=r.f))
    LIGHT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).round(6).to_csv(csv_path(prefix), index=False); print("wrote", csv_path(prefix), len(rows))


def shades(color: str) -> dict:
    c = np.array(mcolors.to_rgb(color)); w = np.ones(3); k = np.zeros(3)
    ramp = [c * 0.45 + w * 0.55, c * 0.75 + w * 0.25, c, c * 0.72 + k * 0.28]
    return {i: tuple(np.clip(v, 0, 1)) for i, v in zip(INITS, ramp)}


def region_color(r: str) -> str:
    return fig4.STRATEGY[REGIONS[r]]


def draw_traj(ax, df, cols, floor=1e-3, lw=1.5, alpha=0.95, ms=4.8):
    for (init, rep), g in df.groupby(["init", "rep"]):
        x, y = np.maximum(g.sf.to_numpy(), floor), np.maximum(g.sq.to_numpy(), floor); c = cols[init]
        ax.plot(x, y, color=c, lw=lw, alpha=alpha, solid_capstyle="round", zorder=3)
        ax.plot(x[0], y[0], marker="s", ms=ms - 0.6, mfc="white", mec=c, mew=1.1, zorder=4)
        ax.plot(x[-1], y[-1], marker="o", ms=ms, mfc=c, mec="black", mew=0.7, zorder=5)


def style_plane(ax, bound_line=True):
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(7e-4, 0.5); ax.set_ylim(7e-3, 40 if not bound_line else 18)
    if bound_line:
        ax.axhline(CAP, color="0.65", lw=0.9, ls=(0, (3, 2)), zorder=0)
    ax.set_box_aspect(1); sns.despine(ax=ax); ax.minorticks_off()
    ax.set_xticks([1e-3, 1e-2, 1e-1]); ax.set_yticks([1e-2, 1e-1, 1, 10])


def build(layout: str, df: pd.DataFrame):
    evo.set_style()
    if layout == "grid":
        fig, axes = plt.subplots(2, 2, figsize=(3.55, 3.7), constrained_layout=True)
        order = [["nol", "mixed"], ["neither", "allin"]]
        for i, row in enumerate(order):
            for j, reg in enumerate(row):
                ax = axes[i, j]; draw_traj(ax, df[df.region == reg], shades(region_color(reg))); style_plane(ax, bound_line=False)
                ax.text(10 ** (0.5 * (np.log10(7e-4) + np.log10(0.5))), 24.0, LABEL[reg], color=region_color(reg), fontsize=8.8, fontweight="bold", ha="center", va="center")
                base.add_panel_label(ax, "ABCD"[2 * i + j], x=-0.2)
                if i == 0 and j == 0:      # start / end legend, as in Fig. 3A (lower left here, where panel A is empty)
                    ax.legend(handles=[ax.scatter([], [], marker="s", facecolors="white", edgecolors="0.25", s=26, linewidths=1.1, label="start"),
                                       ax.scatter([], [], marker="o", color="0.25", s=29, label="end")],
                              frameon=False, loc="lower left", bbox_to_anchor=(0.01, -0.02), handletextpad=0.25, borderpad=0.1)
                if j == 0: ax.set_ylabel("variability in $q$\n" + r"$\bar\sigma_q^B$")
                if i == 1: ax.set_xlabel("variability in $f$\n" + r"$\bar\sigma_f^B$")
    elif layout == "single":
        fig, ax = plt.subplots(figsize=(3.55, 3.55), constrained_layout=True)
        for reg in REGIONS:
            draw_traj(ax, df[df.region == reg], shades(region_color(reg)), lw=0.9, alpha=0.55, ms=5.6)
        style_plane(ax); ax.set_ylim(7e-3, 45); ax.set_xlabel(r"$\bar\sigma_f^B$"); ax.set_ylabel(r"$\bar\sigma_q^B$")
        for reg, (x, y, ha) in {"nol": (0.1, 0.0115, "right"), "mixed": (0.06, 22.0, "center"), "allin": (0.004, 22.0, "center"), "neither": (0.0016, 0.0115, "left")}.items():
            ax.text(x, y, LABEL[reg], color=region_color(reg), fontsize=8.6, ha=ha, va="center", fontweight="bold")
    elif layout == "time":
        fig, axes = plt.subplots(1, 2, figsize=(7.15, 3.2), constrained_layout=True)
        for ax, col, lab in ((axes[0], "sf", r"$\bar\sigma_f^B$"), (axes[1], "sq", r"$\bar\sigma_q^B$")):
            for reg in REGIONS:
                cols = shades(region_color(reg))
                for (init, rep), g in df[df.region == reg].groupby(["init", "rep"]):
                    ax.plot(g.cycle / 1e3, np.maximum(g[col], 1e-3), color=cols[init], lw=1.3, alpha=0.95)
            ax.set_yscale("log"); ax.set_xlabel(r"serial dilution cycles $d$ ($10^3$)"); ax.set_ylabel(lab); sns.despine(ax=ax); ax.set_box_aspect(0.85)
        axes[0].set_ylim(7e-4, 0.5); axes[1].set_ylim(7e-3, 18); axes[1].axhline(CAP, color="0.65", lw=0.9, ls=(0, (3, 2)), zorder=0)
        base.add_panel_label(axes[0], "A", x=-0.2); base.add_panel_label(axes[1], "B", x=-0.2)
    return fig


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--prefix", default=DEFAULT_PREFIX); ap.add_argument("--every", type=int, default=1000)
    ap.add_argument("--prepare", action="store_true"); ap.add_argument("--layout", default="grid"); a = ap.parse_args()
    if a.prepare or not csv_path(a.prefix).exists():
        prepare(a.prefix, a.every)
    df = pd.read_csv(csv_path(a.prefix)); out = ROOT / "figures"; out.mkdir(parents=True, exist_ok=True)
    for lay in (["grid", "single", "time"] if a.layout == "all" else [a.layout]):
        fig = build(lay, df)
        if lay == "grid":        # the layout of the paper: PDF + PNG named as in the manuscript
            for ext in ("pdf", "png"):
                fig.savefig(out / f"main_fig5_evolution.{ext}", dpi=200, bbox_inches="tight", pad_inches=0.02)
            print(out / "main_fig5_evolution.pdf")
        else:
            fig.savefig(out / f"main_fig5_{lay}.png", dpi=200, bbox_inches="tight", pad_inches=0.02); print(out / f"main_fig5_{lay}.png")
        plt.close(fig)
