#!/usr/bin/env python3
"""Main Fig. 4: many resources, three hedging strategies and the local map.

Top row
  A  mechanism: M resources with transitions w_{a|b}; proteome of a cell growing on b
  B  three strategies as small populations of 4 cells: now-or-later (spread in f), mixed, all-in (spread in q)
Bottom row
  C  regime map of the homogeneous resident (glycolytic lag) in (lambda_opt tau_0, sigma_zeta), with the winners of
     the four-genotype competition overlaid
  D  now-or-later: critical noise sigma_zeta,c versus M (theory, rare-mutant invasion estimates)
  E  all-in: effective number of prepared futures <e^H> versus lambda_opt tau_0 (joint evolution of f, sigma_f, sigma_q, M >= 5)

Panels A, B, the map of C and the theory lines of D need no data.  The points of C, D and E are read from the tables written by
pipelines/fig4/run.py in data/supporting (manyR_competition_map_points.csv, manyR_threshold_vs_M.csv, manyR_prepared_futures.csv); a panel whose
table is missing is drawn without data and a note is printed.  Output: figures/main_manyR_strategies.{pdf,png}.

Parameters of the theory lines of panel D: lambda* = 1.1, lambda_max = 2.85, tau_0 = 1, deltabar = log 7 (D_bar = 7); they give the values quoted
in the Results (glycolytic 1.193, gluconeogenic 1.67 at M = 2 and 1.22 at M = 16).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import matplotlib
import matplotlib.colors
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from matplotlib.patches import Circle, FancyArrowPatch, PathPatch, Rectangle, Wedge
from matplotlib.path import Path as MPath

import build_main_manyR_q_figure as base
import build_supp_manyR_regime_map as regime
import build_main_R2_evolution_figure as evo   # style (set_style) and slate/teal palette shared with Figs. 2-3

DATA_DIR = ROOT / "data" / "supporting"
FIG_DIR = ROOT / "figures"
FIG_BASENAME = "main_manyR_strategies"

# inputs of the data panels (tables written by pipelines/fig4/run.py)
THRESHOLD_CSV = DATA_DIR / "manyR_threshold_vs_M.csv"             # M, lag_type, protocol_label, sigma_zeta_crit_numeric, ci_low_eff, ci_high_eff, ...
COMPETITION_CSV = DATA_DIR / "manyR_competition_map_points.csv"   # lambda_opt_tau0, sigma_zeta, winner, M, deltabar
PREPARED_CSV = DATA_DIR / "manyR_prepared_futures.csv"            # runs started at sigma_q = 0.1: M, x_target, rep, x_real (realized <lambda tau_0>_post), eH, ...

# model parameters of the theory lines in panel D (see module docstring)
LSTAR, LMAX, TAU0, DBAR = 1.1, 2.85, 1.0, float(np.log(7.0))

NOW = "#6D99B1"  # "grow now" slice, as in Fig. 1
FUTURES = ["#ECB85C", "#D55E00", "#8F6A50", "#009E73"]  # Fig. 1 "future" yellow, then Okabe-Ito
EDGE = "#1A1A1A"
P_SECTOR_TEXT = "#2E5266"   # "P sector" label colour of Fig. 1
LATER_TEXT = "#C9992E"       # "later" amber of Fig. 1
TEXT = base.TEXT
GLYC, GNEO = base.GLYC, base.GNEO

# Colours of the STRATEGIES (panel C, row titles of B). They are deliberately different from the colours of the RESOURCES / P-sector slices
# of panels A and B (blue "now", yellow, orange, pink, green) and from the lag colours of panel D (teal, plum).
STRATEGY = {"homogeneous": evo.HOMO_COLOR, "now_or_later": "#0E56F5", "all_in": "#FC4AAA", "both": "#8424A2"}
# now-or-later (blue) + all-in (magenta) = mixed (violet): the midpoint in CIELAB with the lightness lowered, so that the three categories and the slate differ in
# lightness too (min dE 27 under deutan/protan/tritan simulation; >= 36 from the resource and lag colours)


def lighten(color: str, amount: float = 0.82) -> tuple[float, float, float]:
    """Mix a colour with white (amount = share of white): region backgrounds in the strategy hues."""
    rgb = np.array(matplotlib.colors.to_rgb(color))
    return tuple(rgb + (1.0 - rgb) * amount)


WINNERS = {  # winner of the four-genotype competition -> (label, face color)
    "homogeneous": ("homogeneous", STRATEGY["homogeneous"]),         # slate, as the homogeneous genotype of Figs. 2-3
    "now_or_later": (r"now-or-later ($\sigma_f$)", STRATEGY["now_or_later"]),
    "all_in": (r"all-in ($\sigma_q$)", STRATEGY["all_in"]),
    "both": ("mixed", STRATEGY["both"]),
}


def pie(ax, x, y, r, f, q, lw=1.7):
    """Fig.-1-style pie of the metabolic sector: slice f for current growth, (1-f) q_a for future a.
    Slices start at 12 o'clock and run clockwise, futures first, as in Fig. 1."""
    angle = 90.0
    for share, color in zip(q, FUTURES):
        sweep = 360.0 * (1.0 - f) * share
        if sweep > 1e-3:
            ax.add_patch(Wedge((x, y), r, angle - sweep, angle, facecolor=color, edgecolor=EDGE, lw=lw, joinstyle="round"))
        angle -= sweep
    ax.add_patch(Wedge((x, y), r, angle - 360.0 * f, angle, facecolor=NOW, edgecolor=EDGE, lw=lw, joinstyle="round"))
    ax.add_patch(Circle((x, y), r, facecolor="none", edgecolor=EDGE, lw=lw * 1.3))


def draw_tube(ax, x, y, color, tilt_deg=-35.0, w=0.46, length=1.2, fill=0.45, lw=1.7, z=3):
    """Test tube with coloured liquid, tilted like in Omer et al. (mouth to the upper right): rounded bottom, thick black outline, rim,
    liquid surface horizontal. (x, y) is the centre of the tube."""
    t = np.deg2rad(tilt_deg)
    rot = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
    th = np.linspace(np.pi, 2 * np.pi, 28)
    arc = np.column_stack([(w / 2) * np.cos(th), (-length / 2 + w / 2) + (w / 2) * np.sin(th)])
    body = np.vstack([[-w / 2, length / 2], arc, [w / 2, length / 2]]) @ rot.T + [x, y]
    rim = np.array([[-w / 2 - 0.08, length / 2], [w / 2 + 0.08, length / 2]]) @ rot.T + [x, y]
    level = body[:, 1].min() + fill * (body[:, 1].max() - body[:, 1].min())
    verts = np.vstack([body, body[:1]])                       # explicit closing vertex: Path(closed=True) would drop the last point
    codes = [MPath.MOVETO] + [MPath.LINETO] * (len(body) - 1) + [MPath.CLOSEPOLY]
    clip = PathPatch(MPath(verts, codes), transform=ax.transData)
    liquid = Rectangle((x - 2, y - 2), 4, level - (y - 2), facecolor=color, edgecolor="none", zorder=z)
    ax.add_patch(liquid)
    liquid.set_clip_path(clip)
    ax.plot(body[:, 0], body[:, 1], color=EDGE, lw=lw, solid_joinstyle="round", solid_capstyle="round", zorder=z + 1)
    ax.plot(rim[:, 0], rim[:, 1], color=EDGE, lw=lw, solid_capstyle="round", zorder=z + 1)


def plot_mechanism(ax: plt.Axes) -> None:
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.set_aspect("equal")
    ax.axis("off")
    # resource graph, M = 5: regular pentagon (equal axes), current resource b at the top; arrows mirror-symmetric about the vertical axis
    cx, cy, rad = 2.3, 3.05, 1.7
    angles = np.pi / 2 + 2 * np.pi * np.arange(5) / 5
    pos = np.column_stack([cx + rad * np.cos(angles), cy + rad * np.sin(angles)])
    colors = [NOW] + FUTURES
    for k in range(1, 5):
        curv = 0.08 if k in (1, 2) else -0.08          # left vertices curve one way, right vertices the other
        ax.add_patch(
            FancyArrowPatch(pos[0], pos[k], arrowstyle="-|>", mutation_scale=9, lw=1.4, color="0.2",
                            shrinkA=16, shrinkB=16, connectionstyle=f"arc3,rad={curv}")
        )
    for k, (x, y) in enumerate(pos):
        draw_tube(ax, x, y, colors[k])
        lx, ly = x + 0.98 * np.cos(angles[k]), y + 0.98 * np.sin(angles[k])        # label on the outer side
        ax.text(lx, ly, "$b$" if k == 0 else f"$a_{k}$", ha="center", va="center", color=EDGE, fontsize=9.0, zorder=4)
    ax.text(cx, cy, r"$w_{a|b}$", ha="center", va="center", fontsize=9.0, color=TEXT,
            bbox=dict(boxstyle="round,pad=0.1", fc="white", ec="none", alpha=0.85), zorder=5)
    # P sector of a cell growing on b
    px, py, pr = 7.45, 3.25, 1.4
    f_now = 0.55
    pie(ax, px, py, pr, f_now, [0.25, 0.25, 0.25, 0.25], lw=2.0)
    ax.text(px, py + pr + 0.45, r"P sector on $b$", ha="center", va="bottom", fontsize=8.4, color=P_SECTOR_TEXT)
    ax.text(px - 0.55, py - 0.35, "$f$", ha="center", va="center", fontsize=11.5, color=EDGE)
    r_arc = pr + 0.02                                              # labels sit just outside the pie
    end_later = 90.0 - 360.0 * (1.0 - f_now)                       # the future slices run clockwise from 12 o'clock
    ang_later = np.deg2rad(-28.0)                                  # label of the future slices: lower right of the pie
    ax.text(px + (pr + 0.12) * np.cos(ang_later), py + (pr + 0.12) * np.sin(ang_later), "$(1-f)\\,q_{a|b}$", ha="left", va="center",
            fontsize=9.0, color=EDGE)
    mid_now = np.deg2rad(225.0)
    ax.text(px + (r_arc + 0.12) * np.cos(mid_now), py + (r_arc + 0.12) * np.sin(mid_now), "now", ha="right", va="top", fontsize=9.0, color=NOW, style="italic")
    base.add_panel_label(ax, "A", x=-0.02, y=0.98)


def concentrated(i: int, weight: float, n: int = 4) -> np.ndarray:
    """Preparedness weights concentrated on future i with the given weight, the rest shared evenly."""
    q = np.full(n, (1.0 - weight) / (n - 1))
    q[i % n] = weight
    return q


def plot_strategies(ax: plt.Axes) -> None:
    """Three strategies, 4 cells each (M = 5: four futures): now-or-later, mixed, all-in."""
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 6.2)
    ax.set_aspect("equal")
    ax.axis("off")
    r = 0.52
    xs = 4.62 + np.arange(4) * 1.55        # right edge of the last pie aligned with the right margin of panel E
    rows = [  # (y, title, subtitle, list of (f, q), colour of the title = colour of the strategy in panel C)
        (5.35, "now-or-later", r"cells differ only in $f$", [(f, [0.25] * 4) for f in (0.30, 0.48, 0.64, 0.80)]),
        (3.55, "mixed", r"cells differ in $f$ and in $q$", [(f, concentrated(i, 0.55)) for i, f in enumerate((0.34, 0.48, 0.60, 0.68))]),
        (1.75, "all-in", "cells differ only in $q$\nand specialize in one transition", [(0.55, concentrated(i, 1.0)) for i in range(4)]),
    ]
    row_colors = [STRATEGY["now_or_later"], STRATEGY["both"], STRATEGY["all_in"]]
    for (y, title, sub, cells), tcolor in zip(rows, row_colors):
        for x, (f, q) in zip(xs, cells):
            pie(ax, x, y, r, f, q, lw=1.25)    # thinner outline than panel A: thin slices must stay coloured
        ax.text(2.15, y + 0.05, title.replace("-or-", "-or-\n") if title == "now-or-later" else title, ha="left", va="center",
                fontsize=9.4, fontweight="normal", color=tcolor, linespacing=1.0)
        ax.text(xs.mean(), y - r - 0.2, sub, ha="center", va="top", fontsize=8.2, color="0.2")
    base.add_panel_label(ax, "B", x=0.16, y=0.98)          # just left of the row titles


def plot_map(ax: plt.Axes, legend: bool = True, show_undecided: bool = False) -> bool:
    """Panel C: local stability regions of the homogeneous resident, glycolytic lag, with competition winners."""
    regime.draw_map(ax, 1.0, (0.25, 8.0), (0.0, 2.5), "black", [0.25, 0.5, 1, 2, 4, 8], lw=3.2 * 2 / 3, zorder=10, mark_crossing=False,
                    region_colors=("#EDEDED", lighten(STRATEGY["now_or_later"]), lighten(STRATEGY["all_in"]), lighten(STRATEGY["both"])))   # thin black curves above the points
    ax.set_box_aspect(1)
    ax.set_xlabel(r"lag/growth time $\lambda_{\rm opt}\tau_0$")
    ax.set_ylabel(r"environmental noise $\sigma_\zeta$")
    for x, y, text, ha in ((0.27, 0.1, "neither", "left"), (0.27, 2.4, "now-or-later", "left"),
                           (7.6, 0.1, "all-in", "right"), (7.6, 2.4, "mixed", "right")):
        ax.text(x, y, text, ha=ha, va="center", fontsize=7.6, color=TEXT, zorder=8,
                bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none", alpha=0.8))
    have_points = False
    if COMPETITION_CSV.exists():  # (no legend in the main figure: the colours are those of the region labels)
        data = pd.read_csv(COMPETITION_CSV)
        many = len(data) > 100                                  # dense campaign: small markers, no outline
        size = max(2.0, 10.0 * np.sqrt(100.0 / len(data))) if many else 30.0
        edge = 0.0 if many else 0.8
        for key, (_, color) in WINNERS.items():
            sub = data[data["winner"].eq(key)]
            ax.scatter(sub["lambda_opt_tau0"], sub["sigma_zeta"], s=size, color=color, edgecolor="white" if edge else "none", linewidth=edge, zorder=5)
        if show_undecided:
            und = data[data["winner"].eq("undecided")]
            ax.scatter(und["lambda_opt_tau0"], und["sigma_zeta"], s=size * 1.2, marker="X", color="black", edgecolor="white", linewidth=0.3, zorder=6)
        have_points = True
    else:
        print(f"[note] competition points not found: {COMPETITION_CSV.name} (panel C drawn without points)")
    if legend:
        handles = [Line2D([0], [0], marker="o", lw=0, markerfacecolor=c, markeredgecolor="white", markersize=5.6, label=lab)
                   for _, (lab, c) in WINNERS.items()]
        if show_undecided:
            handles.append(Line2D([0], [0], marker="X", lw=0, markerfacecolor="black", markeredgecolor="white", markersize=5.8, label="undecided"))
        ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.24), ncol=3, handletextpad=0.2,
                  columnspacing=0.9, fontsize=7.4, title="winner of the 4-genotype competition", title_fontsize=7.6)
    base.add_panel_label(ax, "C", x=-0.2)
    return have_points


def sigma_crit_theory(m: np.ndarray) -> dict[str, np.ndarray]:
    """Critical noise sigma_zeta,c of now-or-later hedging versus M (Methods, symmetric transitions)."""
    glyc = np.sqrt(1.0 / DBAR + 1.0 / (LSTAR * TAU0)) * np.ones_like(m, dtype=float)
    gneo = np.sqrt(2.0 / DBAR * (1.0 + np.sqrt(DBAR * LMAX) / np.sqrt((m - 1.0) * (LMAX - LSTAR) * LSTAR * TAU0)))
    return {"glyc": glyc, "gneo": gneo}


def plot_threshold_vs_m(ax: plt.Axes) -> bool:
    """Panel D: theory lines from the closed forms; rare-mutant estimates from the threshold table if present."""
    m = np.linspace(2, 16, 200)
    theory = sigma_crit_theory(m)
    ax.plot(m, theory["glyc"], color=GLYC, lw=2.2)
    ax.plot(m, theory["gneo"], color=GNEO, lw=2.2)
    have_points = False
    if THRESHOLD_CSV.exists():
        data = pd.read_csv(THRESHOLD_CSV)
        data = data[(~data["is_placeholder"].astype(bool)) & data["protocol_label"].eq("invasion")]
        # legacy lag_type labels: carbon = glycolytic, gluco = gluconeogenic
        for lag_type, color in (("carbon", GLYC), ("gluco", GNEO)):
            sub = data[data["lag_type"].eq(lag_type)].sort_values("M")
            ax.scatter(sub["M"], sub["sigma_zeta_crit_numeric"], color=color, edgecolor="black", linewidth=0.7, s=28, zorder=4)
        have_points = True
    else:
        print(f"[note] rare-mutant thresholds not found: {THRESHOLD_CSV.name} (panel D drawn with theory only)")
    ax.set_box_aspect(1)
    ax.set_xlabel(r"number of resources $M$")
    ax.set_ylabel(r"critical noise $\sigma_{\zeta,c}$")
    ax.set_xticks([2, 4, 6, 8, 10, 12, 14, 16])
    ax.set_xlim(1.3, 16.7)
    ax.set_ylim(0.0, 1.9)
    handles = [
        Line2D([0], [0], color=GLYC, lw=2.2, label="glycolytic"),
        Line2D([0], [0], color=GNEO, lw=2.2, label="gluconeogenic"),
    ]
    ax.legend(handles=handles, loc="upper right", handlelength=1.5, labelspacing=0.25)
    sns.despine(ax=ax)
    base.add_panel_label(ax, "D", x=-0.2)
    return have_points


def plot_prepared_futures(ax: plt.Axes) -> bool:
    """Panel E: <e^H> versus the control coordinate lambda_opt tau_0 of the homogeneous resident (x_target; the realized <lambda tau_0>_post of the evolved
    populations is endogenous and jumps across the switch). Joint evolution of f, sigma_f, sigma_q at sigma_zeta = 0.4, below the now-or-later
    threshold, sigma_q cap 10, start sigma_q = 0.1; median over replicates, one colour per M."""
    have = PREPARED_CSV.exists()
    if have:
        data = pd.read_csv(PREPARED_CSV)
        ms = sorted(int(v) for v in data["M"].unique())
        palette = sns.blend_palette(["#A9C3C7", evo.HET_COLOR, evo.HOMO_COLOR], n_colors=max(len(ms), 2))   # slate/teal ramp as in Figs. 2-3
        for color, m in zip(palette, ms):
            sub = data[data["M"].astype(int).eq(m)].groupby("x_target", as_index=False)[["eH"]].median().sort_values("x_target")
            ax.plot(sub["x_target"], sub["eH"], color=color, marker="o", ms=4.8, markeredgecolor="black", markeredgewidth=0.7, lw=2.2)
            ax.text(0.52, float(m - 1) + 0.45, rf"$M={m}$", ha="left", va="bottom", fontsize=6.8, color=color)   # above the plateau (no legend)
    else:
        print(f"[note] prepared-futures table not found: {PREPARED_CSV.name} (panel E drawn without data)")
        ax.text(0.5, 0.5, "run pipelines/fig4/run.py", transform=ax.transAxes, ha="center", va="center", fontsize=8.0, color="0.55")
    ax.set_xlim(0.5, 1.8)
    ax.set_ylim(0.0, 12.2)
    ax.axvline(1.0, color="0.35", lw=0.9, ls=(0, (3, 2)), zorder=0)
    ax.axhline(1.0, color="0.35", lw=0.9, ls=(0, (3, 2)), zorder=0)
    ax.set_box_aspect(1)
    ax.set_xlabel(r"$\lambda_{\rm opt}\tau_0$")
    ax.set_ylabel(r"prepared futures $\langle e^H\rangle$")
    sns.despine(ax=ax)
    base.add_panel_label(ax, "E", x=-0.2)
    return have


def align_panel_letters(fig, ax_a, ax_c) -> None:
    """Put the letter A at the same horizontal position (figure coordinates) as the letter C."""
    for ax in (ax_a, ax_c):
        ax.apply_aspect()
    tc = next(t for t in ax_c.texts if t.get_text() == "C")
    ta = next(t for t in ax_a.texts if t.get_text() == "A")
    x_disp = ax_c.transAxes.transform(tc.get_position())[0]
    x_ax = ax_a.transAxes.inverted().transform((x_disp, 0.0))[0]
    ta.set_position((x_ax, ta.get_position()[1]))


def build_figure():
    """Draw the figure; returns (fig, have_c, have_d, have_e). No file is written."""
    evo.set_style()
    plt.rcParams["legend.frameon"] = False       # no boxes around legends
    fig = plt.figure(figsize=(7.15, 4.75))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.0, 0.86], left=0.08, right=0.985, bottom=0.105, top=0.98, hspace=0.08)
    top = gs[0].subgridspec(1, 2, wspace=0.05, width_ratios=[1.0, 1.0])
    bottom = gs[1].subgridspec(1, 3, wspace=0.42)
    ax_a, ax_b = fig.add_subplot(top[0, 0]), fig.add_subplot(top[0, 1])
    ax_c, ax_d, ax_e = (fig.add_subplot(bottom[0, k]) for k in range(3))

    plot_mechanism(ax_a)
    plot_strategies(ax_b)
    have_c = plot_map(ax_c, legend=False)
    have_d = plot_threshold_vs_m(ax_d)
    have_e = plot_prepared_futures(ax_e)
    align_panel_letters(fig, ax_a, ax_c)
    return fig, have_c, have_d, have_e


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.parse_args()
    fig, have_c, have_d, have_e = build_figure()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("pdf", "png"):
        fig.savefig(FIG_DIR / f"{FIG_BASENAME}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(FIG_DIR / f"{FIG_BASENAME}.png", "| data connected: C", have_c, "D", have_d, "E", have_e)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
