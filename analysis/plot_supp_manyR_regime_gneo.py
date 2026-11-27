#!/usr/bin/env python3
"""Numerical region plots of the gluconeogenic lag (supplement, numerical results): winners of the four-genotype competition (H, F, Q, B; sigma_f = 0.02, sigma_q = 0.05,
M = 5) over the plane (lambda_opt tau_0 / r_opt, sigma_zeta). First panel: symmetric transitions, with the analytic regions of Fig. S4 (right) behind the points. Other panels:
circular non-symmetric transitions (probabilities of the switch b -> b+1..b+4 shown in the inset) with the mode-resolved boundaries (x_star). Each panel carries a small inset with the
flask scheme of main Fig. 4A, arrows with width proportional to the transition probability and the probability written next to them.
Reads data/sims/<prefix>_{sym,circ,circ2,circ4}_v01_b*_combined/{runs,manifest}.csv (panels whose runs are missing are skipped; the manifest is the plan, with r_opt and n_eff);
writes data/supporting/<out>_points.csv and figures/<out>.{pdf,png}.   usage: plot_supp_manyR_regime_gneo.py [--out supp_manyR_regime_gneo] [--prefix supp_manyR_regime_gneo_final]"""
import argparse, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import seaborn as sns
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_main_manyR_strategies_figure as fig4
import build_supp_manyR_regime_map as rm

ROOT = Path(__file__).resolve().parents[1]
ap = argparse.ArgumentParser(); ap.add_argument("--out", default="supp_manyR_regime_gneo"); ap.add_argument("--prefix", default="supp_manyR_regime_gneo_final", help="prefix of the simulation directories data/sims/<prefix>_<tag>_v01_b*_combined"); a = ap.parse_args()
NAME = {"H": "homogeneous", "F": "now_or_later", "Q": "all_in", "B": "both"}
S = fig4.STRATEGY
PANELS = {"sym": ("symmetric transitions", (0.25, 0.25, 0.25, 0.25)), "circ": ("mildly asymmetric transitions", (0.5, 0.25, 0.15, 0.1)),
          "circ2": ("strongly asymmetric transitions", (0.7, 0.15, 0.1, 0.05)), "circ4": ("extremely asymmetric transitions", (0.8, 0.1, 0.06, 0.04))}
pts, TAGS = [], []
for tag in PANELS:
    dirs = sorted((ROOT / "data/sims").glob(f"{a.prefix}_{tag}_v01_b*_combined"))
    dirs = [d for d in dirs if (d / "runs.csv").exists() and (d / "manifest.csv").exists()]
    if not dirs:
        continue
    TAGS.append(tag)
    for d in dirs:
        runs = pd.read_csv(d / "runs.csv")
        plan = pd.read_csv(d / "manifest.csv")[["run_id", "r_opt", "n_eff"]]
        r = runs.merge(plan, on="run_id")
        r["x_g"] = r.lambda_opt_tau0 / r.r_opt
        r["winner_name"] = np.where(r.stopping_reason == "dominance", r.winner.map(NAME), "undecided")
        r["transitions"] = tag
        pts.append(r[["point", "transitions", "x_g", "sigma_zeta_measured", "winner_name", "sigma_D", "deltabar", "tau0", "final_cycle", "n_eff", "sf", "sq"]])
if not pts:
    sys.exit(f"no simulation output found for prefix {a.prefix} in data/sims")
(ROOT / "data/supporting").mkdir(parents=True, exist_ok=True); (ROOT / "figures").mkdir(exist_ok=True)
P = pd.concat(pts, ignore_index=True); P.to_csv(ROOT / f"data/supporting/{a.out}_points.csv", index=False)


def x_star(pi):
    """All-in boundary of the circulant environment, x_g* (second order in the spread of q, gluconeogenic lag, q^opt ~ sqrt(pi)): a switch to the target k gives
    s_k ~ pi_k Var(z_k) a_k (a_k - 2)/2 with a_k = lambda tau_0 / r_k = x_g/(S sqrt(pi_k)), Var(z_k) ~ (1 - q_k)/q_k, q_k = sqrt(pi_k)/S, S = sum sqrt(pi); the sum over k vanishes at
    x_g* = 2 S sum_k sqrt(pi_k) c_k / sum_k c_k, c_k = S/sqrt(pi_k) - 1 (= 2 for pi uniform). The f-spread boundary is sigma_zeta^2 x_g = 2 for every pi (the mean lag depends on pi only through n_eff)."""
    pi = np.asarray(pi, float); r = np.sqrt(pi); S = r.sum(); c = S / r - 1.0
    return 2.0 * S * (r * c).sum() / c.sum()


def flask_inset(ax, probs, pos=(0.565, 0.565, 0.43, 0.43)):
    """Minimal version of the Fig. 4A scheme: current resource b on top (blue flask), the four others below, arrows b -> a with line width proportional to the
    probability and the probability next to each arrow (no labels on the flasks)."""
    ia = ax.inset_axes(list(pos), zorder=30); ia.set_xlim(0.1, 4.5); ia.set_ylim(0.95, 5.45); ia.set_aspect("equal"); ia.axis("off")
    ia.add_patch(FancyBboxPatch((0.15, 1.0), 4.3, 4.4, boxstyle="round,pad=0.02,rounding_size=0.25", fc="white", ec="0.75", lw=0.8, alpha=0.93, zorder=0))
    cx, cy, rad = 2.3, 3.05, 1.55
    ang = np.pi / 2 + 2 * np.pi * np.arange(5) / 5
    xy = np.column_stack([cx + rad * np.cos(ang), cy + rad * np.sin(ang)])
    cols = [fig4.NOW] + list(fig4.FUTURES)
    for k in range(1, 5):
        p = probs[k - 1]
        ia.add_patch(FancyArrowPatch(xy[0], xy[k], arrowstyle="-|>", mutation_scale=5 + 5 * p, lw=0.35 + 4.2 * p, color="0.25", shrinkA=9, shrinkB=9,
                                     connectionstyle=f"arc3,rad={0.08 if k in (1, 2) else -0.08}", zorder=3))
        d = xy[k] - xy[0]; nrm = np.array([d[1], -d[0]]) / np.hypot(*d)
        nrm = nrm if nrm @ (0.5 * (xy[0] + xy[k]) - np.array([cx, cy])) > 0 else -nrm        # normal pointing away from the centre of the scheme
        lw_k = 0.35 + 4.2 * p
        rad_k = 0.08 if k in (1, 2) else -0.08
        t_k = 0.5 if k in (1, 4) else 0.76                                          # labels of the arrows to the lower flasks sit lower, clearly below the upper flasks
        curve_mid = xy[0] + t_k * d + 4 * t_k * (1 - t_k) * 0.5 * rad_k * np.array([d[1], -d[0]])   # point of the arc3 curve at parameter t_k
        mid = curve_mid + (0.26 + 0.045 * lw_k) * nrm + np.array([(-1.0 if k in (1, 2) else 1.0) * (0.16 + 0.02 * lw_k), 0.0])   # pushed horizontally away from the arrow
        ia.text(mid[0], mid[1], f"{p:g}", ha="center", va="center", fontsize=6.3, color="0.1", zorder=5,
                bbox=dict(boxstyle="round,pad=0.08", fc="white", ec="none", alpha=0.85))
    for k, (x, y) in enumerate(xy):
        fig4.draw_tube(ia, x, y, cols[k], w=0.40, length=0.95, lw=0.9, z=4)
    return ia


fig4.evo.set_style()
fig, axes = plt.subplots(1, len(TAGS), figsize=(3.55 * len(TAGS), 4.2), constrained_layout=True, squeeze=False); axes = axes[0]
bg = ("#EDEDED", fig4.lighten(S["now_or_later"]), fig4.lighten(S["all_in"]), fig4.lighten(S["both"]))
for ax, tag in zip(axes, TAGS):
    title, probs = PANELS[tag]
    rm.draw_map(ax, x_star(probs), (0.5, 12.0), (0.0, 2.5), "black", [0.5, 1, 2, 4, 8], lw=1.6, zorder=10, mark_crossing=False, region_colors=bg, curve_x0=2.0)
    g = P[(P.transitions == tag) & (P.winner_name != "undecided")]
    for w in ("homogeneous", "now_or_later", "all_in", "both"):
        s = g[g.winner_name == w]; ax.scatter(s.x_g, s.sigma_zeta_measured, s=6, color=S[w], lw=0, zorder=12)
    ax.set_title(title, fontsize=9, pad=8); ax.set_box_aspect(1); ax.set_xlabel(r"$\lambda_{\rm opt}\tau_0/r_{\rm opt}$")
    flask_inset(ax, probs)
axes[0].set_ylabel(r"$\sigma_\zeta$")
for ext in ("pdf", "png"):
    fig.savefig(ROOT / "figures" / f"{a.out}.{ext}", dpi=170, bbox_inches="tight", pad_inches=0.03)
print(ROOT / "figures" / f"{a.out}.pdf")
print(P.groupby(["transitions", "winner_name"]).size().unstack(fill_value=0))
