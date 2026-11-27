#!/usr/bin/env python3
"""Supplementary Fig. S5: robustness of the evolved variability to the mutation supply (clonal-interference regimes).
M=2, random dilution (sigma_D=1.5), fixed supply, one-axis mutations in (f, sigma_f), start at sigma_f=0.03.
Top (A-C): relative abundance of every lineage (log scale) in a window containing the takeover of four successive genotypes (window different in each panel),
one replicate per regime of mutation supply (mean mutant introduction time tau_mut = 10, 1e3, 4e4 cycles), colour = sigma_f.
Bottom: (D) biomass-weighted sigma_f versus serial dilution cycle, all replicates; (E) trajectories in the plane (mean f, biomass-weighted sigma_f) from the initial conditions.
Input: data/supporting/supp_R2_ci_regimes_{runs,series,windows}.csv (written by analysis/collect_supp_ci_regimes.py from data/sims/<prefix>_* ; any subset of the runs is accepted).
Output: figures/<out>.pdf and .png.
usage (from the repository root): python analysis/build_supp_ci_regimes_figure.py [--out supp_R2_ci_regimes]"""
import argparse
import os
import sys
from pathlib import Path
import numpy as np, pandas as pd
ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable
from matplotlib.lines import Line2D
import seaborn as sns
sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_main_R2_evolution_figure as evo

ap = argparse.ArgumentParser(); ap.add_argument("--out", default="supp_R2_ci_regimes"); a = ap.parse_args()
evo.set_style()
SUP = ROOT / "data" / "supporting"
MAKO = sns.color_palette("mako", 7)
REG = {"inv10": ("strong interference", r"$\mathcal{R}\approx400$", MAKO[1]), "inv1000": ("weak interference", r"$\mathcal{R}\approx4$", MAKO[3]),
       "inv40000": ("rare mutations", r"$\mathcal{R}\approx0.1$", MAKO[5])}
SHORT = {"inv10": "strong", "inv1000": "weak", "inv40000": "rare"}

try:
    RUNS = pd.read_csv(SUP / "supp_R2_ci_regimes_runs.csv"); SER = pd.read_csv(SUP / "supp_R2_ci_regimes_series.csv")
    WIN = pd.read_csv(SUP / "supp_R2_ci_regimes_windows.csv", dtype={"lin": "uint64"})
except FileNotFoundError as e:
    sys.exit(f"missing input table ({e.filename}); run analysis/collect_supp_ci_regimes.py first")

S = {}      # (regime, replicate) -> series of the main runs
IC = {}     # (regime, f0, sf0) -> series of the initial-condition runs, with the starting point prepended
for _, r in RUNS.iterrows():
    s = SER[SER.run == r.run].set_index("cycle").sort_index()
    if s.empty:
        continue
    if r.kind == "main":
        S[(r.regime, int(r.rep))] = s
    else:
        s = s.copy(); s.loc[0] = [r.sf0, r.f0, 1, r.run]
        IC[(r.regime, r.f0, r.sf0)] = s.sort_index()
reduced = bool((RUNS[RUNS.kind == "main"].ncycles_planned < 1e6).any()) or bool((RUNS.status != "complete").any())

Wf, Hf, P = 7.15, 5.4, 1.62
fig = plt.figure(figsize=(Wf, Hf))


def axes_in(x, y, w, h):
    return fig.add_axes([x / Wf, y / Hf, w / Wf, h / Hf])


norm = Normalize(vmin=0.0, vmax=0.032); cmap = sns.color_palette("flare", as_cmap=True)
ytop = Hf - 0.52 - P
for j, (key, (name, rr, col)) in enumerate(REG.items()):
    ax = axes_in(0.80 + j * (P + 0.28), ytop, P, P)
    w = WIN[WIN.run.str.endswith(f"{key}_rep1")]
    if len(w):
        lo, hi = w.cycle.min(), w.cycle.max()
        for _, d in w.groupby("lin"):
            d = d.sort_values("cycle")
            ax.plot(d.cycle / 1e3, d.x, color=cmap(norm(d.sigma_f.iloc[0])), lw=0.7, alpha=0.9)
        ax.set_xlim(lo / 1e3, hi / 1e3)
        ax.xaxis.set_major_locator(plt.MaxNLocator(3))
    else:
        ax.text(0.5, 0.5, "run missing", transform=ax.transAxes, ha="center", va="center", fontsize=8, color="0.4")
    ax.set_yscale("log"); ax.set_ylim(3e-9, 1.5); ax.set_yticks([1e-8, 1e-6, 1e-4, 1e-2, 1]); ax.minorticks_off()
    ax.set_title(name, color=col, fontsize=8.8, fontweight="bold", pad=4)
    ax.set_xlabel(r"serial dilution cycle $d$ ($10^3$)")
    if j == 0:
        ax.set_ylabel(r"relative abundance $x_i$")
    else:
        ax.tick_params(labelleft=False)
    ax.set_box_aspect(1); sns.despine(ax=ax); evo.add_panel_label(ax, "ABC"[j], x=-0.2 if j == 0 else -0.08)
cax = axes_in(0.80 + 3 * P + 2 * 0.28 + 0.16, ytop + 0.1 * P, 0.1, 0.8 * P)
cb = fig.colorbar(ScalarMappable(norm, cmap), cax=cax); cb.set_label(r"variability in $f$, $\sigma_f$"); cb.set_ticks([0.0, 0.01, 0.02, 0.03]); cb.set_ticklabels(["0.0", "0.01", "0.02", "0.03"]); cb.ax.minorticks_off()

ybot, Hb, Wb = 0.66, 1.85, 2.42
axD, axE = axes_in(0.92, ybot, Wb, Hb), axes_in(0.92 + Wb + 0.98, ybot, Wb, Hb)
for (key, k), s in S.items():
    axD.plot(s.index, s.sf_B, color=REG[key][2], lw=1.5, alpha=0.95)
tmax = max([s.index.max() for s in S.values()] or [3e6])
xhi = 8 * tmax
axD.set_xscale("log"); axD.minorticks_off(); axD.set_xticks([10.0 ** e for e in range(3, 9) if 10.0 ** e < xhi]); axD.set_xlim(3e2, xhi)
axD.set_xlabel(r"serial dilution cycle $d$"); axD.set_ylabel(r"variability in $f$, $\bar\sigma_f^B$")
axE.set_xlim(0.48, 0.62); axE.minorticks_off(); axE.set_xticks([0.5, 0.55, 0.6])
for ax in (axD, axE):
    ax.set_ylim(0.0, 0.032); ax.set_yticks([0.0, 0.01, 0.02, 0.03]); ax.set_yticklabels(["0.0", "0.01", "0.02", "0.03"])
axE.set_xlabel(r"mean allocation $\bar f$"); axE.set_ylabel(r"variability in $f$, $\bar\sigma_f^B$")
for (key, f0, sf0), s in IC.items():
    c = REG[key][2]
    axE.plot(s.f_mean, s.sf_B, color=c, lw=1.0, alpha=0.8)
    axE.scatter(s.f_mean.iloc[-1:], s.sf_B.iloc[-1:], marker="o", s=30, color=c, edgecolor="white", linewidth=0.5, zorder=6)
for f0, sf0 in sorted({(k[1], k[2]) for k in IC}):
    axE.scatter([f0], [sf0], marker="s", s=34, facecolor="white", edgecolor="0.25", linewidth=1.3, zorder=7)
# direct labels next to the curves
dy = {"inv10": -0.0020, "inv1000": 0.0, "inv40000": 0.0013}
for key, (name, rr, col) in REG.items():
    ks = [kk for kk in S if kk[0] == key]
    if ks:
        end = np.mean([S[kk].sf_B.iloc[-1] for kk in ks]); tend = np.mean([S[kk].index.max() for kk in ks])
        axD.text(tend * (0.45 if (key == "inv10" and not reduced) else 1.25), end + dy[key], SHORT[key], color=col, fontsize=7.6, fontweight="bold", ha="left", va="center")
    kref = (key, 0.5, 0.03)
    if kref in IC:
        fe, se = IC[kref].f_mean.iloc[-1], IC[kref].sf_B.iloc[-1]
        ylab = {"inv10": 0.0058, "inv1000": 0.0092, "inv40000": 0.0126}[key]
        axE.plot([fe, 0.553], [se, ylab], color=col, lw=0.7, alpha=0.9)
        axE.text(0.556, ylab, SHORT[key], color=col, fontsize=7.6, fontweight="bold", ha="left", va="center")
axE.legend(handles=[Line2D([], [], marker="s", ls="", mfc="white", mec="0.3", mew=1.3, ms=5.5, label="start"), Line2D([], [], marker="o", ls="", mfc="0.3", mec="white", ms=5.5, label="end")],
           frameon=False, loc="center right", bbox_to_anchor=(1.0, 0.52), fontsize=7.6, handletextpad=0.3, labelspacing=0.3)
for ax, l in ((axD, "D"), (axE, "E")):
    sns.despine(ax=ax); evo.add_panel_label(ax, l, x=-0.17, y=1.02)
if reduced:
    n = RUNS.groupby("regime").ncycles_planned.max()
    fig.text(0.01, 0.012, "reduced-protocol run (not converged): " + ", ".join(f"{SHORT[k]} {int(n[k]):.0e} cycles" for k in REG if k in n.index), fontsize=6.5, color="0.35", ha="left", va="bottom")
(ROOT / "figures").mkdir(exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(ROOT / "figures" / f"{a.out}.{ext}", dpi=200, pad_inches=0.03)
print(ROOT / "figures" / f"{a.out}.png")
