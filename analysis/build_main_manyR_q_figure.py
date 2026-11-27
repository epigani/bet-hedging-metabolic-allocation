#!/usr/bin/env python3
"""Shared plotting helpers of the many-resource figures (colours GLYC/GNEO/TEXT, add_panel_label) imported by build_main_manyR_strategies_figure.py.

The remaining functions draw the panels of an earlier many-resource figure on the variability of q (random-supply traces, q-heatmaps, tau scans);
they need simulation tables that are not produced by pipelines/fig4 and are not part of the figures of the paper.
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
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle


DATA_DIR = ROOT / "data" / "supporting"
SIMS_DIR = ROOT / "data" / "sims"
FIG_DIR = ROOT / "figures"
FIG_BASENAME = "main_manyR_q_variability"

D_ONLY_TRACE_PATH = SIMS_DIR / "supp_R2_randomD_randomC_matched_sigmaeff_v02_combined" / "competition_trace_samples.csv"
ADD_C_TRACE_PATH = SIMS_DIR / "supp_R2_randomD_randomC_Dbelow_addC_v01_combined" / "competition_trace_samples.csv"
D_ONLY_RUNS_PATH = SIMS_DIR / "supp_R2_randomD_randomC_matched_sigmaeff_v02_combined" / "competition_runs.csv"
ADD_C_RUNS_PATH = SIMS_DIR / "supp_R2_randomD_randomC_Dbelow_addC_v01_combined" / "competition_runs.csv"

SELECTED_SIGMA_D = 1.205
SELECTED_SIGMA_C = 2.0
SELECTED_SIGMA_F = 0.0075
MAX_TRAJECTORY_CYCLE = 220_000

GLYC = "#2A6F73"
GNEO = "#9A5B78"
GRAY = "#6F7375"
NEUTRAL = "#E9E1D2"
TEXT = "#2F3437"


def set_style() -> None:
    sns.set_theme(style="ticks", context="paper", font="sans-serif")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.labelsize": 8.8,
            "axes.titlesize": 8.8,
            "xtick.labelsize": 7.2,
            "ytick.labelsize": 7.2,
            "legend.fontsize": 7.0,
            "axes.linewidth": 0.8,
            "lines.linewidth": 1.9,
            "xtick.major.size": 3.2,
            "ytick.major.size": 3.2,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "axes.grid": False,
            "legend.frameon": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 450,
        }
    )


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.15, y: float = 1.06) -> None:
    ax.text(x, y, label, transform=ax.transAxes, ha="left", va="bottom", fontsize=10.5, fontweight="bold", color=TEXT)


def log_x(values: pd.Series | np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    positive = values[values > 0]
    if positive.size == 0:
        return values
    zero_value = positive.min() / 3.0
    return np.where(values > 0, values, zero_value)


def label_values(values: list[float]) -> list[str]:
    out = []
    for value in values:
        if abs(value) < 1e-15:
            out.append("0")
        elif value < 0.01:
            out.append(f"{value:.3f}")
        else:
            out.append(f"{value:g}")
    return out


def set_log_ticks(ax: plt.Axes, values: list[float], ticks: list[float]) -> None:
    positions = log_x(np.asarray(values, dtype=float))
    ax.set_xscale("log")
    ax.set_xticks(log_x(np.asarray(ticks, dtype=float)))
    ax.set_xticklabels(label_values(ticks))
    ax.set_xlim(positions.min() / 1.8, positions.max() * 1.35)


def read_trace_piece(path: Path, sigma_c: float, label: str) -> pd.DataFrame:
    usecols = ["run_id", "sigma_D", "sigma_c", "sigma_f", "cycle", "mutant_fraction"]
    trace = pd.read_csv(path, usecols=usecols)
    trace = trace[
        np.isclose(trace["sigma_D"], SELECTED_SIGMA_D)
        & np.isclose(trace["sigma_c"], sigma_c)
        & np.isclose(trace["sigma_f"], SELECTED_SIGMA_F)
    ].copy()
    if trace.empty:
        raise SystemExit(f"No trace rows found in {path} for sigma_c={sigma_c}")
    trace["environment"] = label
    return trace


def load_supply_traces() -> pd.DataFrame:
    return pd.concat(
        [
            read_trace_piece(D_ONLY_TRACE_PATH, 0.0, "fixed supply"),
            read_trace_piece(ADD_C_TRACE_PATH, SELECTED_SIGMA_C, "random supply"),
        ],
        ignore_index=True,
    )


def resampled_trace_matrix(trace: pd.DataFrame, environment: str) -> tuple[np.ndarray, np.ndarray]:
    cycles = np.arange(0, MAX_TRAJECTORY_CYCLE + 1, 1000)
    pieces: list[np.ndarray] = []
    subset = trace[trace["environment"].eq(environment)].copy()
    for _, group in subset.groupby("run_id", sort=False):
        group = group.sort_values("cycle").drop_duplicates("cycle")
        sampled = pd.merge_asof(
            pd.DataFrame({"cycle": cycles}),
            group[["cycle", "mutant_fraction"]],
            on="cycle",
            direction="backward",
        )
        sampled["mutant_fraction"] = sampled["mutant_fraction"].ffill().bfill()
        pieces.append(sampled["mutant_fraction"].to_numpy(float))
    return cycles, np.column_stack(pieces)


def read_logratio_piece(path: Path, sigma_c: float, label: str) -> pd.DataFrame:
    usecols = ["sigma_D", "sigma_c", "sigma_f", "rep", "tail_mean_logratio"]
    runs = pd.read_csv(path, usecols=usecols)
    runs = runs[
        np.isclose(runs["sigma_D"], SELECTED_SIGMA_D)
        & np.isclose(runs["sigma_c"], sigma_c)
        & np.isclose(runs["sigma_f"], SELECTED_SIGMA_F)
    ].copy()
    if runs.empty:
        raise SystemExit(f"No run rows found in {path} for sigma_c={sigma_c}")
    runs["environment"] = label
    return runs


def load_supply_logratios() -> pd.DataFrame:
    return pd.concat(
        [
            read_logratio_piece(D_ONLY_RUNS_PATH, 0.0, "fixed supply"),
            read_logratio_piece(ADD_C_RUNS_PATH, SELECTED_SIGMA_C, "random supply"),
        ],
        ignore_index=True,
    )


def plot_supply_noise(ax: plt.Axes, trace: pd.DataFrame, runs: pd.DataFrame) -> None:
    colors = {"fixed supply": GRAY, "random supply": GLYC}
    labels = {"fixed supply": r"fixed $c$", "random supply": r"random $c$"}
    for environment in ("fixed supply", "random supply"):
        cycles, matrix = resampled_trace_matrix(trace, environment)
        x = cycles / 1000.0
        for column in range(matrix.shape[1]):
            ax.plot(x, matrix[:, column], color=colors[environment], lw=0.35, alpha=0.08, solid_capstyle="round")
        ax.plot(x, matrix.mean(axis=1), color=colors[environment], lw=2.15, solid_capstyle="round")
    ax.text(0.98, 0.90, r"random $c$", transform=ax.transAxes, ha="right", va="top", fontsize=7.3, color=GLYC)
    ax.text(0.98, 0.08, r"fixed $c$", transform=ax.transAxes, ha="right", va="bottom", fontsize=7.3, color=GRAY)
    ax.set_xlim(0, MAX_TRAJECTORY_CYCLE / 1000.0)
    ax.set_ylim(0.0, 1.0)
    ax.set_xlabel(r"serial dilution cycles $d$ ($10^3$)")
    ax.set_ylabel("mutant biomass fraction")

    inset = ax.inset_axes([0.56, 0.31, 0.35, 0.38])
    rng = np.random.default_rng(20260522)
    for x0, environment in enumerate(("fixed supply", "random supply")):
        subset = runs[runs["environment"].eq(environment)]
        jitter = rng.normal(0.0, 0.032, len(subset))
        inset.scatter(
            np.full(len(subset), x0) + jitter,
            subset["tail_mean_logratio"],
            s=7,
            color=colors[environment],
            alpha=0.18,
            linewidths=0,
        )
        inset.errorbar(
            x0,
            subset["tail_mean_logratio"].mean(),
            yerr=subset["tail_mean_logratio"].std(ddof=1),
            marker="s",
            ms=4.3,
            color=colors[environment],
            mec="white",
            mew=0.45,
            lw=1.0,
            capsize=2.0,
        )
    inset.set_xticks([0, 1])
    inset.set_xticklabels([labels["fixed supply"], labels["random supply"]])
    inset.set_ylim(-6.6, 6.4)
    inset.set_yticks([-6, 0, 6])
    inset.set_ylabel(r"$\ell_{\rm tail}$", labelpad=1)
    inset.tick_params(axis="x", labelsize=6.0, pad=1.0)
    inset.tick_params(axis="y", labelsize=6.0, pad=1.0)
    sns.despine(ax=inset)
    sns.despine(ax=ax)
    add_panel_label(ax, "A")


def plot_phi_matrix_schematic(ax: plt.Axes) -> None:
    m = 5
    phi = np.zeros((m, m), dtype=float)
    f_values = np.array([0.56, 0.52, 0.58, 0.50, 0.54])
    offdiag_ranked = np.array([0.56, 0.24, 0.13, 0.07])
    for col in range(m):
        phi[col, col] = f_values[col]
        targets = [row for row in range(m) if row != col]
        rotated = np.roll(offdiag_ranked, col % len(offdiag_ranked))
        phi[targets, col] = (1.0 - f_values[col]) * rotated

    cmap = LinearSegmentedColormap.from_list("phi_main", ["#F7F6F0", NEUTRAL, GLYC])
    ax.imshow(phi, cmap=cmap, vmin=0.0, vmax=0.6, interpolation="nearest")
    for idx in range(m + 1):
        ax.axhline(idx - 0.5, color="white", lw=0.8)
        ax.axvline(idx - 0.5, color="white", lw=0.8)
    for idx in range(m):
        ax.add_patch(Rectangle((idx - 0.5, idx - 0.5), 1, 1, fill=False, edgecolor="#C65D2E", linewidth=1.6))
        ax.text(idx, idx, r"$f_b$", ha="center", va="center", fontsize=7.4, color="white", fontweight="bold")

    ax.text(1, 0, r"$q_{a|b}$", ha="center", va="center", fontsize=7.1, color=TEXT)
    ax.text(3, 1, r"$q$", ha="center", va="center", fontsize=7.1, color=TEXT)
    ax.annotate(
        r"$\sum_a\phi_{a|b}=1$",
        xy=(m - 0.5, -0.5),
        xytext=(m - 0.35, -0.78),
        textcoords="data",
        ha="right",
        va="bottom",
        fontsize=7.2,
        color=TEXT,
    )
    ax.set_xticks(range(m))
    ax.set_yticks(range(m))
    ax.set_xticklabels([str(i) for i in range(1, m + 1)])
    ax.set_yticklabels([str(i) for i in range(1, m + 1)])
    ax.set_xlabel(r"prepared program $b$", labelpad=6)
    ax.set_ylabel(r"target resource $a$", labelpad=5)
    ax.tick_params(length=0, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xlim(-0.5, m - 0.5)
    ax.set_ylim(m - 0.5, -0.9)
    add_panel_label(ax, "B")


def plot_thresholds(ax: plt.Axes, panel_label: str = "C") -> None:
    data = pd.read_csv(DATA_DIR / "manyR_threshold_vs_M.csv")
    data = data[(data["M"].astype(int) >= 3) & (~data["is_placeholder"].astype(bool))].copy()
    positions = sorted(int(x) for x in data["M"].unique())
    colors = {"carbon": GLYC, "gluco": GNEO}  # keys are legacy lag_type values stored in the CSV
    for lag_type, color in colors.items():
        sub = data[data["lag_type"].eq(lag_type)].sort_values("M")
        theory = sub[["M", "sigma_zeta_crit_theory"]].drop_duplicates().sort_values("M")
        ax.plot(theory["M"], theory["sigma_zeta_crit_theory"], color=color, lw=2.1)
        inv = sub[sub["protocol_label"].eq("invasion")].sort_values("M")
        ax.scatter(inv["M"], inv["sigma_zeta_crit_numeric"], color=color, edgecolor="white", linewidth=0.7, s=31, zorder=4)
    ax.set_xlabel(r"number of resources $M$")
    ax.set_ylabel(r"critical noise $\sigma_{\zeta,c}$")
    ax.set_xticks(positions)
    ax.set_xlim(min(positions) - 0.7, max(positions) + 0.7)
    handles = [
        Line2D([0], [0], color=GLYC, lw=2.0, label="glycolytic"),
        Line2D([0], [0], color=GNEO, lw=2.0, label="gluconeogenic"),
        Line2D([0], [0], marker="o", lw=0, color="0.35", markerfacecolor="0.35", markeredgecolor="white", markersize=5.4, label="simulation"),
    ]
    ax.legend(handles=handles, loc="upper right", handlelength=1.5, labelspacing=0.25)
    sns.despine(ax=ax)
    add_panel_label(ax, panel_label)


def plot_negative_heatmap(ax: plt.Axes) -> None:
    data = pd.read_csv(DATA_DIR / "supp_manyR_q_fixed_assays_condensed_source.csv")
    sub = data[data["panel"].eq("negative_M3_heatmap")].copy()
    matrix = (
        sub.pivot(index="sigma_q_mutant", columns="sigma_f_mutant", values="mutant_win_prob")
        .sort_index(ascending=False)
        .sort_index(axis=1)
    )
    cmap = LinearSegmentedColormap.from_list("pwin", [GRAY, NEUTRAL, GLYC])
    sns.heatmap(
        matrix,
        ax=ax,
        cmap=cmap,
        vmin=0,
        vmax=1,
        center=0.5,
        cbar=False,
        linewidths=0,
        rasterized=True,
    )
    ax.set_xlabel(r"mutant $\sigma_f$")
    ax.set_ylabel(r"mutant $\sigma_q$")
    ax.set_xticklabels(label_values([float(v) for v in matrix.columns]), rotation=0)
    ax.set_yticklabels(label_values([float(v) for v in matrix.index]), rotation=0)
    ax.text(0.04, 0.95, r"$\lambda_{\rm ESS}\tau_0<1$", transform=ax.transAxes, ha="left", va="top", fontsize=7.4, color="white")
    ax.text(0.04, 0.10, r"$q$ does not help", transform=ax.transAxes, ha="left", va="bottom", fontsize=7.4, color=TEXT)
    add_panel_label(ax, "C")


def plot_positive_q(ax: plt.Axes) -> None:
    data = pd.read_csv(DATA_DIR / "supp_manyR_symmetric_q_clipped_positive_regime_summary.csv").sort_values("sigma_q_mutant")
    x = log_x(data["sigma_q_mutant"].to_numpy(float))
    ax.plot(
        x,
        data["mutant_win_prob"],
        marker="o",
        markersize=4.5,
        markeredgecolor="white",
        markeredgewidth=0.55,
        color=GNEO,
    )
    ax.axhline(0.5, color="0.55", lw=0.85, ls=(0, (3, 2)), zorder=0)
    sigma_q_values = sorted(float(v) for v in data["sigma_q_mutant"].unique())
    set_log_ticks(ax, sigma_q_values, ticks=[0.0, 0.003, 0.01, 0.03, 0.1])
    ax.set_ylim(-0.04, 1.04)
    ax.set_xlabel(r"mutant $\sigma_q$")
    ax.set_ylabel(r"$P_{\rm win}$")
    ax.text(0.04, 0.95, r"$\lambda_{\rm ESS}\tau_0>1$", transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=TEXT)
    ax.text(0.04, 0.82, r"$q$-only mutant", transform=ax.transAxes, ha="left", va="top", fontsize=7.5, color=GNEO)
    sns.despine(ax=ax)
    add_panel_label(ax, "D")


def format_tau_label(value: float) -> str:
    return f"{value:.2f}".rstrip("0").rstrip(".")


def plot_q_entropy_heatmap(ax: plt.Axes, m_resources: int, panel_label: str) -> None:
    data = pd.read_csv(DATA_DIR / "supp_manyR_joint_fq_tau_transition_refined_summary.csv")
    sub = data[data["M"].astype(int).eq(m_resources)].copy()
    table = (
        sub.pivot_table(index="sigma_zeta", columns="tau0", values="effective_q_mean", aggfunc="mean")
        .sort_index(ascending=False)
        .sort_index(axis=1)
    )
    sns.heatmap(
        table,
        ax=ax,
        cmap="mako",
        vmin=1.0,
        vmax=float(m_resources - 1),
        linewidths=0.35,
        linecolor="white",
        cbar_kws={"label": r"$\langle e^H\rangle$"},
        rasterized=True,
    )
    ax.set_title(rf"$M={m_resources}$", fontsize=8.8, pad=3)
    ax.set_xlabel(r"lag scale $\tau_0$")
    ax.set_ylabel(r"demand noise $\sigma_\zeta$")
    ax.set_xticklabels([format_tau_label(float(t.get_text())) for t in ax.get_xticklabels()], rotation=45, ha="right")
    ax.set_yticklabels([format_tau_label(float(t.get_text())) for t in ax.get_yticklabels()], rotation=0)
    add_panel_label(ax, panel_label)


def plot_q_entropy_curves(ax: plt.Axes, m_resources: int, panel_label: str, show_legend: bool = False) -> None:
    data = pd.read_csv(DATA_DIR / "supp_manyR_tau_empirical_q_rank_suite_summary.csv")
    sub = data[
        data["M"].astype(int).eq(m_resources)
        & data["column_mode"].eq("current")
    ].sort_values("tail_mean_alpha_emp_post_mean")
    ax.errorbar(
        sub["tail_mean_alpha_emp_post_mean"],
        sub["mean_effective_q_mean"],
        xerr=sub["tail_mean_alpha_emp_post_std"].fillna(0.0),
        yerr=sub["mean_effective_q_std"].fillna(0.0),
        color="#3F6AA8",
        marker="o",
        ms=3.8,
        markeredgecolor="white",
        markeredgewidth=0.45,
        lw=1.9,
        capsize=1.8,
        label=rf"$M={m_resources}$, $\sigma_D=1.6$",
    )
    ax.axvline(1.0, color="0.35", lw=0.9, ls=(0, (3, 2)), zorder=0)
    ax.set_xlim(0.62, 2.12)
    ax.set_ylim(0.8, m_resources - 0.45)
    ax.set_xlabel(r"realized $\langle\lambda\tau_0\rangle_{\rm post}$")
    ax.set_ylabel(r"effective targets $\langle e^H\rangle$")
    ax.text(
        0.04,
        0.92,
        rf"$M={m_resources}$" + "\n" + r"$\sigma_D=1.6$",
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.0,
        color=TEXT,
        linespacing=1.05,
    )
    if show_legend:
        ax.legend(
            loc="upper right",
            frameon=False,
            handlelength=1.2,
            borderpad=0.1,
            labelspacing=0.25,
        )
    sns.despine(ax=ax)
    add_panel_label(ax, panel_label)


def main() -> int:
    set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    supply_trace = load_supply_traces()
    supply_runs = load_supply_logratios()

    fig = plt.figure(figsize=(7.15, 4.25))
    gs = fig.add_gridspec(
        2,
        2,
        left=0.08,
        right=0.985,
        bottom=0.13,
        top=0.94,
        wspace=0.42,
        hspace=0.58,
    )
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, 0])
    ax_d = fig.add_subplot(gs[1, 1])

    plot_supply_noise(ax_a, supply_trace, supply_runs)
    plot_phi_matrix_schematic(ax_b)
    plot_thresholds(ax_c, "C")
    plot_q_entropy_curves(ax_d, 10, "D", show_legend=False)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{FIG_BASENAME}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(FIG_DIR / f"{FIG_BASENAME}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
