#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import LineCollection
from matplotlib.colors import to_rgb


DATA_DIR = ROOT / "data" / "supporting"
FIG_DIR = ROOT / "figures"
FIG_BASENAME = "main_R2_evolution"

F_OPT = 0.5206673236198858
SIGMA_CRIT_ZETA = 1.192891131436838  # local theory, cycle-growth-factor coordinate (Dbar = 7)
SIGMA_MAP = DATA_DIR / "supp_manyR_sigmaD_to_sigma_eff_map.csv"  # resident map at Dbar = 7 (analysis/make_sigmaD_zeta_map.py)
PANEL_SIGMAS = (0.8, 1.4)  # imposed sigma_D of the two phase-space panels (A, B)
N_LINE_MAX = 420  # maximum number of points per trajectory used to draw a line

# Tables written by pipelines/fig3/run.py (tag "full" or "fast").
TRAJECTORIES_TABLE = "main_R2_evolution_{tag}_trajectories.csv.gz"
ENDPOINTS_TABLE = "main_R2_evolution_{tag}_endpoints.csv"


def imposed_from_sigma_zeta(sigma_zeta: float) -> float:
    sigma_map = pd.read_csv(SIGMA_MAP).sort_values("sigma_D")
    zeta = np.maximum.accumulate(sigma_map["sigma_zeta_eff"].to_numpy(float))
    return float(np.interp(sigma_zeta, zeta, sigma_map["sigma_D"].to_numpy(float)))


SIGMA_CRIT_D = imposed_from_sigma_zeta(SIGMA_CRIT_ZETA) if SIGMA_MAP.exists() else None  # ~1.316



EPS_SIGMA = 8.0e-5

HOMO_COLOR = "#4E5A61"
HET_COLOR = "#2A6F73"
MID_COLOR = "#6FA6AE"
LIGHT_GRAY = "#D7D8D6"


def set_style() -> None:
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.2,
            "xtick.labelsize": 8.4,
            "ytick.labelsize": 8.4,
            "legend.fontsize": 7.8,
            "lines.linewidth": 1.8,
            "axes.linewidth": 0.8,
            "xtick.major.size": 3.4,
            "ytick.major.size": 3.4,
            "xtick.major.width": 0.8,
            "ytick.major.width": 0.8,
            "axes.grid": False,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "savefig.dpi": 450,
        }
    )


def add_panel_label(ax: plt.Axes, label: str, x: float = -0.13, y: float = 1.08) -> None:
    ax.text(
        x,
        y,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
    )


def noise_color(sigma_d: float) -> str:
    if sigma_d < SIGMA_CRIT_D:
        return HOMO_COLOR
    if sigma_d < 1.32:
        return MID_COLOR
    return HET_COLOR


def trajectory_gradient(sigma_d: float) -> tuple[tuple[float, float, float], tuple[float, float, float]]:
    end = to_rgb(noise_color(sigma_d))
    if sigma_d < SIGMA_CRIT_D:
        start = to_rgb("#B4B8B5")
    elif sigma_d < 1.32:
        start = to_rgb("#A9C3C7")
    else:
        start = to_rgb("#9CCFC4")
    return start, end


def line_indices(n: int) -> np.ndarray:
    """Indices of the points of a sorted trajectory (n points) used to draw its line; first and last are kept."""
    return np.unique(np.linspace(0, n - 1, N_LINE_MAX).astype(int))


def add_gradient_line(ax: plt.Axes, data: pd.DataFrame, start_color, end_color, lw: float, alpha: float) -> None:
    group = data.sort_values("cycle")
    if len(group) > N_LINE_MAX:
        group = group.iloc[line_indices(len(group))].copy()
    x = group["mean_f_pop"].to_numpy(float)
    y = group["mean_sigma_f"].clip(lower=EPS_SIGMA).to_numpy(float)
    if len(x) < 2:
        return
    points = np.column_stack([x, y])
    segments = np.stack([points[:-1], points[1:]], axis=1)
    t = np.linspace(0.0, 1.0, len(segments))
    start = np.array(start_color)
    end = np.array(end_color)
    rgb = (1.0 - t)[:, None] * start + t[:, None] * end
    colors = np.column_stack([rgb, np.full(len(segments), alpha)])
    collection = LineCollection(
        segments,
        colors=colors,
        linewidths=lw,
        capstyle="round",
        joinstyle="round",
        zorder=2,
    )
    ax.add_collection(collection)


def load_trajectory_data(tag: str, sigma_values=None) -> pd.DataFrame:
    """Reduced trajectories written by pipelines/fig3/run.py. sigma_values: optionally keep only these sigma_D."""
    traces = pd.read_csv(DATA_DIR / TRAJECTORIES_TABLE.format(tag=tag))
    if sigma_values is not None:
        keep = np.isclose(traces["sigma_D"].to_numpy(float)[:, None], np.asarray(sigma_values, float)[None, :]).any(axis=1)
        traces = traces[keep]
    return traces


def reduce_trajectories(traces: pd.DataFrame) -> pd.DataFrame:
    """Columns used by plot_phase_panel; each trajectory is cut to the (at most N_LINE_MAX) points the plot draws anyway."""
    keep = ["trajectory_id", "trajectory_class", "sigma_D", "cycle", "mean_f_pop", "mean_sigma_f"]
    out = []
    for _, group in traces.groupby("trajectory_id", sort=True):
        group = group.sort_values("cycle")
        if len(group) > N_LINE_MAX:
            group = group.iloc[line_indices(len(group))]
        out.append(group[keep])
    return pd.concat(out, ignore_index=True)


def load_endpoint_data(tag: str) -> pd.DataFrame:
    endpoints = pd.read_csv(DATA_DIR / ENDPOINTS_TABLE.format(tag=tag))
    endpoints["delta_f_1e3"] = 1_000.0 * (endpoints["tail_mean_f"] - F_OPT)
    return endpoints


def sem(values: pd.Series) -> float:
    values = values.dropna()
    return 0.0 if len(values) <= 1 else float(values.std(ddof=1) / np.sqrt(len(values)))


def plot_phase_panel(ax: plt.Axes, traces: pd.DataFrame, sigma_d: float, title: str, show_ylabel: bool) -> None:
    panel = traces[np.isclose(traces["sigma_D"], sigma_d)].copy()
    start_color, end_color = trajectory_gradient(sigma_d)
    final_color = noise_color(sigma_d)
    for _, group in panel.groupby("trajectory_id", sort=True):
        is_long = str(group["trajectory_class"].iloc[0]) == "long histories"
        add_gradient_line(ax, group, start_color, end_color, lw=0.85 if is_long else 1.5, alpha=0.26 if is_long else 0.85)
        group = group.sort_values("cycle")
        ax.scatter(
            group["mean_f_pop"].iloc[0],
            group["mean_sigma_f"].iloc[0],
            marker="s",
            facecolors="white",
            edgecolors=final_color,
            s=18 if is_long else 22,
            linewidths=0.95 if is_long else 1.1,
            alpha=0.55 if is_long else 0.82,
            zorder=5,
        )
        ax.scatter(
            group["mean_f_pop"].iloc[-1],
            group["mean_sigma_f"].iloc[-1],
            marker="o",
            color=final_color,
            s=18 if is_long else 25,
            alpha=0.55 if is_long else 0.90,
            linewidths=0,
            zorder=6,
        )

    ax.axvline(F_OPT, color="0.23", lw=0.85, ls=(0, (3, 2)), zorder=0)
    ax.set_yscale("log")
    ax.set_xlim(0.496, 0.606)
    ax.set_ylim(6.5e-5, 3.8e-2)
    ax.set_xticks([0.50, 0.52, 0.54, 0.56, 0.58, 0.60])
    ax.set_yticks([1.0e-4, 1.0e-3, 1.0e-2])
    ax.tick_params(axis="x", labelsize=7.7)
    ax.text(0.602, 5.7e-3, rf"$\sigma_D={sigma_d:g}$", color=final_color, fontsize=8.2, ha="right", va="center", zorder=10)
    ax.text(0.602, 3.1e-3, title, color="0.28", fontsize=7.4, ha="right", va="center", zorder=10)
    ax.set_xlabel(r"mean allocation $\bar f$")
    if show_ylabel:
        ax.set_ylabel(r"variability $\bar{\sigma}_f^B$")
    else:
        ax.set_ylabel("")
        ax.tick_params(labelleft=False)
    sns.despine(ax=ax)


def plot_endpoint_spread(ax: plt.Axes, endpoints: pd.DataFrame) -> None:
    summary = (
        endpoints.groupby("sigma_D", as_index=False)
        .agg(mean_sigma=("tail_mean_sigma_f", "mean"), sem_sigma=("tail_mean_sigma_f", sem))
        .sort_values("sigma_D")
    )
    for sigma_d, group in endpoints.groupby("sigma_D", sort=True):
        jitter = (group["rep"] - group["rep"].mean()) * 0.004
        ax.scatter(
            sigma_d + jitter,
            group["tail_mean_sigma_f"].clip(lower=EPS_SIGMA),
            color="0.45",
            alpha=0.6,
            s=30,
            linewidths=0,
            zorder=1,
        )
    ax.plot(summary["sigma_D"], summary["mean_sigma"].clip(lower=EPS_SIGMA), color=HET_COLOR, lw=2.2, zorder=3)
    ax.errorbar(
        summary["sigma_D"],
        summary["mean_sigma"].clip(lower=EPS_SIGMA),
        yerr=summary["sem_sigma"],
        color=HET_COLOR,
        marker="o",
        markersize=4.8,
        lw=0,
        capsize=2.2,
        zorder=4,
    )
    ax.axvline(SIGMA_CRIT_D, color="0.25", lw=0.9, ls=(0, (3, 2)), zorder=0)
    ax.text(
        SIGMA_CRIT_D + 0.018,
        1.25e-4,
        r"$\sigma_{D,\mathrm{crit}}$",
        ha="left",
        va="bottom",
        fontsize=7.8,
        color="0.20",
    )
    ax.set_yscale("log")
    ax.set_xlim(0.72, 1.66)
    ax.set_ylim(1.1e-4, 1.35e-2)
    ax.set_xlabel(r"dilution noise $\sigma_D$")
    ax.set_ylabel(r"tail variability $\bar{\sigma}_f^B$")
    sns.despine(ax=ax)


def plot_endpoint_mean(ax: plt.Axes, endpoints: pd.DataFrame) -> None:
    summary = (
        endpoints.groupby("sigma_D", as_index=False)
        .agg(mean_delta=("delta_f_1e3", "mean"), sem_delta=("delta_f_1e3", sem))
        .sort_values("sigma_D")
    )
    for sigma_d, group in endpoints.groupby("sigma_D", sort=True):
        jitter = (group["rep"] - group["rep"].mean()) * 0.004
        ax.scatter(
            sigma_d + jitter,
            group["delta_f_1e3"],
            color="0.45",
            alpha=0.26,
            s=28,
            linewidths=0,
            zorder=1,
        )
    ax.axhline(0.0, color="0.25", lw=0.85, ls=(0, (3, 2)), zorder=0)
    ax.axvline(SIGMA_CRIT_D, color="0.25", lw=0.9, ls=(0, (3, 2)), zorder=0)
    ax.plot(summary["sigma_D"], summary["mean_delta"], color=HET_COLOR, lw=2.2, zorder=3)
    ax.errorbar(
        summary["sigma_D"],
        summary["mean_delta"],
        yerr=summary["sem_delta"],
        color=HET_COLOR,
        marker="o",
        markersize=4.8,
        lw=0,
        capsize=2.2,
        zorder=4,
    )
    ax.set_xlim(0.72, 1.66)
    ax.set_ylim(-0.35, 2.35)
    ax.set_xlabel(r"dilution noise $\sigma_D$")
    ax.set_ylabel("tail mean shift\n" + r"$(\bar f-f_{\rm opt})\,10^3$")
    sns.despine(ax=ax)


def build_figure(tag: str = "full", out_dir: Path | None = None) -> Path:
    """Draw Fig. 3 from the tables of the given tag ("full" = paper protocol, "fast" = reduced run)."""
    global SIGMA_CRIT_D
    if SIGMA_CRIT_D is None:  # the threshold line needs the sigma_D -> sigma_zeta map (deterministic Monte Carlo, ~1 min)
        import subprocess
        import sys

        subprocess.run([sys.executable, str(Path(__file__).with_name("make_sigmaD_zeta_map.py"))], check=True)
        SIGMA_CRIT_D = imposed_from_sigma_zeta(SIGMA_CRIT_ZETA)
    set_style()
    out_dir = Path(out_dir) if out_dir is not None else FIG_DIR
    out_dir.mkdir(parents=True, exist_ok=True)
    traces = load_trajectory_data(tag, PANEL_SIGMAS)
    endpoints = load_endpoint_data(tag)

    fig_w, fig_h = 7.15, 2.35
    fig = plt.figure(figsize=(fig_w, fig_h))

    def rect(x: float, y: float, w: float, h: float) -> list[float]:
        return [x / fig_w, y / fig_h, w / fig_w, h / fig_h]

    top_y = 0.58
    top_h = 1.42
    phase_w = 1.88
    ax_a1 = fig.add_axes(rect(0.58, top_y, phase_w, top_h))
    ax_a2 = fig.add_axes(rect(2.80, top_y, phase_w, top_h))
    ax_c = fig.add_axes(rect(5.40, top_y, phase_w, top_h))
    plot_phase_panel(ax_a1, traces, PANEL_SIGMAS[0], "below threshold", show_ylabel=True)
    plot_phase_panel(ax_a2, traces, PANEL_SIGMAS[1], "above threshold", show_ylabel=False)
    plot_endpoint_spread(ax_c, endpoints)
    add_panel_label(ax_a1, "A", x=-0.16, y=1.06)
    add_panel_label(ax_a2, "B", x=-0.16, y=1.06)
    add_panel_label(ax_c, "C", x=-0.16, y=1.06)

    handles = [
        ax_a1.scatter([], [], marker="s", facecolors="white", edgecolors="0.25", s=26, linewidths=1.1, label="start"),
        ax_a1.scatter([], [], marker="o", color="0.25", s=29, label="end"),
    ]
    ax_a1.legend(
        handles=handles,
        frameon=False,
        loc="lower right",
        bbox_to_anchor=(0.99, 0.03),
        handletextpad=0.25,
        borderpad=0.1,
    )

    for ext in ("png", "pdf"):
        fig.savefig(out_dir / f"{FIG_BASENAME}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    return out_dir / f"{FIG_BASENAME}.pdf"


def main() -> int:
    import argparse

    ap = argparse.ArgumentParser(description="Main Fig. 3 (two-resource evolution) from data/supporting tables.")
    ap.add_argument("--tag", default="full", choices=["full", "fast"], help="which table set to plot")
    args = ap.parse_args()
    print(build_figure(args.tag))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
