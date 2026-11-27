#!/usr/bin/env python3
from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
import matplotlib.patheffects as patheffects
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.colors import LinearSegmentedColormap, SymLogNorm, TwoSlopeNorm
from matplotlib.patches import FancyBboxPatch


DATA_DIR = ROOT / "data" / "supporting"
FIG_DIR = ROOT / "figures"
FIG_BASENAME = "main_R2_invasibility"

PANEL_C_SIGMA_D = 1.5
# Run-level invasibility table at the panel-C dilution noise (written by analysis/make_main_R2_invasibility_tables.py).
INV_RUNS_PATH = DATA_DIR / f"supp_R2_randomD_fixedC_invasibility_runs_sigmaD{str(PANEL_C_SIGMA_D).replace('.', 'p')}.csv"
S_UNIT = 1.0e-3

HOMO_COLOR = "#4E5A61"
HET_COLOR = "#2A6F73"
TOO_WIDE_COLOR = "#8A7A6A"
NEUTRAL_COLOR = "#F7F7F2"


def set_style() -> None:
    sns.set_theme(style="ticks", context="paper")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.labelsize": 9.5,
            "axes.titlesize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.0,
            "lines.linewidth": 1.9,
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


def grid_edges(values: np.ndarray, log: bool = False) -> np.ndarray:
    values = np.asarray(values, dtype=float)
    values = np.sort(np.unique(values))
    if len(values) == 1:
        delta = 0.05 if not log else 0.10
        return np.array([values[0] - delta, values[0] + delta])
    if log:
        log_values = np.log10(values)
        edges = np.r_[
            log_values[0] - 0.5 * (log_values[1] - log_values[0]),
            0.5 * (log_values[:-1] + log_values[1:]),
            log_values[-1] + 0.5 * (log_values[-1] - log_values[-2]),
        ]
        return 10**edges
    return np.r_[
        values[0] - 0.5 * (values[1] - values[0]),
        0.5 * (values[:-1] + values[1:]),
        values[-1] + 0.5 * (values[-1] - values[-2]),
    ]


def interpolated_matrix(
    data: pd.DataFrame,
    row_values: np.ndarray,
    x_grid: np.ndarray,
    value_col: str,
    x_col: str,
    row_col: str,
) -> np.ndarray:
    matrix = np.full((len(row_values), len(x_grid)), np.nan)
    for row_idx, row_value in enumerate(row_values):
        group = data[np.isclose(data[row_col], row_value)].sort_values(x_col)
        xs = group[x_col].to_numpy(float)
        ys = group[value_col].to_numpy(float)
        if len(xs) == 0:
            continue
        if len(xs) == 1:
            matrix[row_idx, np.argmin(np.abs(x_grid - xs[0]))] = ys[0]
            continue
        inside = (x_grid >= xs.min()) & (x_grid <= xs.max())
        matrix[row_idx, inside] = np.interp(x_grid[inside], xs, ys)
    return matrix


def add_panel_label(ax: plt.Axes, label: str) -> None:
    ax.text(
        -0.12,
        1.08,
        label,
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=10.5,
        fontweight="bold",
    )


CASE_MARKERS = {"below transition": "o", "heterogeneous wins": "s", "too wide loses": "^"}
CASE_MARKER_SIZE = {"below transition": 35, "heterogeneous wins": 32, "too wide loses": 42}


def plot_trajectories(ax: plt.Axes, panel_label: str = "A", direct_labels: bool = True) -> None:
    trajectories = pd.read_csv(DATA_DIR / "supp_R2_randomD_fixedC_competition_trajectory_summary.csv")
    cases = [
        ("below transition", r"below threshold", HOMO_COLOR, 1.00),
        ("heterogeneous wins", r"intermediate variability", HET_COLOR, 1.00),
        ("too wide loses", r"excessive variability", TOO_WIDE_COLOR, 1.00),
    ]
    final_positions: dict[str, tuple[float, float, str]] = {
        "below transition": (4.95, 0.15, "low noise,\nany variability"),
        "heterogeneous wins": (4.95, 0.90, "high noise,\nlow to moderate variability"),
        "too wide loses": (0.24, 0.14, "high noise,\nhigh variability"),
    }
    # marker of each case (the same markers identify the points of panel B), placed above (1, 3) or below (2) the label
    marker_places = {"below transition": (4.80, 0.27), "heterogeneous wins": (4.80, 0.755), "too wide loses": (0.33, 0.265)}
    for case_name, label, color, alpha in cases:
        group = trajectories[trajectories["case"].eq(case_name)].sort_values("cycle")
        x = group["cycle"].to_numpy(float) / 1_000.0
        q10 = group["q10"].to_numpy(float)
        q50 = group["q50"].to_numpy(float)
        q90 = group["q90"].to_numpy(float)
        ax.fill_between(x, q10, q90, color=color, alpha=0.16, linewidth=0)
        ax.plot(x, q50, color=color, alpha=alpha)
        if direct_labels:
            text_x, text_y, text = final_positions[case_name]
            ha = "right" if case_name in {"below transition", "heterogeneous wins"} else "left"
            ax.text(text_x, text_y, text, color=color, fontsize=7.8, ha=ha, va="center")
            mx, my = marker_places[case_name]
            ax.scatter([mx], [my], marker=CASE_MARKERS[case_name], s=CASE_MARKER_SIZE[case_name], color=color, edgecolor="white", linewidth=0.8, zorder=8, clip_on=False)

    ax.set_xlim(0, 5)
    ax.set_ylim(-0.02, 1.02)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel(r"serial dilution cycle $d$ ($10^3$)")
    ax.set_ylabel("mutant biomass fraction")
    sns.despine(ax=ax)
    add_panel_label(ax, panel_label)


def plot_phase_diagram(ax: plt.Axes, panel_label: str = "B") -> None:
    aggregated = pd.read_csv(DATA_DIR / "supp_R2_randomD_fixedC_competition_aggregated_clean.csv")
    transition = pd.read_csv(DATA_DIR / "supp_R2_randomD_fixedC_competition_transition.csv")
    trajectories = pd.read_csv(DATA_DIR / "supp_R2_randomD_fixedC_competition_trajectory_summary.csv")
    sigma_f_values = np.sort(aggregated["sigma_f"].unique())
    x_grid = np.linspace(0.0, float(aggregated["sigma_D"].max()), 180)
    matrix = interpolated_matrix(
        aggregated,
        sigma_f_values,
        x_grid,
        "mutant_win_prob",
        "sigma_D",
        "sigma_f",
    )
    cmap = LinearSegmentedColormap.from_list("outcome_probability", [HOMO_COLOR, NEUTRAL_COLOR, HET_COLOR])
    cmap.set_bad("#ECEDEA")
    mesh = ax.pcolormesh(
        grid_edges(x_grid),
        grid_edges(sigma_f_values, log=True),
        np.ma.masked_invalid(matrix),
        cmap=cmap,
        norm=TwoSlopeNorm(vmin=0.0, vcenter=0.5, vmax=1.0),
        shading="auto",
    )
    finite_transition = transition[transition["crossing_type"].eq("upward")].sort_values("sigma_f")
    ax.plot(
        finite_transition["transition_sigma_zeta"],
        finite_transition["sigma_f"],
        color="white",
        lw=2.2,
        solid_capstyle="round",
    )
    sigma_crit_eff = float(aggregated["sigma_crit"].dropna().iloc[0])
    noise_map = aggregated[["sigma_D", "sigma_zeta_eff"]].drop_duplicates().sort_values("sigma_zeta_eff")
    sigma_crit_d = float(np.interp(sigma_crit_eff, noise_map["sigma_zeta_eff"], noise_map["sigma_D"]))
    ax.axvline(sigma_crit_d, color="white", lw=1.7, ls=(0, (3, 2)))
    ax.axvline(sigma_crit_d, color="0.20", lw=0.9, ls=(0, (3, 2)))
    marker_cases = [
        ("below transition", HOMO_COLOR),
        ("heterogeneous wins", HET_COLOR),
        ("too wide loses", TOO_WIDE_COLOR),
    ]
    for case_name, color in marker_cases:
        case = trajectories[trajectories["case"].eq(case_name)].iloc[0]
        ax.scatter(
            case["sigma_D"],
            case["sigma_f"],
            marker=CASE_MARKERS[case_name],
            s=CASE_MARKER_SIZE[case_name],
            color=color,
            edgecolor="white",
            linewidth=0.8,
            zorder=8,
        )
    ax.set_yscale("log")
    ax.set_xlim(0, float(aggregated["sigma_D"].max()))
    ax.set_ylim(5.0e-4, 0.55)
    ax.set_xlabel(r"dilution noise $\sigma_D$")
    ax.set_ylabel(r"phenotypic variability $\sigma_f$")
    ax.text(
        sigma_crit_d + 0.045,
        6.0e-4,
        r"$\sigma_{D,\mathrm{crit}}$",
        ha="left",
        va="bottom",
        fontsize=8.2,
        color="0.15",
    )
    ax.set_box_aspect(1)
    ax.add_patch(
        FancyBboxPatch(
            (0.115, 0.725),
            0.43,
            0.245,
            boxstyle="round,pad=0.018,rounding_size=0.025",
            transform=ax.transAxes,
            facecolor="white",
            edgecolor="none",
            alpha=0.82,
            zorder=4,
        )
    )
    ax.text(
        0.33,
        0.905,
        r"$P_{\mathrm{mut}}$",
        transform=ax.transAxes,
        ha="center",
        va="center",
        fontsize=7.5,
        zorder=6,
    )
    cax = ax.inset_axes([0.18, 0.805, 0.30, 0.045], zorder=5)
    cb = plt.colorbar(mesh, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1])
    cb.ax.tick_params(labelsize=6.8, pad=1)
    sns.despine(ax=ax)
    add_panel_label(ax, panel_label)


def sigma_ticks(values: np.ndarray) -> tuple[list[float], list[str]]:
    targets = np.array([4.0e-3, 6.0e-3, 1.0e-2, 1.5e-2])
    ticks: list[float] = []
    labels: list[str] = []
    for target in targets:
        if values.min() <= target <= values.max():
            ticks.append(float(target))
            labels.append(f"{target:.3f}".rstrip("0").rstrip("."))
    return ticks, labels


def load_invasion_fitness(sigma_d: float) -> pd.DataFrame:
    # Legacy column: sigma_zeta stores the imposed sigma_D in these runs.
    runs = pd.read_csv(INV_RUNS_PATH)
    runs = runs[np.isclose(runs["sigma_zeta"], sigma_d)].copy()
    # Mutant starts at fraction 1e-7 and stops at |Delta log| = 6, so it stays rare:
    # Delta log(B_m/B_r) / d_fin estimates the invasion fitness s per cycle.
    runs["s"] = runs["final_delta_logratio"] / runs["final_cycle"]
    return runs.groupby(["sigma_f_resident", "sigma_f_mutant"], as_index=False)["s"].mean()


def plot_resident_mutant_heatmap(ax: plt.Axes, cax: plt.Axes) -> None:
    panel = load_invasion_fitness(PANEL_C_SIGMA_D)
    resident_values = np.sort(panel["sigma_f_resident"].unique())
    mutant_values = np.sort(panel["sigma_f_mutant"].unique())
    pivot = panel.pivot(index="sigma_f_mutant", columns="sigma_f_resident", values="s") / S_UNIT
    pivot = pivot.reindex(index=mutant_values, columns=resident_values)

    vmax = float(np.nanpercentile(np.abs(pivot.to_numpy(float)), 98.0))
    mesh = ax.pcolormesh(
        grid_edges(resident_values, log=True),
        grid_edges(mutant_values, log=True),
        pivot.to_numpy(float),
        cmap="viridis",
        norm=SymLogNorm(linthresh=0.02, linscale=0.75, vmin=-vmax, vmax=vmax, base=10),
        shading="auto",
    )
    ax.contour(resident_values, mutant_values, pivot.to_numpy(float), levels=[0.0], colors="white", linewidths=1.3)
    diagonal_min = max(resident_values.min(), mutant_values.min())
    diagonal_max = min(resident_values.max(), mutant_values.max())
    ax.plot([diagonal_min, diagonal_max], [diagonal_min, diagonal_max], color="0.20", lw=0.9, ls=(0, (3, 2)))
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(grid_edges(resident_values, log=True)[0], grid_edges(resident_values, log=True)[-1])
    ax.set_ylim(grid_edges(mutant_values, log=True)[0], grid_edges(mutant_values, log=True)[-1])
    ticks, labels = sigma_ticks(resident_values)
    ax.set_xticks(ticks)
    ax.set_yticks(ticks)
    ax.set_xticklabels(labels)
    ax.set_yticklabels(labels)
    ax.minorticks_off()
    ax.set_xlabel(r"resident $\sigma_f$")
    ax.set_ylabel(r"mutant $\sigma_f$")
    ax.set_box_aspect(1)
    cb = plt.colorbar(mesh, cax=cax, extend="both")
    cax.set_title("invasion fitness\n" + r"$s\ (10^{-3})$", pad=3, fontsize=7.8)
    cb.set_ticks([-1, -0.1, 0, 0.1, 1])
    cb.set_ticklabels([r"$-1$", r"$-10^{-1}$", r"$0$", r"$10^{-1}$", r"$1$"])
    cb.ax.tick_params(labelsize=7.4, pad=1)
    cb.ax.minorticks_off()
    sns.despine(ax=ax)
    add_panel_label(ax, "C")


def main() -> int:
    set_style()
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    fig_w, fig_h = 7.15, 2.55
    fig = plt.figure(figsize=(fig_w, fig_h))

    def rect(x: float, y: float, w: float, h: float) -> list[float]:
        return [x / fig_w, y / fig_h, w / fig_w, h / fig_h]

    axis_h = 1.55
    bottom = 0.58
    ax_traj = fig.add_axes(rect(0.48, bottom, 1.88, axis_h))
    ax_phase = fig.add_axes(rect(2.92, bottom, 1.75, axis_h))
    ax_pair = fig.add_axes(rect(5.35, bottom, axis_h, axis_h))
    cax_pair = fig.add_axes(rect(7.05, bottom, 0.055, axis_h))

    plot_trajectories(ax_traj)
    plot_phase_diagram(ax_phase)
    plot_resident_mutant_heatmap(ax_pair, cax_pair)

    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{FIG_BASENAME}.{ext}", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)
    print(FIG_DIR / f"{FIG_BASENAME}.pdf")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
