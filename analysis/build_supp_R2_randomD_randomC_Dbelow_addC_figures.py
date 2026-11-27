#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".mplconfig"))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns


SIMS_DIR = ROOT / "data" / "sims"
DATA_DIR = ROOT / "data" / "supporting"
FIG_DIR = ROOT / "figures"
DATA_DIR.mkdir(parents=True, exist_ok=True)
FIG_DIR.mkdir(parents=True, exist_ok=True)

# Default: paper-scale runs (sigma_c = 0 and sigma_c = 4 collected separately).
# `--fast` (used by pipelines/figS_randomC/run.py) reads both from one directory.
D_ONLY_DIR = SIMS_DIR / "supp_R2_randomD_randomC_Donly_v01_combined"
ADD_C_DIR = SIMS_DIR / "supp_R2_randomD_randomC_Dbelow_addC_v01_combined"
FIG_BASE = "supp_R2_randomD_randomC_Dbelow_vs_addC_focused"
SELECTED_SIGMA_D = 1.205
SELECTED_SIGMA_C_ABOVE = 4.0
SELECTED_SIGMA_F = (0.004, 0.0075)
TRAJECTORY_SIGMA_F = 0.0075

ENV_ORDER = ["D only", "D + c"]
ENV_COLORS = {
    "D only": "#7a7a7a",
    "D + c": "#2a9d8f",
}
ENV_MARKERS = {
    0.004: "o",
    0.0075: "s",
}


def set_style() -> None:
    sns.set_theme(style="ticks", context="talk")
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "axes.labelsize": 14,
            "xtick.labelsize": 11,
            "ytick.labelsize": 11,
            "legend.fontsize": 9,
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


def read_selected() -> tuple[pd.DataFrame, pd.DataFrame]:
    runs = []
    traces = []
    for outdir, label, sigma_c in (
        (D_ONLY_DIR, "D only", 0.0),
        (ADD_C_DIR, "D + c", SELECTED_SIGMA_C_ABOVE),
    ):
        run_path = outdir / "competition_runs.csv"
        trace_path = outdir / "competition_trace_samples.csv"
        if not run_path.exists():
            raise SystemExit(f"Missing run table: {run_path}")
        if not trace_path.exists():
            raise SystemExit(f"Missing trace table: {trace_path}")

        run = pd.read_csv(run_path)
        run = run[
            np.isclose(run["sigma_D"], SELECTED_SIGMA_D)
            & np.isclose(run["sigma_c"], sigma_c)
            & run["sigma_f"].isin(SELECTED_SIGMA_F)
        ].copy()
        run["environment"] = label
        runs.append(run)

        trace = pd.read_csv(trace_path)
        trace = trace[
            np.isclose(trace["sigma_D"], SELECTED_SIGMA_D)
            & np.isclose(trace["sigma_c"], sigma_c)
            & np.isclose(trace["sigma_f"], TRAJECTORY_SIGMA_F)
        ].copy()
        trace["environment"] = label
        traces.append(trace)

    run_df = pd.concat(runs, ignore_index=True)
    trace_df = pd.concat(traces, ignore_index=True)
    if run_df.empty or trace_df.empty:
        raise SystemExit("Selected D-only / D+c comparison is empty")

    run_df.to_csv(DATA_DIR / f"{FIG_BASE}_runs.csv", index=False)
    trace_df.to_csv(DATA_DIR / f"{FIG_BASE}_trace.csv", index=False)
    return run_df, trace_df


def env_xtick_label(df: pd.DataFrame, environment: str) -> str:
    row = df[df["environment"].eq(environment)].iloc[0]
    return "\n".join(
        [
            environment,
            rf"$\sigma_c={row['sigma_c']:g}$",
            rf"$\sigma_{{\zeta,\mathrm{{eff}}}}\simeq{row['sigma_eff_measured']:.2f}$",
        ]
    )


def plot_trajectory(ax: plt.Axes, trace: pd.DataFrame, runs: pd.DataFrame) -> None:
    max_cycle = min(120_000, float(trace["cycle"].max()))
    trace = trace[trace["cycle"].le(max_cycle)].copy()

    for environment in ENV_ORDER:
        color = ENV_COLORS[environment]
        subset = trace[trace["environment"].eq(environment)]
        for _, group in subset.groupby("run_id", sort=False):
            group = group.sort_values("cycle")
            ax.plot(
                group["cycle"] / 1000.0,
                group["mutant_fraction"],
                color=color,
                lw=1.0,
                alpha=0.13,
                solid_capstyle="round",
            )

        mean_trace = (
            subset.groupby("cycle", as_index=False)["mutant_fraction"]
            .mean()
            .sort_values("cycle")
        )
        ax.plot(
            mean_trace["cycle"] / 1000.0,
            mean_trace["mutant_fraction"],
            color=color,
            lw=3.2,
            label=environment,
        )

    ax.axhline(0.5, color="0.65", lw=1.0, ls=(0, (2, 2)))
    ax.set_xlim(0, np.ceil(max_cycle / 10_000.0) * 10.0)
    ax.set_ylim(-0.02, 1.02)
    ax.set_xlabel(r"serial dilution cycle $d$ ($10^3$)")
    ax.set_ylabel("mutant biomass fraction")
    ax.text(
        0.97,
        0.05,
        rf"$\sigma_D={SELECTED_SIGMA_D:g}$, $\sigma_f={TRAJECTORY_SIGMA_F:.4f}$",
        transform=ax.transAxes,
        ha="right",
        va="bottom",
        fontsize=10,
        color="0.2",
    )
    ax.legend(frameon=False, loc="center right")


def plot_tail_logratio(ax: plt.Axes, runs: pd.DataFrame) -> None:
    rng = np.random.default_rng(20260515)
    offsets = {0.004: -0.09, 0.0075: 0.09}
    for environment_index, environment in enumerate(ENV_ORDER):
        env_runs = runs[runs["environment"].eq(environment)]
        for sigma_f in SELECTED_SIGMA_F:
            subset = env_runs[np.isclose(env_runs["sigma_f"], sigma_f)]
            x = environment_index + offsets[float(sigma_f)]
            jitter = rng.normal(0.0, 0.018, len(subset))
            ax.scatter(
                np.full(len(subset), x) + jitter,
                subset["tail_mean_logratio"],
                s=16,
                color=ENV_COLORS[environment],
                alpha=0.18,
                linewidth=0,
            )
            sem = subset["tail_mean_logratio"].std(ddof=1) / np.sqrt(len(subset))
            ax.errorbar(
                x,
                subset["tail_mean_logratio"].mean(),
                yerr=sem,
                marker=ENV_MARKERS[float(sigma_f)],
                ms=8,
                lw=2.6,
                capsize=3,
                color=ENV_COLORS[environment],
                mec="white",
                mew=0.8,
            )

    ax.axhline(0.0, color="0.55", lw=1.1, ls=(0, (2, 2)))
    ax.set_xticks(range(len(ENV_ORDER)))
    ax.set_xticklabels([env_xtick_label(runs, env) for env in ENV_ORDER])
    ax.set_ylabel(r"tail log-ratio $\ell$")
    ax.set_xlabel(r"same $\sigma_D=1.205$")
    ax.set_ylim(-6.3, 6.3)
    handles = [
        plt.Line2D([0], [0], marker="o", color="0.2", lw=0, ms=7, label=rf"$\sigma_f=0.0040$"),
        plt.Line2D([0], [0], marker="s", color="0.2", lw=0, ms=7, label=rf"$\sigma_f=0.0075$"),
    ]
    ax.legend(handles=handles, frameon=False, loc="center", bbox_to_anchor=(0.54, 0.37))


def plot_figure(runs: pd.DataFrame, trace: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(9.4, 3.9), layout="constrained")
    plot_trajectory(axes[0], trace, runs)
    plot_tail_logratio(axes[1], runs)
    for ax in axes:
        sns.despine(ax=ax)
    for ext in ("png", "pdf"):
        fig.savefig(FIG_DIR / f"{FIG_BASE}.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    global D_ONLY_DIR, ADD_C_DIR
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--d-only-dir", type=Path, default=None, help="run directory with sigma_c = 0 rows")
    parser.add_argument("--add-c-dir", type=Path, default=None, help="run directory with sigma_c = 4 rows")
    parser.add_argument("--sims-dir", type=Path, default=None, help="directory containing both run tables (fast mode)")
    args = parser.parse_args()
    if args.sims_dir is not None:
        D_ONLY_DIR = ADD_C_DIR = args.sims_dir
    if args.d_only_dir is not None:
        D_ONLY_DIR = args.d_only_dir
    if args.add_c_dir is not None:
        ADD_C_DIR = args.add_c_dir
    set_style()
    runs, trace = read_selected()
    plot_figure(runs, trace)
    print(f"Wrote {FIG_BASE}")


if __name__ == "__main__":
    main()
