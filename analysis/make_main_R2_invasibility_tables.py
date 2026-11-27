#!/usr/bin/env python3
"""Light tables read by analysis/build_main_R2_invasibility_figure.py (main Fig. 2).

Inputs (data/sims, written by sim/supp_R2_randomD_fixedC_{competition,invasibility}.jl and collected with
analysis/collect_supp_R2_randomD_fixedC_*.py):
  * competition run tables (one or several directories) -> win probability map and transition line (panel B);
  * one competition directory with trace samples        -> trajectory quantiles of three representative cases (panel A);
  * one invasibility directory                          -> run-level table at the panel-C noise (panel C).
Outputs (data/supporting):
  supp_R2_randomD_fixedC_competition_{aggregated_clean,transition,trajectory_summary}.csv
  supp_R2_fixed_competition_sigmaD_to_sigmazeta_eff_map.csv
  supp_R2_randomD_fixedC_invasibility_runs_sigmaD<value>.csv

Noise coordinates. The simulators take the imposed dilution noise sigma_D (std of log D over its mean) and, for
historical reasons, store it in a column named `sigma_zeta`. The growth-factor noise sigma_zeta (relative fluctuation
of the cycle log growth factor) is obtained by simulating the resident biomass recursion for each sigma_D
(`sigma_zeta_eff`, monotone map written to the noise-map table).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIMS_DIR = ROOT / "data" / "sims"
DATA_DIR = ROOT / "data" / "supporting"
COMP_PREFIX = "supp_R2_randomD_fixedC_competition"
INV_PREFIX = "supp_R2_randomD_fixedC_invasibility"
NOISE_MAP_NAME = "supp_R2_fixed_competition_sigmaD_to_sigmazeta_eff_map.csv"

# Representative cases of panel A: (label, target sigma_f, imposed sigma_D). The nearest simulated sigma_f is used.
TRAJECTORY_CASES = [
    ("below transition", 0.028, 1.1),
    ("heterogeneous wins", 0.028, 1.5),
    ("too wide loses", 0.469, 1.5),
]


def safe_std(series: pd.Series) -> float:
    return float(series.std(ddof=1)) if len(series) > 1 else 0.0


# ----------------------------------------------------------------------------------------------------------------
# sigma_D -> sigma_zeta map
# ----------------------------------------------------------------------------------------------------------------
def _logaddexp(a: float, b: float) -> float:
    m = a if a > b else b
    return m + math.log1p(math.exp(-abs(a - b)))


def simulate_effective_sigma(sigma_d: float, logd_mean: float, n_mc: int, burn: int, rng: np.random.Generator) -> dict:
    """sigma_zeta of the resident biomass recursion for gamma-distributed log D with mean `logd_mean` and
    relative standard deviation `sigma_d`. delta^d = log((N^d + c)/N^d) is the cycle log growth factor."""
    if sigma_d <= 1.0e-12:
        return {"sigma_D": sigma_d, "sigma_zeta_eff": 0.0, "sigma_logD_empirical": 0.0, "mean_delta_eff": logd_mean}
    shape = 1.0 / sigma_d**2
    scale = logd_mean * sigma_d**2
    log_d = rng.gamma(shape=shape, scale=scale, size=n_mc + burn)
    log_biomass = -math.log(math.exp(logd_mean) - 1.0)
    delta_eff = np.empty(n_mc)
    out = 0
    for idx, log_d_i in enumerate(log_d.tolist()):
        demand = _logaddexp(0.0, -log_biomass)
        log_biomass = _logaddexp(log_biomass, 0.0) - log_d_i
        if idx >= burn:
            delta_eff[out] = demand
            out += 1
    zeta_eff = delta_eff / logd_mean - 1.0
    return {
        "sigma_D": sigma_d,
        "sigma_zeta_eff": float(zeta_eff.std(ddof=1)),
        "sigma_logD_empirical": float(log_d[burn:].std(ddof=1) / logd_mean),
        "mean_delta_eff": float(delta_eff.mean()),
    }


def build_noise_map(max_sigma_d: float, logd_mean: float, n_grid: int, n_mc: int, burn: int, seed: int) -> pd.DataFrame:
    path = DATA_DIR / NOISE_MAP_NAME
    if path.exists():
        cached = pd.read_csv(path)
        if (
            cached["sigma_D"].max() >= max_sigma_d
            and np.isclose(float(cached["logD_mean"].iloc[0]), logd_mean)
            and len(cached) == n_grid
        ):
            return cached
    rng = np.random.default_rng(seed)
    grid = np.linspace(0.0, max(2.05, max_sigma_d), n_grid)
    noise_map = pd.DataFrame([simulate_effective_sigma(float(s), logd_mean, n_mc, burn, rng) for s in grid])
    noise_map["logD_mean"] = logd_mean
    noise_map["sigma_zeta_eff"] = np.maximum.accumulate(noise_map["sigma_zeta_eff"].to_numpy(float))
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    noise_map.to_csv(path, index=False)
    return noise_map


def sigma_d_to_effective(values, noise_map: pd.DataFrame):
    arr = np.asarray(values, dtype=float)
    return np.interp(arr, noise_map["sigma_D"].to_numpy(float), noise_map["sigma_zeta_eff"].to_numpy(float))


# ----------------------------------------------------------------------------------------------------------------
# competition: win probability map and transition line
# ----------------------------------------------------------------------------------------------------------------
def read_runs(comp_dirs: list[Path], superseding: str | None) -> pd.DataFrame:
    """Pool the run tables. Cells (sigma_f, sigma_D) simulated by the dataset named `superseding` are taken from
    that dataset only (narrow refinement with more histories and longer runs); other datasets are pooled."""
    frames = []
    for comp_dir in comp_dirs:
        frame = pd.read_csv(comp_dir / "competition_runs.csv")
        frame["source_dataset"] = comp_dir.name
        frames.append(frame)
    runs = pd.concat(frames, ignore_index=True)
    if superseding:
        key = runs["sigma_f"].round(12).astype(str) + "|" + runs["sigma_zeta"].round(12).astype(str)
        has_sup = runs.assign(is_sup=runs["source_dataset"].eq(superseding), key=key).groupby("key")["is_sup"].transform("any")
        runs = runs[~has_sup | runs["source_dataset"].eq(superseding)].copy()
    return runs


def aggregate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    clean = runs[~runs["stopping_reason"].eq("numerical_failure")]
    return clean.groupby(["sigma_f", "sigma_f_relative", "sigma_zeta", "theory_f", "sigma_crit"], as_index=False).agg(
        n_reps_valid=("run_id", "size"),
        mutant_win_prob=("winner_score", lambda s: float((s > 0).mean())),
        resident_win_prob=("winner_score", lambda s: float((s < 0).mean())),
        mean_tail_logratio=("tail_mean_logratio", "mean"),
        mean_final_cycle=("final_cycle", "mean"),
        max_cycles_fraction=("stopping_reason", lambda s: float((s == "max_cycles").mean())),
    )


def linear_crossing(xs: np.ndarray, ys: np.ndarray, level: float = 0.5) -> tuple[float, str]:
    if len(xs) == 0:
        return np.nan, "none"
    for idx in range(1, len(xs)):
        if ys[idx - 1] < level <= ys[idx]:
            return float(xs[idx - 1] + (level - ys[idx - 1]) * (xs[idx] - xs[idx - 1]) / (ys[idx] - ys[idx - 1])), "upward"
    if np.all(ys >= level):
        return np.nan, f"always_ge_{level:g}"
    if np.all(ys < level):
        return np.nan, f"never_ge_{level:g}"
    return np.nan, "nonmonotone_no_first_upward"


def transition_table(agg: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for sigma_f, group in agg.groupby("sigma_f", sort=True):
        group = group.sort_values("sigma_D")
        cross, kind = linear_crossing(group["sigma_D"].to_numpy(float), group["mutant_win_prob"].to_numpy(float), 0.5)
        # legacy column name: the transition is expressed in the imposed sigma_D coordinate
        rows.append({"sigma_f": sigma_f, "crossing_type": kind, "transition_sigma_zeta": cross})
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------------------------------------------
# panel A: trajectories of the representative cases
# ----------------------------------------------------------------------------------------------------------------
def trajectory_summary(trace_dir: Path, noise_map: pd.DataFrame, trace_step: int) -> pd.DataFrame:
    runs_tab = pd.read_csv(trace_dir / "competition_runs.csv", usecols=["sigma_f", "ncycles_max"])
    runs_sf = np.sort(runs_tab["sigma_f"].unique())
    max_cycle = int(runs_tab["ncycles_max"].max())
    trace = pd.read_csv(trace_dir / "competition_trace_samples.csv", usecols=["sigma_f", "sigma_zeta", "rep", "cycle", "mutant_fraction"])
    pieces = []
    for label, sf_target, sigma_d in TRAJECTORY_CASES:
        sf = float(runs_sf[np.argmin(np.abs(runs_sf - sf_target))])
        sel = trace[np.isclose(trace["sigma_f"], sf, rtol=0, atol=1e-10) & np.isclose(trace["sigma_zeta"], sigma_d, rtol=0, atol=1e-10)]
        if sel.empty:
            raise RuntimeError(f"no trace rows for case {label!r} (sigma_f={sf}, sigma_D={sigma_d})")
        # runs stop early once a winner is decided: keep their last value up to the longest cycle (forward fill)
        cycles = np.union1d(sel["cycle"].unique(), np.arange(0, max_cycle + 1, trace_step))
        wide = sel.pivot_table(index="cycle", columns="rep", values="mutant_fraction").reindex(cycles).ffill()
        cycles = cycles[cycles % trace_step == 0]
        wide = wide.loc[cycles]
        summary = pd.DataFrame(
            {
                "case": label,
                "sigma_f": sf,
                "sigma_D": sigma_d,
                "sigma_zeta_eff": float(sigma_d_to_effective(sigma_d, noise_map)),
                "cycle": cycles,
                "q10": wide.quantile(0.1, axis=1).to_numpy(),
                "q50": wide.median(axis=1).to_numpy(),
                "q90": wide.quantile(0.9, axis=1).to_numpy(),
                "n_reps": wide.shape[1],
            }
        )
        pieces.append(summary)
    return pd.concat(pieces, ignore_index=True)


# ----------------------------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--comp-dirs", nargs="+", required=True, help="data/sims directories (names) with competition_runs.csv, pooled")
    ap.add_argument("--superseding", default=None, help="name of the pooled directory whose cells supersede the others")
    ap.add_argument("--trace-dir", required=True, help="data/sims directory with competition_trace_samples.csv")
    ap.add_argument("--inv-dir", required=True, help="data/sims directory with invasibility_runs.csv")
    ap.add_argument("--inv-sigma-d", type=float, default=1.5, help="imposed sigma_D of panel C")
    ap.add_argument("--trace-step", type=int, default=100, help="trace sampling step of the simulation (cycles)")
    ap.add_argument("--logd-mean", type=float, default=3.0)
    ap.add_argument("--noise-map-grid", type=int, default=141)
    ap.add_argument("--noise-map-mc", type=int, default=120_000)
    ap.add_argument("--noise-map-burn", type=int, default=6_000)
    ap.add_argument("--noise-map-seed", type=int, default=2026052105)
    args = ap.parse_args()

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    comp_dirs = [SIMS_DIR / d for d in args.comp_dirs]
    runs = read_runs(comp_dirs, args.superseding)
    noise_map = build_noise_map(
        float(runs["sigma_zeta"].max()), args.logd_mean, args.noise_map_grid, args.noise_map_mc, args.noise_map_burn, args.noise_map_seed
    )
    agg = aggregate_runs(runs)
    agg["sigma_D"] = agg["sigma_zeta"]
    agg["sigma_zeta_eff"] = sigma_d_to_effective(agg["sigma_D"], noise_map)
    transition = transition_table(agg)
    traj = trajectory_summary(SIMS_DIR / args.trace_dir, noise_map, args.trace_step)

    inv = pd.read_csv(SIMS_DIR / args.inv_dir / "invasibility_runs.csv")
    inv = inv[np.isclose(inv["sigma_zeta"], args.inv_sigma_d)]  # legacy column: imposed sigma_D
    inv = inv[["sigma_zeta", "sigma_f_resident", "sigma_f_mutant", "final_delta_logratio", "final_cycle"]]

    agg.to_csv(DATA_DIR / f"{COMP_PREFIX}_aggregated_clean.csv", index=False)
    transition.to_csv(DATA_DIR / f"{COMP_PREFIX}_transition.csv", index=False)
    traj.to_csv(DATA_DIR / f"{COMP_PREFIX}_trajectory_summary.csv", index=False)
    inv_path = DATA_DIR / f"{INV_PREFIX}_runs_sigmaD{str(args.inv_sigma_d).replace('.', 'p')}.csv"
    inv.to_csv(inv_path, index=False)
    print(f"competition: {len(runs)} runs, {len(agg)} cells, {agg['sigma_f'].nunique()} sigma_f, {agg['sigma_D'].nunique()} sigma_D")
    print(f"invasibility: {len(inv)} runs at sigma_D={args.inv_sigma_d} -> {inv_path.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
