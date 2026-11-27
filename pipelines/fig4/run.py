#!/usr/bin/env python3
"""Main Fig. 4 (many resources): simulations of panels C, D, E, tables, and the figure builder.

  python pipelines/fig4/run.py            # --fast (default): reduced grids, about 10 minutes on 3 processes
  python pipelines/fig4/run.py --full     # paper-scale protocol (days of CPU; use --procs to match the machine)
  python pipelines/fig4/run.py --only D   # only some panels (C, D, E); --figure-only rebuilds the figure from the existing tables

Stages
  C  sim/manyR_regime_competition.jl      four genotypes (homogeneous / sigma_f / sigma_q / both) at random points of the (lambda_opt tau_0, sigma_zeta) plane
  D  sim/manyR_symmetric_invasibility.jl  rare sigma_f mutant against the homogeneous resident, logistic fit of the critical noise versus M
  E  sim/simulate_evolution.jl  joint evolution of f, sigma_f, sigma_q at sigma_zeta = 0.4 versus lambda_opt tau_0
Outputs: data/sims/manyR_*, data/supporting/manyR_*.csv, figures/main_manyR_strategies.{pdf,png}
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import fig4_lib as L  # noqa: E402

ROOT, SIMS, SUP = L.ROOT, L.SIMS, L.SUP

# --------------------------------------------------------------------------------------------------------------------
# protocols.  FULL = Table of simulation settings of the paper (4C, 4D, 4E); FAST = reduced version of the same assays.
# --------------------------------------------------------------------------------------------------------------------
FAST = dict(
    # C: Sobol points of the map; paper: 2 x 1024 points, <= 4e4 cycles, NPHENO 101, stop at fraction > 0.999 held 300 cycles
    C=dict(batches=[(0, 192)], ncycles=12000, npheno=41, hold=100, min_cycles=500, stop_frac=0.999, min_leader=0.9, outname="manyR_competition_fast"),
    # D: rare sigma_f mutant; paper: M = 2,3,4,6,8,10,12,14,16, 20 histories, 11 noise values, sigma_f(mutant) = 0.004, <= 2e5 cycles, NPHENO 101
    D=dict(ms=[3, 4, 8, 16], zeta_offsets=[-0.15, -0.05, 0.0, 0.05, 0.12, 0.22], reps=6, sigma_f_mut=0.03, npheno=31, ncycles_max=10000, min_cycles=1000,
           stop_window=400, check_every=50, tail_window=2000, stop_delta=5.0, n_boot=100, prefix="manyR_invasion_fast"),
    # E: joint evolution; paper: M = 5,8,12, 12 values of lambda_opt tau_0, 2 histories, 5e5 cycles, NPHENO 101, K = 50, sigma_m_sf = 0.02, sigma_m_sq = 0.2
    E=dict(ms=[5, 8, 12], xs=[0.8, 1.0, 1.25, 1.5], reps=1, ncycles=20000, tail_start=12000, npheno=21, max_lineages=8, sigma_m_phi=0.03,
           sigma_m_sf=0.04, sigma_m_sq=0.5, prefix="manyR_evo_fast"),
)
FULL = dict(
    C=dict(batches=[(0, 1024), (1024, 1024)], ncycles=40000, npheno=101, hold=300, min_cycles=1000, stop_frac=0.999, min_leader=None, outname="manyR_competition_full"),
    D=dict(cases=L.D_FULL_CASES, offsets=L.D_OFFSETS_FULL, reps=20, sigma_f_mut=0.004, npheno=101, ncycles_max=200000, min_cycles=10000, stop_window=1500,
           check_every=100, tail_window=5000, stop_delta=6.0, n_boot=400, prefix="manyR_invasion_full"),
    E=dict(ms=[5, 8, 12], xs=[0.6, 0.8, 0.9, 0.95, 0.975, 1.0, 1.025, 1.05, 1.1, 1.25, 1.5, 2.0], reps={0.6: 1, 0.8: 1, 1.5: 1, 2.0: 1}, default_reps=2,
           max_x={12: 1.1}, ncycles=500000, tail_start=250000, npheno=101, max_lineages=50, sigma_m_phi=0.03, sigma_m_sf=0.02, sigma_m_sq=0.2,
           prefix="manyR_evo_full"),
)


def banner(msg: str) -> None:
    print(f"\n=== {msg}", flush=True)


# --------------------------------------------------------------------------------------------------------------------
# C
# --------------------------------------------------------------------------------------------------------------------
def stage_C(cfg: dict, procs: int, fast: bool) -> None:
    banner("panel C: four-genotype competition map")
    map_path = SUP / "manyR_sigmaD_to_sigma_zeta_map_regime.csv"
    if map_path.exists():
        table = pd.read_csv(map_path)
    else:                                       # biomass map: (deltabar, sigma_D) -> sigma_zeta, deltabar = 2 lambda_opt tau_0 in [0.5, 16]
        table = L.sigma_D_grid_map(np.geomspace(0.45, 17.0, 12))
        map_path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(map_path, index=False)
    combined = []
    for b, (start, n) in enumerate(cfg["batches"], start=1):
        outname = cfg["outname"] if len(cfg["batches"]) == 1 else f"{cfg['outname']}_b{b:03d}"
        plan = L.regime_plan(start, n, cfg["ncycles"], cfg["npheno"], table)
        plan_path = SUP / f"{outname}_plan.csv"
        plan.to_csv(plan_path, index=False)
        L.run_parallel(L.regime_jobs(plan_path, outname, procs, cfg["hold"], cfg["min_cycles"], cfg["stop_frac"]), procs, f"C{b}")
        combined.append(L.collect_regime(outname, procs))
    t = L.regime_points_table(combined, SUP / "manyR_competition_map_points.csv", cfg["min_leader"])
    print(f"  {len(t)} points; winners: {t['winner'].value_counts().to_dict()}")


# --------------------------------------------------------------------------------------------------------------------
# D
# --------------------------------------------------------------------------------------------------------------------
def stage_D(cfg: dict, procs: int, fast: bool) -> None:
    banner("panel D: critical noise versus M (rare mutants)")
    dirs: list[Path] = []
    jobs = []
    if fast:
        # one job per (M, lag); the grid of imposed sigma_D is built around the theoretical sigma_zeta,c through the biomass map
        for lag in ("gluco", "carbon"):
            for M in sorted(cfg["ms"], reverse=True):
                theory = L.sigma_crit_theory(lag, M)
                sd = np.round(L.zeta_to_imposed([theory + o for o in cfg["zeta_offsets"]]), 4)
                name = f"{cfg['prefix']}_M{M}_{lag}"
                env = L.invasion_env(name, str(M), lag, "", cfg["reps"], cfg["npheno"], cfg["sigma_f_mut"], cfg["ncycles_max"], cfg["min_cycles"],
                                     cfg["stop_window"], cfg["check_every"], cfg["tail_window"], 20260523 + M)
                env.pop("MANYR_INV_SIGMA_ZETA_OFFSETS")
                env["MANYR_INV_SIGMA_ZETA_VALUES"] = ",".join(f"{v:g}" for v in sd)
                env["MANYR_INV_STOP_DELTA_LOGRATIO"] = f"{cfg['stop_delta']:g}"
                jobs.append(("sim/manyR_symmetric_invasibility.jl", env, name))
                dirs.append(SIMS / name)
    else:
        for name, ms, seed in cfg["cases"]:
            for i in range(1, procs + 1):
                outname = f"{cfg['prefix']}_{name}"
                env = L.invasion_env(outname, ms, "carbon,gluco", cfg["offsets"], cfg["reps"], cfg["npheno"], cfg["sigma_f_mut"], cfg["ncycles_max"],
                                     cfg["min_cycles"], cfg["stop_window"], cfg["check_every"], cfg["tail_window"], seed, shard=(i, procs))
                jobs.append(("sim/manyR_symmetric_invasibility.jl", env, f"{outname}_shard{i:02d}of{procs:02d}"))
                dirs.append(SIMS / f"{outname}_shard{i:02d}of{procs:02d}")
    L.run_parallel(jobs, procs, "D")
    t = L.threshold_table(dirs, SUP / "manyR_threshold_vs_M.csv", n_boot=cfg["n_boot"])
    print(t[["lag_type", "M", "sigma_zeta_crit_theory", "sigma_zeta_crit_numeric", "ci_low_eff", "ci_high_eff", "estimate_status"]].round(3).to_string(index=False))


# --------------------------------------------------------------------------------------------------------------------
# E
# --------------------------------------------------------------------------------------------------------------------
def stage_E(cfg: dict, procs: int, fast: bool) -> None:
    banner("panel E: joint evolution, prepared futures")
    plans = []
    for M in cfg["ms"]:
        for x in cfg["xs"]:
            if x > cfg.get("max_x", {}).get(M, np.inf):
                continue
            reps = cfg["reps"][x] if isinstance(cfg["reps"], dict) and x in cfg["reps"] else (cfg["default_reps"] if isinstance(cfg["reps"], dict) else cfg["reps"])
            plans.append(L.evo_plan([M], [x], reps, cfg["ncycles"], cfg["tail_start"], cfg["npheno"], cfg["max_lineages"], cfg["sigma_m_phi"],
                                    cfg["sigma_m_sf"], cfg["sigma_m_sq"]))
    plan = pd.concat(plans, ignore_index=True)
    plan = plan.sort_values("M", ascending=False, kind="stable")          # longest runs first
    plan.to_csv(SUP / f"{cfg['prefix']}_plan.csv", index=False)
    L.run_parallel(L.evo_jobs(plan, cfg["prefix"]), procs, "E")
    L.write_evo_manifests(plan, cfg["prefix"])
    t = L.evo_table(cfg["prefix"], SUP / "manyR_prepared_futures.csv")
    print(t.groupby(["M", "x_target"])[["x_real", "eH", "sigma_q"]].median().round(3).to_string())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fast", action="store_true", help="reduced protocol (default)")
    g.add_argument("--full", action="store_true", help="paper-scale protocol (days of CPU)")
    ap.add_argument("--procs", type=int, default=None, help="concurrent Julia processes (default 3 in fast mode, 11 in full mode)")
    ap.add_argument("--only", default="C,D,E", help="comma-separated panels to simulate (default C,D,E)")
    ap.add_argument("--figure-only", action="store_true", help="skip the simulations, rebuild the figure from the existing tables")
    ap.add_argument("--force", action="store_true", help="delete the outputs of the selected stages of this mode before running")
    a = ap.parse_args()
    fast = not a.full
    cfgs = FAST if fast else FULL
    procs = a.procs or (3 if fast else 11)
    t0 = time.time()
    panels = [p.strip().upper() for p in a.only.split(",") if p.strip()]
    if not a.figure_only:
        for p, fn in (("C", stage_C), ("D", stage_D), ("E", stage_E)):
            if p not in panels:
                continue
            if a.force:
                pref = cfgs[p].get("outname") or cfgs[p]["prefix"]
                for d in SIMS.glob(f"{pref}*"):
                    shutil.rmtree(d, ignore_errors=True)
            fn(cfgs[p], procs, fast)
    banner("figure")
    subprocess.run([sys.executable, str(ROOT / "analysis" / "build_main_manyR_strategies_figure.py")], cwd=ROOT, check=True)
    print(f"done in {(time.time() - t0) / 60:.1f} min ({'fast' if fast else 'full'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
