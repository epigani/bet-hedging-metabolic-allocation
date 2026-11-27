#!/usr/bin/env python3
"""Pipeline of main Fig. 5: joint evolution of (f, sigma_f, sigma_q) in four regions of the strategy map (M = 5).

plan  ->  Julia simulator sim/simulate_evolution.jl (one run per region x initial condition x replicate)
      ->  analysis/build_main_fig5_evolution_figure.py (biomass-weighted trajectories) -> figures/main_fig5_evolution.{pdf,png}

usage (from the repository root):
    python pipelines/fig5/run.py [--fast | --full] [--jobs N] [--plan-only] [--force] [--no-figure]
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import csv
import os
import subprocess
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1].parent
SIMDIR = ROOT / "data" / "sims"
SCRIPT = "sim/simulate_evolution.jl"
JULIA = os.environ.get("JULIA", "julia")

# model constants (resident physiology, glycolytic lag; see Table of simulation settings of the supplement)
LAMBDA_M, LAMBDA_S = 2.85, 1.1
DELTABAR = 3.5      # mean log dilution factor
M = 5               # resources

# Regions of the map of Fig. 4C: (lambda_opt tau_0, sigma_zeta). The raw dilution noise sigma_D that realizes the target sigma_zeta
# was solved once on the stationary resident biomass map (c = 1, deltabar = 3.5) and is stored here.
REGIONS = {"neither": (0.8, 0.4), "allin": (1.5, 0.4), "nol": (0.7, 1.6), "mixed": (1.5, 1.6)}
SIGMA_D = {0.4: 0.4157, 1.6: 1.6658}
# initial (sigma_f, sigma_q): low-low, high-low, low-high, high-high; mean f is the optimal f of the homogeneous resident
INITS = {"ll": (0.01, 0.1), "hl": (0.15, 0.1), "lh": (0.01, 3.0), "hh": (0.15, 3.0)}

# Paper-scale protocol (run directories supp_manyR_fig5_long_v01__*): 8 histories per region (4 initial conditions x 2 replicates).
FULL = dict(prefix="supp_manyR_fig5_long_v01", inits=["ll", "hl", "lh", "hh"], reps=2, ncycles=500_000, tail_start=250_000, npheno=101, print_step=1000,
            sigma_m_phi=0.03, sigma_m_sf=0.02, sigma_m_sq=0.2, max_lineages=50, inv_time=10.0, seed_base=20261130, sq_cap=10.0)
# Reduced protocol: 2 initial conditions x 1 replicate, very short runs, coarse phenotype quadrature, larger mutation steps (see README).
FAST = dict(prefix="fast_fig5", inits=["ll", "hh"], reps=1, ncycles=15_000, tail_start=7_500, npheno=31, print_step=100,
            sigma_m_phi=0.03, sigma_m_sf=0.08, sigma_m_sq=0.5, max_lineages=30, inv_time=3.0, seed_base=20261130, sq_cap=10.0)


def lambda_opt_uniform(tau0: float, deltabar: float) -> float:
    return LAMBDA_S / (1.0 + tau0 * LAMBDA_S / deltabar)


def f_from_lambda(lam: float) -> float:
    return lam * (LAMBDA_M - LAMBDA_S) / (LAMBDA_M - lam) / LAMBDA_S


def build_plan(p: dict) -> pd.DataFrame:
    """One row per run. tau_0 is solved from x = lambda_opt tau_0 at deltabar: tau_0 = 1 / (lambda* (1/x - 1/deltabar))."""
    rows = []
    for ireg, (reg, (x, sz)) in enumerate(REGIONS.items()):
        tau0 = 1.0 / (LAMBDA_S * (1.0 / x - 1.0 / DELTABAR))
        f_opt = f_from_lambda(lambda_opt_uniform(tau0, DELTABAR))
        for i, init in enumerate(["ll", "hl", "lh", "hh"]):
            if init not in p["inits"]:
                continue
            sf0, sq0 = INITS[init]
            for rep in range(1, p["reps"] + 1):
                rows.append(dict(name=f"M{M}_{reg}_{init}_rep{rep}", M=M, tau0=round(tau0, 6), deltabar=DELTABAR, sigma_D=SIGMA_D[sz], sigma_zeta_target=sz,
                                 init_label=init, rep=rep, init_f=f_opt, init_sigma_f=sf0, init_sigma_q=sq0, ncycles=p["ncycles"], tail_start=p["tail_start"],
                                 npheno=p["npheno"], max_lineages=p["max_lineages"], sq_cap=p["sq_cap"], sigma_m_phi=p["sigma_m_phi"], sigma_m_sf=p["sigma_m_sf"],
                                 sigma_m_sq=p["sigma_m_sq"], seed=p["seed_base"] + 100 * ireg + 10 * i + rep, l_thr=-12.0, seed_rel=1e-7, inv_time=p["inv_time"],
                                 print_step=p["print_step"], region=reg))
    return pd.DataFrame(rows)


def env_for(r: pd.Series, outdir: str) -> dict:
    env = os.environ.copy()
    env.update({
        "STAGE36_OUTDIR": outdir, "STAGE36_RANDOM_SEED": str(int(r.seed)), "STAGE36_R": str(int(r.M)), "STAGE36_LAG_TYPE": "carbon",
        "STAGE36_TRANSITION_MODE": "constant", "STAGE36_TRANSITION_RHO": "0.0", "STAGE36_LOGD_MEAN": f"{r.deltabar:.16g}",
        "STAGE36_TAU0": f"{r.tau0:.12g}", "STAGE36_ENV_PAIRS": f"{r.sigma_D:.12g},0.0", "STAGE36_INV_TIME": f"{r.inv_time:.12g}",
        "STAGE36_INV_TYPE": "mutation_both", "STAGE36_SIGMA_M_PHI": f"{r.sigma_m_phi:.12g}", "STAGE36_SIGMA_M_SF": f"{r.sigma_m_sf:.12g}",
        "STAGE36_SIGMA_M_SQ": f"{r.sigma_m_sq:.12g}", "STAGE36_MUTATION_AXIS_MODE": "independent", "STAGE36_PHENO_DIST": "beta",
        "STAGE36_EXTINCTION_MODE": "relative", "STAGE36_SEED_MODE": "relative", "STAGE36_SEED_REL": f"{r.seed_rel:.12g}",
        "STAGE36_L_THR": f"{r.l_thr:.12g}", "STAGE36_NCYCLES": str(int(r.ncycles)), "STAGE36_TAIL_START": str(int(r.tail_start)),
        "STAGE36_PRINT_STEP": str(int(r.print_step)), "STAGE36_STATUS_EVERY": str(max(int(r.ncycles) // 10, 1)), "STAGE36_NPHENO": str(int(r.npheno)),
        "STAGE36_MAX_LINEAGES": str(int(r.max_lineages)), "STAGE36_INIT_F": f"{r.init_f:.12g}",
        "STAGE36_INIT_SIGMA_F": f"{r.init_sigma_f:.12g}", "STAGE36_INIT_SIGMA_Q": f"{r.init_sigma_q:.12g}", "EVO_SIGMA_Q_CAP": f"{r.sq_cap:.12g}",
        "JULIA_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "VECLIB_MAXIMUM_THREADS": "1",
    })
    return env


def run_case(r: dict, prefix: str, force: bool) -> dict:
    outdir = f"{prefix}__{r['name']}"
    r = pd.Series(r)
    if (SIMDIR / outdir / "sigmaonly_dynamics_summary.csv").exists() and not force:
        return dict(name=r["name"], status="skipped_existing")
    (ROOT / "data" / "logs").mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with (ROOT / "data" / "logs" / f"{outdir}.log").open("wb") as log:
        proc = subprocess.run([JULIA, f"--project={ROOT}", str(ROOT / SCRIPT)], cwd=ROOT, env=env_for(r, outdir), stdout=log, stderr=subprocess.STDOUT)
    row = dict(name=r["name"], status="finished" if proc.returncode == 0 else "failed", elapsed_seconds=round(time.perf_counter() - t0, 1), returncode=proc.returncode)
    if (SIMDIR / outdir).exists():       # run-level manifest next to metadata.csv
        m = {**{k: str(v) for k, v in r.items()}, **row, "script": SCRIPT, "finished_at": datetime.now().astimezone().isoformat(timespec="seconds")}
        with (SIMDIR / outdir / "manifest.csv").open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(m)); w.writeheader(); w.writerow(m)
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group(); g.add_argument("--fast", action="store_true"); g.add_argument("--full", action="store_true")
    ap.add_argument("--jobs", type=int, default=3, help="concurrent Julia processes (fast: 3; full: as many cores as available)")
    ap.add_argument("--plan-only", action="store_true", help="write the plan and stop")
    ap.add_argument("--force", action="store_true", help="re-run existing run directories")
    ap.add_argument("--no-figure", action="store_true")
    a = ap.parse_args()
    p = FULL if a.full else FAST
    plan = build_plan(p)
    (ROOT / "data" / "supporting").mkdir(parents=True, exist_ok=True)
    plan_path = ROOT / "data" / "supporting" / f"{p['prefix']}_plan.csv"
    plan.to_csv(plan_path, index=False); print(f"{len(plan)} runs -> {plan_path}")
    if a.plan_only:
        return
    t0 = time.perf_counter()
    with cf.ThreadPoolExecutor(max_workers=a.jobs) as pool:
        futs = [pool.submit(run_case, r, p["prefix"], a.force) for r in plan.to_dict("records")]
        for fu in cf.as_completed(futs):
            print(fu.result(), flush=True)
    print(f"simulations done in {time.perf_counter() - t0:.0f} s")
    if a.no_figure:
        return
    sys.path.insert(0, str(ROOT / "analysis"))
    subprocess.run([sys.executable, str(ROOT / "analysis" / "build_main_fig5_evolution_figure.py"), "--prefix", p["prefix"], "--every", str(p["print_step"]),
                    "--prepare", "--layout", "grid"], cwd=ROOT, check=True)
    # run-level tail diagnostics (tail means of sigma_f^B, sigma_q^B, lineage entropy, drift) -> data/supporting/<prefix>_tail_runs.csv
    subprocess.run([sys.executable, str(ROOT / "analysis" / "analyze_supp_manyR_fq_both_evolution.py"), p["prefix"], "--every", str(p["print_step"])], cwd=ROOT, check=True)


if __name__ == "__main__":
    main()
