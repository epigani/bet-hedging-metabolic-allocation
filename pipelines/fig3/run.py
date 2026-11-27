#!/usr/bin/env python3
"""Main Fig. 3 (two-resource evolution with one-axis mutations): simulations -> tables -> figure.

    python pipelines/fig3/run.py [--fast | --full] [--jobs N] [--dry-run] [--shard I/N] [--no-sim]

Each case is one run of sim/simulate_evolution.jl (coevolution of the mean
allocation f and the phenotypic variability sigma_f, one-axis mutations, M = 2, random dilution D,
constant supply c) at one imposed dilution noise sigma_D. Two kinds of runs:
  * "long": start at f = f_opt with sigma_f = 0.03 (replicates), give panel C (tail variability)
    and the faint trajectories of panels A, B;
  * "initcond": start at (f0, sigma_f0) on a grid, give the bold trajectories of panels A, B.
Outputs: data/sims/main_R2_evolution_<tag>_*, data/supporting/main_R2_evolution_<tag>_*.csv(.gz),
figures/main_R2_evolution.{pdf,png}.
"""
from __future__ import annotations

import argparse
import concurrent.futures as cf
import os
import shutil
import subprocess
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "analysis"))
SIMS = ROOT / "data" / "sims"
SUPPORT = ROOT / "data" / "supporting"
SIM_SCRIPT = "sim/simulate_evolution.jl"

F_OPT = 0.5206673236198858  # theoretical optimum (stored in the run metadata as theory_f)

# Common simulator settings (one-axis mutations, relative pruning/seeding, beta phenotype quadrature).
BASE_ENV = {
    "STAGE36_LOGD_MEAN": "1.9459101490553132",  # mean log D = log 7
    "STAGE36_PHENO_DIST": "beta",
    "STAGE36_EXTINCTION_MODE": "relative",
    "STAGE36_SEED_MODE": "relative",
    "STAGE36_L_THR": "-12",
    "STAGE36_MUTATION_AXIS_MODE": "one_axis",
    "STAGE36_MUTATION_AXIS_F_PROB": "0.25",
    "STAGE36_PRINT_STEP": "500",
    "STAGE36_STATUS_EVERY": "20000",
    "JULIA_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "BLIS_NUM_THREADS": "1",
}


@dataclass(frozen=True)
class Case:
    kind: str  # "long" or "initcond"
    sigma_D: float
    rep: int
    seed: int
    ncycles: int
    tail_start: int
    init_f: float  # nan: start at f_opt (default of the simulator)
    init_sigma_f: float
    inv_time: float = 10.0  # mean number of cycles between mutation events
    npheno: int = 201
    max_lineages: int = 50
    sigma_m_phi: float = 0.01  # mutation step sd of f
    sigma_m_sf: float = 0.0025  # mutation step sd of sigma_f
    seed_rel: float = 1e-7  # relative abundance of a new mutant

    @property
    def outdir(self) -> str:
        return f"{self.prefix}_{self.kind}_sigD{slug(self.sigma_D)}" + (
            f"__f0{slug(self.init_f)}__sf0{slug(self.init_sigma_f)}" if self.kind == "initcond" else ""
        ) + (f"_rep{self.rep:02d}" if self.rep > 1 else "")

    prefix: str = "main_R2_evolution"


def slug(x: float) -> str:
    return f"{x:.6g}".replace("-", "m").replace(".", "p")


# ----------------------------------------------------------------------------------------------
# Protocols
# ----------------------------------------------------------------------------------------------
def full_cases() -> list[Case]:
    """Paper protocol (Table of simulation settings of the supplement; seeds as in the original runs).

    long: sigma_D in {0.8,1.1,1.15,1.2,1.25,1.3,1.4,1.6}, 5 replicates, 4e6 cycles, tail = last 20%,
          start f_opt, sigma_f = 0.03; seed = base + 1e4*rep + round(1000*sigma_D), base 20260620 for
          sigma_D = 0.8, 1.6 and 20260528 otherwise.
    initcond (sigma_D = 0.8, 1.4; f0 in {0.5, f_opt, 0.6}): sigma_f0 = 5e-4 (4e6 cycles, seed base
          20260930), 2e-3 (4e6 cycles, base 20260724), 1e-2 and 3e-2 (2e6 cycles, base 20260710).
    Mutation: one-axis, probability 0.25 of a mutation in f (step sd 0.01), otherwise in sigma_f
    (step sd 0.0025); one mutation every 10 cycles on average; NPHENO = 201; at most 50 lineages.
    """
    pref = "main_R2_evolution_full"
    cases: list[Case] = []
    for sd in (0.8, 1.1, 1.15, 1.2, 1.25, 1.3, 1.4, 1.6):
        base = 20260620 if sd in (0.8, 1.6) else 20260528
        for rep in range(1, 6):
            cases.append(Case("long", sd, rep, base + 10_000 * rep + round(1000 * sd), 4_000_000, 3_200_000,
                              float("nan"), 0.03, prefix=pref))
    for sd in (0.8, 1.4):
        for f0 in (0.50, F_OPT, 0.60):
            for sf0, base, nc in ((5e-4, 20260930, 4_000_000), (2e-3, 20260724, 4_000_000),
                                  (1e-2, 20260710, 2_000_000), (3e-2, 20260710, 2_000_000)):
                cases.append(Case("initcond", sd, 1, base + 10_000 + round(1000 * sd), nc, int(0.8 * nc), f0, sf0, prefix=pref))
    return cases


def fast_cases(ncycles: int) -> list[Case]:
    """Reduced protocol: short runs, 1 replicate, 4 sigma_D, 4 initial conditions per phase-space panel.

    long runs (start at f_opt, sigma_f = 0.01 instead of 0.03 of the paper, to shorten the relaxation) at sigma_D = 0.8, 1.2, 1.4, 1.6 (panel C and one
    trajectory of A, B) plus 3 initcond runs at sigma_D = 0.8 and 1.4 (f0 = 0.5, 0.6 at sigma_f0 = 5e-4
    and f0 = 0.6 at 1e-2). Mutations are supplied 10x faster (inv_time = 1), NPHENO = 61, at most 20
    lineages, mutation steps 3x (f) and 2x (sigma_f) larger, new mutants seeded at relative abundance 1e-4
    instead of 1e-7, so that within ncycles the mean allocation relaxes to f_opt and sigma_f relaxes from
    its start value towards a sigma_D-dependent plateau (the plateau scale is set by the larger step). The endpoint variability is NOT converged (paper: 4e6 cycles
    at inv_time = 10; the growth of sigma_f above the threshold from sigma_f0 ~ 5e-4 takes ~2e6 of them).
    """
    kw = dict(ncycles=ncycles, tail_start=int(0.8 * ncycles), inv_time=1.0, npheno=61, max_lineages=20,
              sigma_m_phi=0.03, sigma_m_sf=0.005, seed_rel=1e-4, prefix="main_R2_evolution_fast")
    cases: list[Case] = []
    for sd in (0.8, 1.2, 1.4, 1.6):
        cases.append(Case("long", sd, 1, 20260528 + 10_000 + round(1000 * sd), init_f=float("nan"), init_sigma_f=0.01, **kw))
    for sd in (0.8, 1.4):
        for f0, sf0 in ((0.50, 5e-4), (0.60, 5e-4), (0.60, 1e-2)):
            cases.append(Case("initcond", sd, 1, 20260930 + 10_000 + round(1000 * sd), init_f=f0, init_sigma_f=sf0, **kw))
    return cases


# ----------------------------------------------------------------------------------------------
# Simulation launcher
# ----------------------------------------------------------------------------------------------
def run_case(case: Case, julia: str, force: bool) -> tuple[str, str, float]:
    out = SIMS / case.outdir
    if (out / "sigmaonly_dynamics_summary.csv").exists() and not force:
        return case.outdir, "skipped (exists)", 0.0
    env = os.environ.copy()
    env.update(BASE_ENV)
    env.update({
        "STAGE36_OUTDIR": case.outdir,
        "STAGE36_RANDOM_SEED": str(case.seed),
        "STAGE36_SIGMA_ZETA_VALUES": f"{case.sigma_D:.12g}",  # legacy name: this is the imposed sigma_D
        "STAGE36_NCYCLES": str(case.ncycles),
        "STAGE36_TAIL_START": str(case.tail_start),
        "STAGE36_INV_TIME": f"{case.inv_time:g}",
        "STAGE36_NPHENO": str(case.npheno),
        "STAGE36_MAX_LINEAGES": str(case.max_lineages),
        "STAGE36_SIGMA_M_PHI": f"{case.sigma_m_phi:g}",
        "STAGE36_SIGMA_M_SF": f"{case.sigma_m_sf:g}",
        "STAGE36_SEED_REL": f"{case.seed_rel:g}",
        "STAGE36_INIT_SIGMA_F": f"{case.init_sigma_f:.12g}",
    })
    if case.init_f == case.init_f:  # not NaN
        env["STAGE36_INIT_F"] = f"{case.init_f:.12g}"
    log_dir = ROOT / "data" / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    with (log_dir / f"{case.outdir}.log").open("w") as log:
        rc = subprocess.run([julia, "--project=.", SIM_SCRIPT], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT).returncode
    return case.outdir, "ok" if rc == 0 else f"FAILED rc={rc}", time.perf_counter() - t0


def simulate(cases: list[Case], jobs: int, julia: str, force: bool) -> None:
    n_total = len(cases)
    print(f"{n_total} runs, {jobs} concurrent", flush=True)
    failures = 0
    with cf.ThreadPoolExecutor(max_workers=max(1, jobs)) as pool:
        futs = [pool.submit(run_case, c, julia, force) for c in cases]
        for k, fut in enumerate(cf.as_completed(futs), 1):
            name, status, sec = fut.result()
            failures += status.startswith("FAILED")
            print(f"[{k}/{n_total}] {status:16s} {sec:7.0f}s  {name}", flush=True)
    if failures:
        raise SystemExit(f"{failures} simulation(s) failed (see data/logs/)")


# ----------------------------------------------------------------------------------------------
# Collection: run directories -> light tables read by the figure builder
# ----------------------------------------------------------------------------------------------
def collect(cases: list[Case], tag: str) -> None:
    import build_main_R2_evolution_figure as fig

    traj, ends, rows = [], [], []
    for c in cases:
        path = SIMS / c.outdir / f"trace_sigmazeta_{slug_sim(c.sigma_D)}.csv"
        if not path.exists():
            print(f"missing (skipped): {c.outdir}")
            continue
        tr = pd.read_csv(path, usecols=["cycle", "mean_f_pop", "mean_sigma_f"])
        tid = c.outdir
        if c.kind == "initcond":
            # the cycle-0 row is written before the population is filled: use the initial state
            tr = tr[tr["cycle"].gt(0)]
            tr = pd.concat([pd.DataFrame({"cycle": [0], "mean_f_pop": [c.init_f], "mean_sigma_f": [c.init_sigma_f]}), tr], ignore_index=True)
        else:
            tr = tr[tr["cycle"].gt(0)].copy()
            tail = tr[tr["cycle"].ge(c.tail_start)]
            ends.append({"sigma_D": c.sigma_D, "rep": c.rep, "tail_mean_f": tail["mean_f_pop"].mean(),
                         "tail_mean_sigma_f": tail["mean_sigma_f"].mean()})
        tr["trajectory_id"] = tid
        tr["trajectory_class"] = "initial-condition grid" if c.kind == "initcond" else "long histories"
        tr["sigma_D"] = c.sigma_D
        traj.append(tr)
        rows.append(asdict(c))
    if not traj:
        raise SystemExit("no simulation output found; run without --no-sim")
    SUPPORT.mkdir(parents=True, exist_ok=True)
    traces = fig.reduce_trajectories(pd.concat(traj, ignore_index=True))
    traces.to_csv(SUPPORT / fig.TRAJECTORIES_TABLE.format(tag=tag), index=False)
    pd.DataFrame(ends).sort_values(["sigma_D", "rep"]).to_csv(SUPPORT / fig.ENDPOINTS_TABLE.format(tag=tag), index=False)
    pd.DataFrame(rows).to_csv(SUPPORT / f"main_R2_evolution_{tag}_plan.csv", index=False)
    print(f"tables written to {SUPPORT} (tag={tag})")


def slug_sim(x: float) -> str:
    """Suffix of the simulator's output files: sigma with 3 decimals, '.' -> 'p'."""
    return f"{x:.3f}".replace(".", "p")


# ----------------------------------------------------------------------------------------------
def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--fast", action="store_true", help="reduced protocol (default)")
    mode.add_argument("--full", action="store_true", help="paper protocol (days of CPU; use --shard on a cluster)")
    ap.add_argument("--jobs", type=int, default=None, help="concurrent Julia processes (default 3 fast, 12 full)")
    ap.add_argument("--ncycles", type=int, default=200_000, help="cycles per run in --fast mode")
    ap.add_argument("--shard", default="1/1", help="I/N: run only every N-th case starting at I (cluster use); skips collection/figure unless 1/1")
    ap.add_argument("--julia", default=os.environ.get("JULIA", shutil.which("julia") or "julia"))
    ap.add_argument("--force", action="store_true", help="rerun cases whose output exists")
    ap.add_argument("--no-sim", action="store_true", help="only collect existing runs and draw the figure")
    ap.add_argument("--dry-run", action="store_true", help="list the cases and exit")
    args = ap.parse_args()

    tag = "full" if args.full else "fast"
    cases = full_cases() if args.full else fast_cases(args.ncycles)
    jobs = args.jobs or (12 if args.full else 3)
    i, n = (int(x) for x in args.shard.split("/"))
    sub = cases[i - 1::n]
    if args.dry_run:
        for c in sub:
            print(c.outdir, f"sigma_D={c.sigma_D} ncycles={c.ncycles} f0={c.init_f:.4g} sf0={c.init_sigma_f:g} inv_time={c.inv_time:g} seed={c.seed}")
        print(f"{len(sub)} of {len(cases)} cases")
        return 0

    subprocess.run([sys.executable, str(ROOT / "analysis" / "make_sigmaD_zeta_map.py")], check=True)
    if not args.no_sim:
        simulate(sub, jobs, args.julia, args.force)
    if (i, n) != (1, 1):
        return 0
    collect(cases, tag)
    import build_main_R2_evolution_figure as fig

    print(fig.build_figure(tag))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
