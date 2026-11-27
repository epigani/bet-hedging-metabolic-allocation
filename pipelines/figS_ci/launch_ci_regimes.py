#!/usr/bin/env python3
"""Launch the clonal-interference regime runs (supplementary Fig. S5).

Model: M=2, random dilution (sigma_D = 1.5, logD mean = log 7), fixed supply c, carbon-source lag,
one-axis mutations in (f, sigma_f) (an f-mutation with probability 0.25, otherwise a sigma_f-mutation),
start at sigma_f = 0.03.  A new mutant is introduced on average every `inv_time` cycles
(inv_time = 10: strong interference, 1000: weak, 40000: rare mutations).

Simulator: sim/simulate_evolution.jl, configured through STAGE36_* variables.
Each run is one single-thread Julia process writing data/sims/<prefix>_<name>/ ; a pool of
`--jobs` processes is used.  Runs whose output already contains the summary table are skipped
(use --force to redo them).

Protocol sets (names as in the paper-scale campaign):
  fast               reduced version used by `run.py --fast` (prefix supp_R2_ci_regimes_fast)
  main               3 replicates per regime, 1.5M/3M/4M cycles                        (Fig. S5 A-E)
  initcond           1 run per regime from (f0, sigma_f0) in {0.5,0.6}x{0.03,0.004}   (Fig. S5 E)
  initcond_rare_long rare-mutation initcond runs repeated with 30M cycles           (Fig. S5 E)
  extra              strictly successional protocol (3 runs) + lineage cap 200       (control)
  succ_long          successional protocol, 20M cycles, 3 runs                        (control)
  kfixed             at most K=3 or 10 undecided mutants at a time, 6M cycles         (control)
  kfixed_long        K=3, 20M cycles                                                  (control)
The figure uses main + initcond (regimes inv10, inv1000) + initcond_rare_long.

usage: launch_ci_regimes.py --set {fast,main,...} [--jobs N] [--only REGEX] [--dry] [--force]
"""
import argparse
import csv
import os
import re
import subprocess
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIGMA_D = 1.5
FULL_PREFIX = "supp_R2_randomD_fixedC_ci_regimes_v01"
FAST_PREFIX = "supp_R2_ci_regimes_fast"
IC_GRID = ((0.5, 0.03), (0.6, 0.03), (0.5, 0.004), (0.6, 0.004))
# rough throughput (cycles/s) per regime, only used to order the jobs (longest first)
SPEED = {10: 280.0, 1000: 600.0, 40000: 5000.0}


def case(name, inv, ncycles, cap=50, succ=0, rep=1, init=None, seed=0):
    return dict(name=name, inv=inv, ncycles=ncycles, cap=cap, succ=succ, rep=rep, init=init or {}, seed=seed)


def seed_full(name, inv, cap, succ, rep, setname):
    """Seeds of the paper-scale campaign (kept so that the runs can be reproduced)."""
    s = 20261200 + 10 * (inv // 10 % 1000) + rep
    s += {"extra": 500, "succ_long": 700, "kfixed": 900}.get(setname, 0)
    if setname in ("kfixed", "kfixed_long"):
        s += 100 * succ
    if cap == 200:
        s += 50
    if setname in ("initcond", "initcond_rare_long"):
        s += 2000 + 7 * len(name)
    elif setname == "kfixed_long":
        s += 4000
    return s


def cases(setname):
    out = []
    if setname == "fast":
        # reduced: one replicate per regime, two initial conditions, short runs; NPHENO=51 (quadrature of the phenotype distribution)
        nc_main = {10: 60_000, 1000: 180_000, 40000: 2_000_000}
        nc_init = {10: 40_000, 1000: 120_000, 40000: 1_500_000}
        for i, inv in enumerate((10, 1000, 40000)):
            out.append(case(f"inv{inv}_rep1", inv, nc_main[inv], seed=20271100 + 10 * i + 1))
            for j, (f0, sf0) in enumerate(((0.5, 0.03), (0.6, 0.004))):
                out.append(case(f"inv{inv}_f{f0}_sf{sf0}", inv, nc_init[inv], init=dict(STAGE36_INIT_F=str(f0), STAGE36_INIT_SIGMA_F=str(sf0)),
                                seed=20271100 + 10 * i + 2 + j))
        return out
    if setname == "main":
        for inv, nc in {10: 1_500_000, 1000: 3_000_000, 40000: 4_000_000}.items():
            for k in (1, 2, 3):
                out.append(case(f"inv{inv}_rep{k}", inv, nc, rep=k))
    elif setname == "initcond":
        for rg, inv, nc in (("inv10", 10, 2_000_000), ("inv1000", 1000, 4_000_000), ("inv40000", 40000, 8_000_000)):
            for f0, sf0 in IC_GRID:
                out.append(case(f"{rg}_f{f0}_sf{sf0}", inv, nc, init=dict(STAGE36_INIT_F=str(f0), STAGE36_INIT_SIGMA_F=str(sf0))))
    elif setname == "initcond_rare_long":
        for f0, sf0 in IC_GRID:
            out.append(case(f"inv40000_f{f0}_sf{sf0}_L30M", 40000, 30_000_000, init=dict(STAGE36_INIT_F=str(f0), STAGE36_INIT_SIGMA_F=str(sf0))))
    elif setname == "kfixed_long":
        out = [case(f"K3long_rep{k}", 10, 20_000_000, succ=3, rep=k) for k in (1, 2, 3)]
    elif setname == "kfixed":
        out = [case(f"K{K}_rep{k}", 10, 6_000_000, succ=K, rep=k) for K in (3, 10) for k in (1, 2, 3)]
    elif setname == "succ_long":
        out = [case(f"successional20M_rep{k}", 10, 20_000_000, succ=1, rep=k) for k in (1, 2, 3)]
    elif setname == "extra":
        out = [case(f"successional_rep{k}", 10, 3_000_000, succ=1, rep=k) for k in (1, 2, 3)] + [case("inv10_cap200_rep1", 10, 1_500_000, cap=200)]
    for c in out:
        c["seed"] = seed_full(c["name"], c["inv"], c["cap"], c["succ"], c["rep"], setname)
    return out


def sim_env(c, outdir, nphen):
    nc = c["ncycles"]
    env = dict(os.environ, JULIA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1",
               STAGE36_OUTDIR=outdir, STAGE36_R="2", STAGE36_SIGMA_ZETA_VALUES=str(SIGMA_D), STAGE36_LOGD_MEAN="1.9459101490553132",
               STAGE36_NCYCLES=str(nc), STAGE36_PRINT_STEP="500", STAGE36_STATUS_EVERY=str(max(nc // 10, 1000)),
               STAGE36_INV_TIME=str(c["inv"]), STAGE36_NPHENO=str(nphen), STAGE36_SIGMA_M_PHI="0.01", STAGE36_SIGMA_M_SF="0.0025",
               STAGE36_MUTATION_AXIS_MODE="one_axis", STAGE36_MUTATION_AXIS_F_PROB="0.25", STAGE36_INIT_SIGMA_F="0.03",
               STAGE36_TAIL_START=str(int(0.8 * nc)), STAGE36_EXTINCTION_MODE="relative", STAGE36_L_THR="-12", STAGE36_MAX_LINEAGES=str(c["cap"]),
               STAGE36_SEED_MODE="relative", STAGE36_SEED_REL="1e-7", STAGE36_SUCCESSIONAL="1" if c["succ"] > 0 else "0",
               STAGE36_SUCC_K=str(max(c["succ"], 1)), STAGE36_RANDOM_SEED=str(c["seed"]))
    env.update(c["init"])
    return env


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--set", default="fast", choices=["fast", "main", "extra", "succ_long", "kfixed", "kfixed_long", "initcond", "initcond_rare_long"])
    ap.add_argument("--jobs", type=int, default=3, help="concurrent single-thread Julia processes")
    ap.add_argument("--only", default="", help="regex on the run name")
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    fast = a.set == "fast"
    prefix, nphen = (FAST_PREFIX, 51) if fast else (FULL_PREFIX, 201)
    cs = [c for c in cases(a.set) if re.search(a.only, c["name"])]
    cs.sort(key=lambda c: -c["ncycles"] / SPEED[c["inv"]])
    logdir = ROOT / "data" / "logs"
    logdir.mkdir(parents=True, exist_ok=True)
    pending, rows = [], []
    for c in cs:
        out = f"{prefix}_{c['name']}"
        done = (ROOT / "data" / "sims" / out / "sigmaonly_dynamics_summary.csv").exists()
        rows.append(dict(outdir=out, inv_time=c["inv"], ncycles=c["ncycles"], max_lineages=c["cap"], successional=c["succ"], sigma_D=SIGMA_D,
                         replicate=c["rep"], random_seed=c["seed"], npheno=nphen, **c["init"]))
        if done and not a.force:
            print("skip (done)", out)
            continue
        pending.append((c, out))
        print("queued", out, c["ncycles"])
    if a.dry or not pending:
        return
    ROOT.joinpath("data", "supporting").mkdir(parents=True, exist_ok=True)
    keys = sorted({k for r in rows for k in r}, key=lambda k: (k not in rows[0], k))
    with open(ROOT / "data" / "supporting" / f"{prefix}_launch_{a.set}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows({k: r.get(k, "") for k in keys} for r in rows)
    running = []
    t0 = time.time()
    while pending or running:
        alive = []
        for p, o, h in running:
            if p.poll() is None:
                alive.append((p, o, h))
                continue
            h.close()
            print(f"[{time.time() - t0:6.0f}s] finished {o} (exit code {p.returncode})", flush=True)
        running = alive
        while pending and len(running) < a.jobs:
            c, out = pending.pop(0)
            h = open(logdir / f"{out}.log", "w")
            p = subprocess.Popen(["julia", f"--project={ROOT}", str(ROOT / "sim" / "simulate_evolution.jl")],
                                 cwd=ROOT, env=sim_env(c, out, nphen), stdout=h, stderr=subprocess.STDOUT)
            running.append((p, out, h))
            print(f"[{time.time() - t0:6.0f}s] started {out}", flush=True)
        time.sleep(2)
    print(f"[{time.time() - t0:6.0f}s] all runs finished ({datetime.now().isoformat(timespec='seconds')})")


if __name__ == "__main__":
    main()
