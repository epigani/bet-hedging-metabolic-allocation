#!/usr/bin/env python3
"""Pipeline of supplementary figure supp_manyR_regime_gneo (winners of the four-genotype competition H, F, Q, B in the plane
(lambda_opt tau_0 / r_opt, sigma_zeta), gluconeogenic lag, M = 5, symmetric and circulant asymmetric transitions).

  sim/supp_manyR_sigmaD_zeta_map.jl            map (deltabar, sigma_D) -> sigma_zeta (resident biomass), used to impose sigma_zeta
  analysis/build_supp_manyR_regime_gneo_plan.py   Sobol points of the plane -> plan CSV per panel and batch
  sim/supp_manyR_regime_competition_gneo.jl    fixed-strategy competition at the points of a plan (one process per shard)
  collect shards -> data/sims/<prefix>_<tag>_v01_b001_combined
  analysis/plot_supp_manyR_regime_gneo.py      figure -> figures/supp_manyR_regime_gneo.{pdf,png}

Run from the repository root:  python pipelines/figS_gneo/run.py [--fast | --full] [--jobs N] [--plot-only]
"""
from __future__ import annotations

import argparse
import glob
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SIMS, SUP = ROOT / "data/sims", ROOT / "data/supporting"
JULIA = os.environ.get("JULIA", "julia")
SIM = "sim/supp_manyR_regime_competition_gneo.jl"
MAPSIM = "sim/supp_manyR_sigmaD_zeta_map.jl"

# transition probabilities pi_k of the switch b -> b + k (k = 1..4) of the four panels ("" = symmetric)
PANELS = {"sym": "", "circ": "0.5,0.25,0.15,0.1", "circ2": "0.7,0.15,0.1,0.05", "circ4": "0.8,0.1,0.06,0.04"}

# paper protocol (supplement Table of simulation settings): 2 batches x 1024 Sobol points per panel, 4 shards per batch, sigma_f = 0.02, sigma_q = 0.05,
# NPHENO = 101, up to 40000 cycles, dominance = max fraction > 0.999 held for 300 consecutive cycles after >= 1000 cycles, log D capped at 600, 10^6 steps per cell of the map
PROTOCOLS = {
    "full": dict(prefix="supp_manyR_regime_gneo_final", batches=((1, 0, 1024), (2, 1024, 1024)), shards=4, ncycles=40000, npheno=101, map_n=1_000_000,
                 hold=300, min_cycles=1000, stop_frac=0.999),
    # fast: first 128 Sobol points of each panel (a prefix of the paper points), at most 8000 cycles; everything else as in the paper
    "fast": dict(prefix="supp_manyR_regime_gneo_fast", batches=((1, 0, 128),), shards=3, ncycles=8000, npheno=101, map_n=200_000,
                 hold=300, min_cycles=1000, stop_frac=0.999),
}


def run(cmd, env=None, log=None):
    e = os.environ.copy(); e.update(env or {}); e["JULIA_NUM_THREADS"] = "1"
    if log is None:
        subprocess.run(cmd, cwd=ROOT, env=e, check=True)
    else:
        with open(log, "ab") as fh:
            subprocess.run(cmd, cwd=ROOT, env=e, check=True, stdout=fh, stderr=subprocess.STDOUT)


def collect(prefix, tag, batch, shards):
    name = f"{prefix}_{tag}_v01_b{batch:03d}"
    sh = sorted(glob.glob(str(SIMS / f"{name}_shard*of{shards:02d}")))
    out = SIMS / f"{name}_combined"; out.mkdir(exist_ok=True)
    for n in ("runs.csv", "traces.csv", "manifest.csv"):
        fr = [pd.read_csv(Path(s) / n) for s in sh if (Path(s) / n).exists()]
        if fr:
            pd.concat(fr, ignore_index=True).to_csv(out / n, index=False)
    meta = pd.read_csv(Path(sh[0]) / "metadata.csv"); meta.loc[len(meta)] = ["collected_from", ",".join(Path(s).name for s in sh)]
    meta.to_csv(out / "metadata.csv", index=False)
    r = pd.read_csv(out / "runs.csv")
    print(out.name, len(r), "runs;", r.stopping_reason.value_counts().to_dict(), flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fast", action="store_true", help="default: 4 panels x 128 points, <= 8000 cycles, 3 concurrent processes")
    g.add_argument("--full", action="store_true", help="paper protocol: 4 panels x 2048 points, <= 40000 cycles (CPU-days); processes = --jobs")
    ap.add_argument("--jobs", type=int, default=None, help="concurrent Julia processes (default 3 in fast mode, 8 in full mode)")
    ap.add_argument("--plot-only", action="store_true", help="skip the simulations, rebuild the figure from existing data")
    a = ap.parse_args()
    mode = "full" if a.full else "fast"; P = PROTOCOLS[mode]; jobs = a.jobs or (8 if a.full else 3)
    prefix = P["prefix"]
    if not a.plot_only:
        SUP.mkdir(parents=True, exist_ok=True); SIMS.mkdir(parents=True, exist_ok=True)
        map_csv = SUP / f"supp_manyR_gneo_sigmaD_to_sigma_zeta_map_{mode}.csv"
        if not map_csv.exists():
            run([JULIA, "--project=.", MAPSIM], env=dict(MAP_N=str(P["map_n"]), MAP_OUT=str(map_csv), FQRC_LOGD_MAX="600"))
        tasks = []
        for tag, pi in PANELS.items():
            for b, start, n in P["batches"]:
                plan = SUP / f"{prefix}_{tag}_b{start}_plan.csv"
                cmd = [sys.executable, "analysis/build_supp_manyR_regime_gneo_plan.py", "--out", str(plan), "--tag", tag, "--start", str(start), "--n", str(n),
                       "--ncycles", str(P["ncycles"]), "--npheno", str(P["npheno"]), "--sf", "0.02", "--sq", "0.05", "--map", str(map_csv)]
                if pi:
                    cmd += ["--pi", pi]
                run(cmd)
                for i in range(1, P["shards"] + 1):
                    done = SIMS / f"{prefix}_{tag}_v01_b{b:03d}_combined" / "runs.csv"
                    if done.exists():
                        continue
                    env = dict(FQRC_PLAN=str(plan), FQRC_OUTDIR=f"{prefix}_{tag}_v01_b{b:03d}", FQRC_SHARD=f"{i}/{P['shards']}", FQRC_HOLD=str(P["hold"]),
                               FQRC_MIN_CYCLES=str(P["min_cycles"]), FQRC_STOP_FRAC=str(P["stop_frac"]), FQRC_LOGD_MAX="600", FQRC_TRACE_EVERY="100")
                    tasks.append(([JULIA, "--project=.", SIM], env))
        print(f"{len(tasks)} simulation shards, {jobs} concurrent", flush=True)
        with ThreadPoolExecutor(jobs) as ex:
            list(ex.map(lambda t: run(t[0], env=t[1]), tasks))
        for tag in PANELS:
            for b, _, _ in P["batches"]:
                if not (SIMS / f"{prefix}_{tag}_v01_b{b:03d}_combined" / "runs.csv").exists():
                    collect(prefix, tag, b, P["shards"])
    run([sys.executable, "analysis/plot_supp_manyR_regime_gneo.py", "--prefix", prefix, "--out", "supp_manyR_regime_gneo"])
    for ext in ("pdf", "png"):
        assert (ROOT / f"figures/supp_manyR_regime_gneo.{ext}").exists()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
