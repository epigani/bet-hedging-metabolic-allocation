#!/usr/bin/env python3
"""Pipeline of supp_R2_randomD_randomC_Dbelow_vs_addC_focused.

Fixed-strategy competition (homogeneous resident vs heterogeneous mutant, same mean f_opt),
M=2, random D (imposed sigma_D = 1.205) with fixed supply (sigma_c = 0) or lognormal random
supply (sigma_c = 4).  Run from the repository root:

    python pipelines/figS_randomC/run.py --fast     # default, a few minutes on 3 cores
    python pipelines/figS_randomC/run.py --full     # paper-scale protocol (cluster)
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIM = ROOT / "sim" / "supp_R2_randomD_randomC_competition.jl"
COLLECT = ROOT / "analysis" / "collect_supp_R2_randomD_randomC_competition.py"
BUILDER = ROOT / "analysis" / "build_supp_R2_randomD_randomC_Dbelow_addC_figures.py"
SIMS = ROOT / "data" / "sims"

# Parameters common to all runs (metadata.csv of the archived runs).
COMMON = {
    "SUPP_RC_MODE": "full",
    "SUPP_RC_PHENO_DIST": "beta",
    "SUPP_RC_LOGD_MEAN": "1.9459101490553132",  # log 7
    "SUPP_RC_C0_REF": "1.0e12",
    "SUPP_RC_SIGMA_F_VALUES": "0.004,0.0075",
    "SUPP_RC_STOP_LOGRATIO": "6.0",
    "SUPP_RC_SAVE_TRACE": "1",
    "SUPP_RC_RESUME": "1",
}

# Fast: both environments in one run (sigma_c = 0 and 4), reduced horizon / replicates / quadrature.
FAST = {
    **COMMON,
    "SUPP_RC_ENV_PAIRS": "1.205:0.0;1.205:4.0",
    "SUPP_RC_BASE_SEED": "20260516",
    "SUPP_RC_REPS": "12",
    "SUPP_RC_NPHENO": "101",
    "SUPP_RC_NCYCLES_MAX": "150000",
    "SUPP_RC_MIN_CYCLES": "20000",
    "SUPP_RC_STOP_WINDOW": "5000",
    "SUPP_RC_STOP_CHECK_EVERY": "50",
    "SUPP_RC_TAIL_WINDOW": "20000",
    "SUPP_RC_TRACE_STEP": "500",
    "SUPP_RC_INITIAL_BIOMASS_BURNIN": "5000",
    "SUPP_RC_CALIBRATION_BURNIN": "5000",
}

# Full: protocol of the archived runs (supp_R2_randomD_randomC_matched_sigmaeff_v02 for sigma_c = 0,
# supp_R2_randomD_randomC_Dbelow_addC_v01 for sigma_c = 4): 50 histories, N_pheno = 201, up to 1e6 cycles.
FULL_COMMON = {
    **COMMON,
    "SUPP_RC_REPS": "50",
    "SUPP_RC_NPHENO": "201",
    "SUPP_RC_NCYCLES_MAX": "1000000",
    "SUPP_RC_MIN_CYCLES": "50000",
    "SUPP_RC_STOP_WINDOW": "10000",
    "SUPP_RC_TAIL_WINDOW": "50000",
    "SUPP_RC_TRACE_STEP": "1000",
    "SUPP_RC_INITIAL_BIOMASS_BURNIN": "20000",
    "SUPP_RC_CALIBRATION_BURNIN": "20000",
}
FULL_RUNS = {
    "supp_R2_randomD_randomC_Donly_v01": {
        **FULL_COMMON, "SUPP_RC_ENV_PAIRS": "1.205:0.0", "SUPP_RC_BASE_SEED": "20260514",
        "SUPP_RC_STOP_CHECK_EVERY": "500",
    },
    "supp_R2_randomD_randomC_Dbelow_addC_v01": {
        **FULL_COMMON, "SUPP_RC_ENV_PAIRS": "1.205:4.0", "SUPP_RC_BASE_SEED": "20260516",
        "SUPP_RC_STOP_CHECK_EVERY": "50",
    },
}


def launch(outname: str, params: dict[str, str], shards: int, jobs: int, julia: str) -> None:
    """Run `shards` independent grid shards of the Julia simulator, at most `jobs` at a time."""
    pending = list(range(1, shards + 1))
    running: list[subprocess.Popen] = []
    while pending or running:
        while pending and len(running) < jobs:
            k = pending.pop(0)
            env = os.environ.copy()
            env.update(params)
            env["JULIA_NUM_THREADS"] = "1"
            env["SUPP_RC_SHARD_COUNT"] = str(shards)
            env["SUPP_RC_SHARD_INDEX"] = str(k)
            suffix = f"_shard{k:02d}of{shards:02d}" if shards > 1 else ""
            env["SUPP_RC_OUTDIR"] = f"{outname}{suffix}"
            print(f"[launch] {outname} shard {k}/{shards}", flush=True)
            running.append(subprocess.Popen([julia, f"--project={ROOT}", str(SIM)], cwd=ROOT, env=env))
        for proc in list(running):
            if proc.poll() is not None:
                if proc.returncode != 0:
                    for other in running:
                        other.terminate()
                    raise SystemExit(f"Julia shard failed (exit {proc.returncode})")
                running.remove(proc)
        time.sleep(1.0)
    # collect shards into one notebook-style directory
    subprocess.run(
        [sys.executable, str(COLLECT),
         "--input-glob", str(SIMS / f"{outname}_shard*of*"),
         "--outdir", str(SIMS / f"{outname}_combined"),
         "--require-complete"],
        check=True, cwd=ROOT,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--fast", action="store_true", help="reduced protocol (default)")
    mode.add_argument("--full", action="store_true", help="paper-scale protocol")
    ap.add_argument("--jobs", type=int, default=None, help="concurrent Julia processes (fast: 3, full: 10)")
    ap.add_argument("--shards", type=int, default=None, help="grid shards (fast: 3, full: 10 per environment)")
    ap.add_argument("--julia", default="julia")
    ap.add_argument("--skip-sim", action="store_true", help="only rebuild the figure from existing data")
    args = ap.parse_args()

    if args.full:
        shards = args.shards or 10
        jobs = args.jobs or 10
        if not args.skip_sim:
            for name, params in FULL_RUNS.items():
                launch(name, params, shards, jobs, args.julia)
        cmd = [sys.executable, str(BUILDER),
               "--d-only-dir", str(SIMS / "supp_R2_randomD_randomC_Donly_v01_combined"),
               "--add-c-dir", str(SIMS / "supp_R2_randomD_randomC_Dbelow_addC_v01_combined")]
    else:
        shards = args.shards or 3
        jobs = args.jobs or 3
        name = "supp_R2_randomD_randomC_Dbelow_addC_fast"
        if not args.skip_sim:
            launch(name, FAST, shards, jobs, args.julia)
        cmd = [sys.executable, str(BUILDER), "--sims-dir", str(SIMS / f"{name}_combined")]
    subprocess.run(cmd, check=True, cwd=ROOT)
    print("figure: figures/supp_R2_randomD_randomC_Dbelow_vs_addC_focused.{pdf,png}")


if __name__ == "__main__":
    main()
