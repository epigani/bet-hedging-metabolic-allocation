#!/usr/bin/env python3
"""Pipeline of supplementary Fig. S5 (evolved variability vs. supply of mutations; clonal-interference regimes).

    python pipelines/figS_ci/run.py             # --fast (default): short runs, 1 replicate, 2 initial conditions; ~10 min on 3 processes
    python pipelines/figS_ci/run.py --full      # paper-scale protocol (CPU-weeks; use --jobs to parallelise)
    python pipelines/figS_ci/run.py --skip-sim  # only collect tables and build the figure from existing data/sims outputs

Run from the repository root. Completed simulations are skipped when the script is restarted.
Steps: launch_ci_regimes.py (Julia runs of sim/simulate_evolution.jl) -> analysis/collect_supp_ci_regimes.py
(light tables in data/supporting) -> analysis/build_supp_ci_regimes_figure.py (figures/supp_R2_ci_regimes.{pdf,png}).
"""
import argparse
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
PY = sys.executable


def call(*args):
    print("+", " ".join(str(a) for a in args), flush=True)
    subprocess.run([str(a) for a in args], cwd=ROOT, check=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--fast", action="store_true", help="reduced protocol (default)")
    g.add_argument("--full", action="store_true", help="paper-scale protocol")
    ap.add_argument("--jobs", type=int, default=3, help="concurrent single-thread Julia processes")
    ap.add_argument("--skip-sim", action="store_true")
    a = ap.parse_args()
    launcher = HERE / "launch_ci_regimes.py"
    if a.full:
        prefix = "supp_R2_randomD_fixedC_ci_regimes_v01"
        if not a.skip_sim:
            # sets used by the figure: main (A-E), initcond (E; the 8M-cycle rare runs are replaced by the 30M-cycle ones)
            call(PY, launcher, "--set", "main", "--jobs", a.jobs)
            call(PY, launcher, "--set", "initcond", "--only", "^inv(10|1000)_", "--jobs", a.jobs)
            call(PY, launcher, "--set", "initcond_rare_long", "--jobs", a.jobs)
    else:
        prefix = "supp_R2_ci_regimes_fast"
        if not a.skip_sim:
            call(PY, launcher, "--set", "fast", "--jobs", a.jobs)
    call(PY, ROOT / "analysis" / "collect_supp_ci_regimes.py", "--prefix", prefix)
    call(PY, ROOT / "analysis" / "build_supp_ci_regimes_figure.py")


if __name__ == "__main__":
    main()
