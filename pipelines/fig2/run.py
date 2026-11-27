#!/usr/bin/env python3
"""Pipeline of main Fig. 2 (two-resource invasibility): simulations -> tables -> figures/main_R2_invasibility.{pdf,png}.

    python pipelines/fig2/run.py            # --fast (default): reduced grids, ~10 min on 3 processes
    python pipelines/fig2/run.py --full     # paper-scale protocol (CPU-days; sharded over --jobs processes)
    python pipelines/fig2/run.py --skip-sim  # only rebuild tables and figure from existing data/sims outputs

Run from the repository root. Simulations are resumable (completed runs are skipped on restart).
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SIMS = ROOT / "data" / "sims"
SUPPORTING = ROOT / "data" / "supporting"
LOGS = ROOT / "data" / "logs" / "fig2"
COMP_SCRIPT = "sim/supp_R2_randomD_fixedC_competition.jl"
INV_SCRIPT = "sim/supp_R2_randomD_fixedC_invasibility.jl"
PYTHON = sys.executable

LOGD_MEAN_COMP = "3.0"  # mean log dilution factor of panels A, B (D = e^3)
LOGD_MEAN_INV = "1.9459101490553132"  # panel C (D = 7)
INV_SIGMA_D = "1.5"
INV_SIGMA_F_FULL = [  # 20 log-spaced values in [4e-3, 1.5e-2]
    "0.004", "0.0042881717", "0.0045971041", "0.0049282929", "0.0052833415", "0.0056639688", "0.0060720176",
    "0.0065094635", "0.0069784242", "0.0074811703", "0.0080201356", "0.0085979296", "0.0092173495", "0.0098813942",
    "0.0105932787", "0.0113564494", "0.0121746012", "0.013051695", "0.0139919771", "0.015",
]


def frange(start: float, stop: float, step: float) -> list[str]:
    n = int(round((stop - start) / step))
    return [f"{start + i * step:.6g}" for i in range(n + 1)]


# --------------------------------------------------------------------------------------------------------------
# protocols. Each competition block is one simulator call (sharded); values copied from the metadata of the
# production runs unless marked "fast".
# --------------------------------------------------------------------------------------------------------------
def protocol(full: bool) -> dict:
    if full:
        base = dict(NPHENO="201", NCYCLES_MAX="20000", MIN_CYCLES="3000", STOP_LOGRATIO="6.0", STOP_WINDOW="750",
                    STOP_CHECK_EVERY="50", TAIL_WINDOW="2500", TRACE_STEP="100", LOGD_MEAN=LOGD_MEAN_COMP)
        comp = [
            # broad grid: 14 sigma_f x 41 sigma_D x 100 histories
            dict(name="supp_R2_randomD_fixedC_competition_v04_transition", shards=10, trace=False,
                 SIGMA_ZETA_VALUES=",".join(frange(0.0, 2.0, 0.05)),
                 SIGMA_F_VALUES="0.0010467717,0.0016742579,0.0026778902,0.0042831487,0.0068506779,0.0109573098,0.0175256581,"
                                "0.0280313961,0.0448347881,0.0717109566,0.114698017,0.1834536275,0.2934247192,0.4693178707",
                 REPS="100", BASE_SEED="20260507", **base),
            # low-variability refinement: 4 sigma_f x 41 sigma_D x 150 histories
            dict(name="supp_R2_randomD_fixedC_competition_v05_low_sigmaf", shards=10, trace=False,
                 SIGMA_ZETA_VALUES=",".join(frange(0.0, 2.0, 0.05)),
                 SIGMA_F_VALUES="0.0005,0.000654,0.000833,0.0010467717",
                 REPS="150", BASE_SEED="20260609", **base),
            # transition-band refinement at very low variability: 7 sigma_f x 11 sigma_D x 200 histories, longer runs
            dict(name="supp_R2_randomD_fixedC_competition_v07_midlow_sigmaf_transition", shards=10, trace=False,
                 SIGMA_ZETA_VALUES=",".join(frange(1.0, 1.25, 0.025)),
                 SIGMA_F_VALUES="0.00005,0.000075,0.0001,0.00015,0.0002,0.0003,0.0005",
                 REPS="200", BASE_SEED="20260612",
                 **{**base, "NCYCLES_MAX": "60000", "MIN_CYCLES": "10000", "STOP_WINDOW": "1500", "TAIL_WINDOW": "7500"}),
            # trajectories of the three representative cases of panel A (50 histories, traces every 100 cycles)
            dict(name="supp_R2_randomD_fixedC_competition_traces", shards=4, trace=True,
                 SIGMA_ZETA_VALUES="1.1,1.5", SIGMA_F_VALUES="0.0280313961,0.4693178707",
                 REPS="50", BASE_SEED="20260507", **base),
        ]
        comp_pool = [c["name"] for c in comp[:3]]
        superseding = comp[2]["name"]
        trace_dir = comp[3]["name"] + "_combined"
        comp_combined_pool = [n + "_combined" for n in comp_pool]
        inv = dict(name="supp_R2_randomD_fixedC_invasibility_v04_focus_mid_pilot", shards=11, SIGMA_ZETA_VALUES=INV_SIGMA_D,
                   SIGMA_F_VALUES=",".join(INV_SIGMA_F_FULL), REPS="10", NPHENO="101", NCYCLES_MAX="20000",
                   MIN_CYCLES="3000", STOP_DELTA_LOGRATIO="6.0", STOP_WINDOW="750", STOP_CHECK_EVERY="50",
                   TAIL_WINDOW="2500", WEAK_WIN_DELTA="1.0", INITIAL_MUTANT_FRACTION="1e-7", LOGD_MEAN=LOGD_MEAN_INV,
                   BASE_SEED="20260513")
        inv_extend = dict(name="supp_R2_randomD_fixedC_invasibility_v05_focus_mid_ambiguous_reps40", shards=11,
                          REP_START="11", REP_END="40", REPS="40")
        return dict(comp=comp, comp_pool=comp_combined_pool, superseding=superseding + "_combined", trace_dir=trace_dir,
                    inv=inv, inv_extend=inv_extend, inv_combined="supp_R2_randomD_fixedC_invasibility_v06_mixed_reps_combined",
                    noise_map=["--noise-map-grid", "141", "--noise-map-mc", "120000", "--noise-map-burn", "6000"])
    # --fast: one competition grid (12 sigma_f x 12 sigma_D x 20 histories, traces on), 10 x 10 invasibility pairs x 8 histories
    comp = [
        dict(name="supp_R2_randomD_fixedC_competition_fast", shards=3, trace=True,
             SIGMA_ZETA_VALUES="0.0,0.4,0.8,1.0,1.1,1.15,1.2,1.25,1.3,1.5,1.75,2.0",
             SIGMA_F_VALUES="0.0004091770,0.0010467717,0.0026778902,0.0068506779,0.0175256581,0.0280313961,0.0448347881,"
                            "0.0717109566,0.114698017,0.1834536275,0.2934247192,0.4693178707",
             REPS="20", NPHENO="51", NCYCLES_MAX="10000", MIN_CYCLES="2000", STOP_LOGRATIO="6.0", STOP_WINDOW="500",
             STOP_CHECK_EVERY="50", TAIL_WINDOW="2500", TRACE_STEP="100", LOGD_MEAN=LOGD_MEAN_COMP, BASE_SEED="20260507"),
    ]
    inv = dict(name="supp_R2_randomD_fixedC_invasibility_fast", shards=3, SIGMA_ZETA_VALUES=INV_SIGMA_D,
               SIGMA_F_VALUES=",".join(INV_SIGMA_F_FULL[::2]), REPS="8", NPHENO="51", NCYCLES_MAX="10000", MIN_CYCLES="1500",
               STOP_DELTA_LOGRATIO="6.0", STOP_WINDOW="400", STOP_CHECK_EVERY="50", TAIL_WINDOW="2500", WEAK_WIN_DELTA="1.0",
               INITIAL_MUTANT_FRACTION="1e-7", LOGD_MEAN=LOGD_MEAN_INV, BASE_SEED="20260513")
    name = comp[0]["name"] + "_combined"
    return dict(comp=comp, comp_pool=[name], superseding=None, trace_dir=name, inv=inv, inv_extend=None,
                inv_combined=inv["name"] + "_combined", noise_map=["--noise-map-grid", "61", "--noise-map-mc", "60000", "--noise-map-burn", "3000"])


# --------------------------------------------------------------------------------------------------------------
def run_pool(commands: list[tuple[list[str], dict, Path]], jobs: int) -> None:
    """Run (cmd, env, logfile) with at most `jobs` concurrent processes; stop on the first failure."""
    pending = list(commands)
    running: list[tuple[subprocess.Popen, Path]] = []
    LOGS.mkdir(parents=True, exist_ok=True)
    while pending or running:
        while pending and len(running) < jobs:
            cmd, env, log = pending.pop(0)
            fh = log.open("ab")
            running.append((subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT), log))
        time.sleep(1.0)
        still = []
        for proc, log in running:
            code = proc.poll()
            if code is None:
                still.append((proc, log))
            elif code != 0:
                for p, _ in still + running:
                    p.terminate()
                raise SystemExit(f"simulation failed (exit {code}); see {log}")
        running = still


def julia_env(prefix: str, block: dict, shard: int, shards: int, trace: bool | None) -> dict:
    env = os.environ.copy()
    env["JULIA_NUM_THREADS"] = "1"
    env[f"{prefix}_MODE"] = "full"
    env[f"{prefix}_RESUME"] = "1"
    env[f"{prefix}_SHARD_COUNT"] = str(shards)
    env[f"{prefix}_SHARD_INDEX"] = str(shard)
    env[f"{prefix}_OUTDIR"] = f"{block['name']}_shard{shard:02d}of{shards:02d}"
    if trace is not None:
        env[f"{prefix}_SAVE_TRACE"] = "1" if trace else "0"
    skip = {"name", "shards", "trace"}
    for key, value in block.items():
        if key not in skip:
            env[f"{prefix}_{key}"] = value
    return env


def simulate(prefix: str, script: str, block: dict, jobs: int, trace: bool | None) -> None:
    shards = block["shards"]
    cmds = []
    for s in range(1, shards + 1):
        env = julia_env(prefix, block, s, shards, trace)
        cmds.append((["julia", "--project=.", script], env, LOGS / f"{block['name']}_shard{s:02d}.log"))
    print(f"[sim] {block['name']}: {shards} shards, {jobs} concurrent", flush=True)
    run_pool(cmds, jobs)


def collect_comp(name: str) -> None:
    subprocess.run([PYTHON, "analysis/collect_supp_R2_randomD_fixedC_competition.py", "--input-glob",
                    str(SIMS / f"{name}_shard*of*"), "--outdir", str(SIMS / f"{name}_combined")], cwd=ROOT, check=True)


def collect_inv(prefix: str, combined: str, sources: list[str] | None = None) -> None:
    cmd = [PYTHON, "analysis/collect_supp_R2_randomD_fixedC_invasibility.py", "--combined", combined]
    cmd += ["--source-dirs", *sources] if sources else ["--prefix", prefix + "_shard"]
    subprocess.run(cmd, cwd=ROOT, check=True)


def write_ambiguous_pairs(combined: str) -> Path:
    """Pairs whose outcome is not unanimous in the 10-history pilot receive extra histories (11-40)."""
    import pandas as pd

    agg = pd.read_csv(SIMS / combined / "invasibility_aggregated.csv")
    sel = agg[(agg["mutant_win_prob"] < 1.0) & (agg["resident_win_prob"] < 1.0)]
    cols = ["sigma_zeta", "sigma_f_resident", "sigma_f_mutant", "mutant_win_prob", "resident_win_prob", "unresolved_fraction", "n_reps_completed"]
    SUPPORTING.mkdir(parents=True, exist_ok=True)
    out = SUPPORTING / "supp_R2_invasibility_ambiguous_pairs.csv"
    sel[cols].to_csv(out, index=False)
    print(f"[sim] {len(sel)} ambiguous pairs -> {out.relative_to(ROOT)}")
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--fast", action="store_true", help="reduced protocol (default)")
    mode.add_argument("--full", action="store_true", help="paper-scale protocol")
    ap.add_argument("--jobs", type=int, default=3, help="concurrent Julia processes (default 3)")
    ap.add_argument("--skip-sim", action="store_true", help="reuse existing data/sims outputs")
    ap.add_argument("--clean", action="store_true", help="delete previous outputs of this mode before running")
    args = ap.parse_args()
    full = args.full
    proto = protocol(full)

    if args.clean and not args.skip_sim:
        names = [c["name"] for c in proto["comp"]] + [proto["inv"]["name"]] + ([proto["inv_extend"]["name"]] if proto["inv_extend"] else [])
        for n in names:
            for d in SIMS.glob(f"{n}*"):
                shutil.rmtree(d)
    t0 = time.time()
    if not args.skip_sim:
        for block in proto["comp"]:
            simulate("SUPP_COMP", COMP_SCRIPT, block, args.jobs, block["trace"])
            collect_comp(block["name"])
        inv = proto["inv"]
        simulate("SUPP_INV", INV_SCRIPT, inv, args.jobs, False)
        if proto["inv_extend"]:
            collect_inv(inv["name"], inv["name"] + "_combined")
            pairs = write_ambiguous_pairs(inv["name"] + "_combined")
            ext = {**{k: v for k, v in inv.items() if k not in ("name", "shards", "REPS")}, **proto["inv_extend"],
                   "PAIR_TABLE": str(pairs.relative_to(ROOT))}
            simulate("SUPP_INV", INV_SCRIPT, ext, args.jobs, False)
            collect_inv(ext["name"], ext["name"] + "_combined")
            collect_inv("", proto["inv_combined"], [inv["name"] + "_combined", ext["name"] + "_combined"])
        else:
            collect_inv(inv["name"], proto["inv_combined"])
        print(f"[sim] done in {(time.time() - t0) / 60:.1f} min", flush=True)

    cmd = [PYTHON, "analysis/make_main_R2_invasibility_tables.py", "--comp-dirs", *proto["comp_pool"], "--trace-dir", proto["trace_dir"],
           "--inv-dir", proto["inv_combined"], "--inv-sigma-d", INV_SIGMA_D, "--logd-mean", LOGD_MEAN_COMP, *proto["noise_map"]]
    if proto["superseding"]:
        cmd += ["--superseding", proto["superseding"]]
    subprocess.run(cmd, cwd=ROOT, check=True)
    subprocess.run([PYTHON, "analysis/build_main_R2_invasibility_figure.py"], cwd=ROOT, check=True)
    print(f"[fig2] total {(time.time() - t0) / 60:.1f} min")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
