#!/usr/bin/env python3
"""Reduce the raw lineage tables of the clonal-interference runs (Fig. S5) to light tables.

Reads data/sims/<prefix>_<run>/raw_sigmazeta_1p500.csv (all lineages every PRINT_STEP cycles; up to ~1 GB per run at paper scale)
in chunks and writes to data/supporting/:
  supp_R2_ci_regimes_runs.csv     one row per run (regime, kind, replicate / initial condition, metadata, last cycle, status)
  supp_R2_ci_regimes_series.csv   per run and saved cycle: biomass-weighted sigma_f (sf_B), mean allocation f (f_mean), number of lineages with x>1e-3
  supp_R2_ci_regimes_windows.csv  relative abundance x of every lineage in a window around the takeover of four successive genotypes
                                  (main replicate 1 of each regime; whole run if fewer than two takeovers occurred)
Run names: inv<T>_rep<k> (main) and inv<T>_f<f0>_sf<sf0>[_L30M] (initial-condition runs; the _L30M variant replaces the plain one when both exist).

usage: collect_supp_ci_regimes.py [--prefix supp_R2_randomD_fixedC_ci_regimes_v01 | supp_R2_ci_regimes_fast]
"""
import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
SIMS, OUT = ROOT / "data" / "sims", ROOT / "data" / "supporting"
RAW = "raw_sigmazeta_1p500.csv"
COLS = ["cycle", "abundance", "sigma_f", "mean_f_pop", "phi"]
MAIN_RE = re.compile(r"^inv(\d+)_rep(\d+)$")
IC_RE = re.compile(r"^inv(\d+)_f([\d.]+)_sf([\d.]+)(_L30M)?$")


def blocks(path, chunk=1_000_000):
    """Yield frames made of complete cycles (> 0) with the lineage key and the relative abundance x."""
    carry = None
    for ch in pd.read_csv(path, usecols=COLS, chunksize=chunk, on_bad_lines="skip"):
        ch = ch.dropna()
        if carry is not None:
            ch = pd.concat([carry, ch], ignore_index=True)
        if ch.empty:
            continue
        last = ch.cycle.iloc[-1]
        m = (ch.cycle == last).to_numpy()
        carry, ch = ch[m], ch[~m]
        if len(ch):
            yield prep(ch)
    if carry is not None and len(carry):
        yield prep(carry)


def prep(ch):
    ch = ch[ch.cycle > 0].copy()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        h = pd.util.hash_pandas_object(ch.phi, index=False).to_numpy()
        ch["lin"] = (h ^ (ch.sigma_f.to_numpy().view("uint64") * np.uint64(0x9E3779B97F4A7C15))).astype("uint64")
    ch["x"] = ch.abundance / ch.groupby("cycle").abundance.transform("sum")
    return ch.drop(columns=["phi", "abundance"])


def analyse(path):
    ser, first_half = [], {}
    for b in blocks(path):
        b["xs"] = b.x * b.sigma_f
        g = b.groupby("cycle")
        ser.append(pd.DataFrame({"sf_B": g.xs.sum(), "f_mean": g.mean_f_pop.first(), "nlin": g.x.apply(lambda v: int((v > 1e-3).sum()))}))
        for lin, c in b[b.x > 0.5].groupby("lin").cycle.min().items():
            first_half[lin] = min(c, first_half.get(lin, np.inf))
    return (pd.concat(ser) if ser else pd.DataFrame(columns=["sf_B", "f_mean", "nlin"])), first_half


def window_rows(path, lo, hi):
    keep = []
    for b in blocks(path):
        b = b[(b.cycle >= lo) & (b.cycle <= hi) & (b.x > 1e-10)]
        if len(b):
            keep.append(b[["cycle", "lin", "sigma_f", "x"]])
    return pd.concat(keep) if keep else pd.DataFrame(columns=["cycle", "lin", "sigma_f", "x"])


def discover(prefix):
    runs = {}
    for d in sorted(SIMS.glob(prefix + "_*")):
        name = d.name[len(prefix) + 1:]
        if not (d / RAW).exists():
            continue
        if m := MAIN_RE.match(name):
            runs[name] = dict(regime=f"inv{m[1]}", inv=int(m[1]), kind="main", rep=int(m[2]), f0=np.nan, sf0=0.03, dir=d)
        elif m := IC_RE.match(name):
            runs[name] = dict(regime=f"inv{m[1]}", inv=int(m[1]), kind="init", rep=1, f0=float(m[2]), sf0=float(m[3]), long=bool(m[4]), dir=d)
    # prefer the long variant of an initial-condition run
    for name in [n for n, r in runs.items() if r["kind"] == "init" and r["long"]]:
        runs.pop(name.removesuffix("_L30M"), None)
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", default="supp_R2_ci_regimes_fast")
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    runs = discover(a.prefix)
    if not runs:
        raise SystemExit(f"no run found for prefix {a.prefix} in {SIMS}")
    rows, series, windows = [], [], []
    for name, r in runs.items():
        meta = pd.read_csv(r["dir"] / "metadata.csv").set_index("key").value
        s, first_half = analyse(r["dir"] / RAW)
        done = (r["dir"] / "sigmaonly_dynamics_summary.csv").exists()
        ncyc = int(float(meta["ncycles"]))
        s = s.reset_index()
        s["run"] = name
        series.append(s)
        rows.append(dict(run=name, regime=r["regime"], inv_time=r["inv"], kind=r["kind"], rep=r["rep"], f0=r["f0"], sf0=r["sf0"],
                         ncycles_planned=ncyc, last_cycle=int(s.cycle.max()) if len(s) else 0, status="complete" if done else "incomplete",
                         npheno=int(meta["npheno"]), max_lineages=int(meta["max_lineages"]), random_seed=int(meta["random_seed"]),
                         mutation_axis=meta["mutation_axis_mode"], sigma_m_sf=float(meta["sigma_m_sf"]), sigma_m_phi=float(meta["sigma_m_phi"]),
                         seed_rel=float(meta["seed_rel"]), l_thr=float(meta["l_thr"]), sigma_D=meta["sigma_zeta_values"]))
        if r["kind"] == "main" and r["rep"] == 1 and len(s):
            ev = np.sort(np.array(list(first_half.values())))[1:5]    # first cycle with x>0.5 of successive genotypes; the initial resident is excluded
            if len(ev) >= 2:
                span = ev[-1] - ev[0]
                lo, hi = max(0.0, ev[0] - 0.15 * span), ev[-1] + 0.3 * span
            else:
                lo, hi = 0.0, float(s.cycle.max())
            w = window_rows(r["dir"] / RAW, lo, hi)
            w["run"], w["n_takeovers_in_window"] = name, len(ev)
            windows.append(w)
        print(f"{name}: last cycle {rows[-1]['last_cycle']}/{ncyc} ({rows[-1]['status']})")
    pd.DataFrame(rows).to_csv(OUT / "supp_R2_ci_regimes_runs.csv", index=False)
    pd.concat(series).to_csv(OUT / "supp_R2_ci_regimes_series.csv", index=False)
    (pd.concat(windows) if windows else pd.DataFrame(columns=["cycle", "lin", "sigma_f", "x", "run", "n_takeovers_in_window"])).to_csv(OUT / "supp_R2_ci_regimes_windows.csv", index=False)
    print("written", OUT / "supp_R2_ci_regimes_runs.csv")


if __name__ == "__main__":
    main()
