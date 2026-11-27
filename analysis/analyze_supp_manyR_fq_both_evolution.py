#!/usr/bin/env python3
"""Tail diagnostics of the many-resource joint-evolution runs (f, sigma_f, sigma_q). For every run dir data/sims/<prefix>__* reads raw_sigmazeta_*.csv
(all genotypes, one snapshot every `every` cycles, default 1000) and computes, per snapshot, biomass-weighted sigma_f^B = sum w sigma_f, sigma_q^B = sum w sigma_q,
mean f = sum w phi_11, the lineage entropy e^H (H of the biomass weights) and the dominant genotype's biomass share.
Run-level table: tail means over [tail_start, end], tail drift (slope per 1e5 cycles of sigma_f^B and sigma_q^B over the tail),
and a both-flag: sigma_f^B >= 0.05 and sigma_q^B >= 1.
usage: analyze_supp_manyR_fq_both_evolution.py PREFIX [--live] [--every N]   (--live: use the last available cycle as the end)"""
import sys, re, glob
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path(__file__).resolve().parents[1]


def snapshots(raw, every=1000):
    out = []
    for chunk in pd.read_csv(raw, usecols=["cycle", "abundance", "sigma_f", "sigma_q", "phi"], chunksize=100_000):
        chunk = chunk[chunk.cycle % every == 0]
        for c, g in chunk.groupby("cycle"):
            w = g.abundance.to_numpy(float); w = w / w.sum()
            f = np.array([float(s.split("_")[0]) for s in g.phi])
            out.append(dict(cycle=int(c), sf=float((w * g.sigma_f).sum()), sq=float((w * g.sigma_q).sum()), f=float((w * f).sum()),
                            eH=float(np.exp(-(w[w > 0] * np.log(w[w > 0])).sum())), top=float(w.max()), n=len(w)))
    return pd.DataFrame(out).sort_values("cycle")


def analyze(prefix, live=False, every=1000):
    rows = []
    for d in sorted(glob.glob(str(ROOT / "data/sims" / f"{prefix}__*"))):
        d = Path(d); raws = list(d.glob("raw_sigmazeta_*.csv"))
        if not raws: continue
        man = pd.read_csv(d / "manifest.csv").iloc[0].to_dict() if (d / "manifest.csv").exists() else {}
        meta = dict(pd.read_csv(d / "metadata.csv").astype(str).values)
        sn = snapshots(raws[0], every)
        if sn.empty: continue
        ncyc = int(float(meta.get("ncycles", man.get("ncycles", sn.cycle.max())))); ts = int(float(meta.get("tail_start", man.get("tail_start", ncyc // 2))))
        end = sn.cycle.max()
        if end < ncyc and not live: continue
        tail = sn[sn.cycle >= ts] if end >= ts else sn.tail(max(3, len(sn) // 2))
        sl = lambda y: np.polyfit(tail.cycle, tail[y], 1)[0] * 1e5 if len(tail) > 2 else np.nan
        rows.append(dict(run=d.name.split("__", 1)[1], M=man.get("M"), tau0=man.get("tau0"), sigma_zeta_target=man.get("sigma_zeta_target"),
                         init=man.get("init_label"), rep=man.get("rep"), end_cycle=int(end), complete=bool(end >= ncyc),
                         sf_B=tail.sf.mean(), sq_B=tail.sq.mean(), f_mean=tail.f.mean(), eH=tail.eH.mean(), top_share=tail.top.mean(),
                         sf_B_sd_tail=tail.sf.std(), sq_B_sd_tail=tail.sq.std(), drift_sf_per1e5=sl("sf"), drift_sq_per1e5=sl("sq"),
                         both=bool(tail.sf.mean() >= 0.05 and tail.sq.mean() >= 1.0), n_snap_tail=len(tail)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    pre = sys.argv[1]; live = "--live" in sys.argv
    every = int(sys.argv[sys.argv.index("--every") + 1]) if "--every" in sys.argv else 1000
    df = analyze(pre, live, every)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    print(df.round(3).to_string(index=False))
    if len(df) and not live:
        (ROOT / "data/supporting").mkdir(parents=True, exist_ok=True); df.to_csv(ROOT / f"data/supporting/{pre}_tail_runs.csv", index=False)
