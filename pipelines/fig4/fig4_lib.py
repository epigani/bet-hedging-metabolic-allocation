"""Helpers of the Fig. 4 pipeline: noise-coordinate map, job runner, plans and tables of panels C, D, E.

Panels (see analysis/build_main_manyR_strategies_figure.py)
  C  four-genotype competition map            sim/manyR_regime_competition.jl
  D  critical noise versus M (rare mutants)   sim/manyR_symmetric_invasibility.jl
  E  prepared futures <e^H> from evolution    sim/simulate_evolution.jl (shared simulator, STAGE36_* variables)

Noise coordinates.  The simulators impose sigma_D = sd(log D)/mean(log D) (gamma_logD, fixed supply c); the theory and the figure use
sigma_zeta = sd(delta)/mean(delta), delta = log(1 + c/N) on the stationary resident biomass map N' = (N + c)/D.  `sigma_zeta_of_sigma_D`
computes the conversion by direct simulation of this map.
"""
from __future__ import annotations

import concurrent.futures as cf
import csv
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
SIMS = ROOT / "data" / "sims"
SUP = ROOT / "data" / "supporting"
LOGS = ROOT / "data" / "logs"
JULIA = os.environ.get("JULIA", "julia")

# physical parameters of the paper (glycolytic lag, lambda_max, lambda*)
LAMBDA_M, LAMBDA_S = 2.85, 1.1
LOGD_CAP = 600.0          # cap on log D used by the competition simulator (exp(log D) overflow)


# ----------------------------------------------------------------------------------------------------------------------
# noise coordinates
# ----------------------------------------------------------------------------------------------------------------------
def sigma_zeta_of_sigma_D(deltabar: float, sigma_D, ncycles: int = 150_000, burn: int = 2_000, seed: int = 7) -> np.ndarray:
    """sigma_zeta of the stationary resident biomass for imposed sigma_D (array), mean log D = deltabar, gamma_logD, fixed c.
    Vectorized over sigma_D; common random numbers (same uniform stream through the inverse gamma is not needed: one gamma stream per value)."""
    sig = np.atleast_1d(np.asarray(sigma_D, dtype=float))
    rng = np.random.default_rng(seed)
    out = np.zeros_like(sig)
    pos = sig > 1e-9
    lD = np.full((ncycles + burn, sig.size), deltabar)
    for j in np.where(pos)[0]:
        lD[:, j] = np.minimum(rng.gamma(1.0 / sig[j] ** 2, deltabar * sig[j] ** 2, size=ncycles + burn), LOGD_CAP)
    lb = np.full(sig.size, -math.log(math.expm1(deltabar)))     # log(N/c) at the deterministic fixed point
    delta = np.empty((ncycles, sig.size))
    for i in range(ncycles + burn):
        if i >= burn:
            delta[i - burn] = np.logaddexp(0.0, -lb)            # delta = log(1 + c/N)
        lb = np.logaddexp(lb, 0.0) - lD[i]                       # log((N + c)/D) in units of c
    m, s = delta.mean(0), delta.std(0)
    out[:] = s / m
    return out


def sigma_D_grid_map(deltabars, sigma_Ds=None) -> pd.DataFrame:
    """Table (deltabar, sigma_D, sigma_zeta) used to translate a target sigma_zeta into the imposed sigma_D."""
    sigma_Ds = np.geomspace(0.02, 3.6, 36) if sigma_Ds is None else np.asarray(sigma_Ds, float)
    rows = []
    for db in deltabars:
        z = sigma_zeta_of_sigma_D(db, sigma_Ds)
        rows += [dict(deltabar=float(db), sigma_D=float(s), sigma_zeta=float(v)) for s, v in zip(sigma_Ds, z)]
    return pd.DataFrame(rows)


def sigma_D_for_zeta(deltabar: float, target: float, table: pd.DataFrame) -> float:
    """Invert the map at `deltabar` (linear in log deltabar between the tabulated columns; saturates at the table edges)."""
    dbs = np.sort(table["deltabar"].unique())
    cols = []
    for db in dbs:
        g = table[table["deltabar"] == db].sort_values("sigma_D")
        z = np.maximum.accumulate(g["sigma_zeta"].to_numpy())
        cols.append(np.interp(target, z, g["sigma_D"].to_numpy()))
    return float(np.interp(np.log(deltabar), np.log(dbs), cols))


def sigma_D_for_zeta_exact(deltabar: float, target: float, lo: float = 0.02, hi: float = 4.0) -> float:
    """Direct inversion (bisection on the simulated map); slower than the table, used for the few points of panels D and E."""
    from scipy.optimize import brentq
    f = lambda s: float(sigma_zeta_of_sigma_D(deltabar, [s], ncycles=300_000)[0]) - target  # noqa: E731
    return float(brentq(f, lo, hi, xtol=1e-3))


# ----------------------------------------------------------------------------------------------------------------------
# job runner
# ----------------------------------------------------------------------------------------------------------------------
def run_julia(script: str, env_extra: dict[str, str], logname: str) -> int:
    """Run `julia --project=<root> script` from the repository root, one thread; stdout/stderr to data/logs/<logname>.log."""
    LOGS.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(env_extra)
    env.update(JULIA_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1")
    with (LOGS / f"{logname}.log").open("wb") as fh:
        return subprocess.run([JULIA, f"--project={ROOT}", script], cwd=ROOT, env=env, stdout=fh, stderr=subprocess.STDOUT).returncode


def run_parallel(jobs: list[tuple[str, dict[str, str], str]], procs: int, label: str = "") -> None:
    """jobs = [(script, env, logname)]; runs at most `procs` Julia processes at a time and prints progress."""
    t0 = time.time()
    done = 0
    with cf.ThreadPoolExecutor(max_workers=max(1, procs)) as pool:
        futs = {pool.submit(run_julia, *j): j[2] for j in jobs}
        for fu in cf.as_completed(futs):
            done += 1
            rc = fu.result()
            print(f"  [{label}] {done}/{len(jobs)} {futs[fu]} rc={rc} ({time.time() - t0:.0f}s)", flush=True)
            if rc != 0:
                print(f"  [{label}] WARNING: nonzero return code, see data/logs/{futs[fu]}.log", flush=True)


# ----------------------------------------------------------------------------------------------------------------------
# panel C: competition map
# ----------------------------------------------------------------------------------------------------------------------
WINNER_NAME = {"H": "homogeneous", "F": "now_or_later", "Q": "all_in", "B": "both"}
C_M, C_LAMBDA_OPT = 5, 0.55          # M = 5, lambda_opt = 0.55 (f_opt = 0.38, away from the zero-lag cap)
C_A_RANGE, C_SZ_MAX = (0.25, 8.0), 2.5
C_SOBOL_SEED = 20261008
C_SF, C_SQ = 0.03, 0.05


def regime_plan(start: int, n: int, ncycles: int, npheno: int, table: pd.DataFrame) -> pd.DataFrame:
    """Scrambled Sobol points (a = lambda_opt tau_0 log-uniform in [0.25, 8], sigma_zeta target uniform in [0, 2.5]); index i = start .. start+n-1,
    so that batches can be appended.  Physical parameters: tau_0 = a/lambda_opt, deltabar = a lambda*/(lambda* - lambda_opt) = 2a; sigma_D
    from the biomass map at the point's deltabar.  Genotypes (in the simulator): homogeneous, sigma_f = 0.03, sigma_q = 0.05, both."""
    from scipy.stats import qmc
    s = qmc.Sobol(d=2, scramble=True, seed=C_SOBOL_SEED)
    if start:
        s.fast_forward(start)
    u = s.random(n)
    rows = []
    for i, (x, y) in zip(range(start, start + n), u):
        a = C_A_RANGE[0] * (C_A_RANGE[1] / C_A_RANGE[0]) ** x
        sz = C_SZ_MAX * y
        tau0, db = a / C_LAMBDA_OPT, a * LAMBDA_S / (LAMBDA_S - C_LAMBDA_OPT)
        rows.append(dict(run_id=f"r{i:06d}_rep1", point=f"r{i:06d}", index=i, M=C_M, tau0=round(tau0, 6), deltabar=round(db, 6),
                         sigma_D=round(sigma_D_for_zeta(db, sz, table), 5), sf=C_SF, sq=C_SQ, spread_set="small", rep=1, ncycles=ncycles,
                         npheno=npheno, env_seed=70_000_000 + 10 * i + 1, pheno_seed=80_000_000 + 10 * i + 1, lambda_m=LAMBDA_M,
                         lambda_s=LAMBDA_S, a_target=a, sigma_zeta_target=sz))
    return pd.DataFrame(rows)


def regime_jobs(plan_path: Path, outname: str, shards: int, hold: int, min_cycles: int, stop_frac: float, trace_every: int = 100) -> list:
    jobs = []
    for i in range(1, shards + 1):
        env = dict(MANYR_COMP_PLAN=str(plan_path.relative_to(ROOT)), MANYR_COMP_OUTDIR=outname, MANYR_COMP_SHARD=f"{i}/{shards}",
                   MANYR_COMP_HOLD=str(hold), MANYR_COMP_MIN_CYCLES=str(min_cycles), MANYR_COMP_STOP_FRAC=str(stop_frac),
                   MANYR_COMP_LOGD_MAX=str(LOGD_CAP), MANYR_COMP_TRACE_EVERY=str(trace_every))
        jobs.append(("sim/manyR_regime_competition.jl", env, f"{outname}_shard{i:02d}of{shards:02d}"))
    return jobs


def collect_regime(outname: str, shards: int) -> Path:
    """Merge the shard directories of one campaign into <outname>_combined (runs, traces, manifest, metadata)."""
    sh = sorted(SIMS.glob(f"{outname}_shard*of{shards:02d}"))
    out = SIMS / f"{outname}_combined"
    out.mkdir(exist_ok=True)
    for n in ("runs.csv", "traces.csv", "manifest.csv"):
        fr = [pd.read_csv(s / n) for s in sh if (s / n).exists()]
        if fr:
            pd.concat(fr, ignore_index=True).to_csv(out / n, index=False)
    meta = pd.read_csv(sh[0] / "metadata.csv")
    meta.loc[len(meta)] = ["collected_from", ",".join(s.name for s in sh)]
    meta.to_csv(out / "metadata.csv", index=False)
    return out


def regime_points_table(combined_dirs: list[Path], out_csv: Path, min_leader: float | None = None) -> pd.DataFrame:
    """One row per point: winner = genotype with the largest final biomass fraction; 'undecided' unless the run stopped by dominance (paper protocol).
    With `min_leader` (fast mode, short runs) a run that reached the maximum number of cycles is also accepted when the leader holds more than this
    biomass fraction.  sigma_zeta is the value measured on the resident biomass history of the run."""
    runs = pd.concat([pd.read_csv(d / "runs.csv") for d in combined_dirs], ignore_index=True).drop_duplicates("run_id")
    rows = []
    for pt, g in runs.groupby("point"):
        agree = g["winner"].nunique() == 1
        dom = bool((g["stopping_reason"] == "dominance").all())
        if not dom and min_leader is not None:
            dom = bool((g[["fH", "fF", "fQ", "fB"]].max(axis=1) > min_leader).all())
        rows.append(dict(lambda_opt_tau0=g["lambda_opt_tau0"].mean(), sigma_zeta=g["sigma_zeta_measured"].mean(),
                         winner=WINNER_NAME[g["winner"].iloc[0]] if (agree and dom) else "undecided", M=int(g["M"].iloc[0]),
                         deltabar=g["deltabar"].iloc[0], tau0=g["tau0"].iloc[0], sigma_f=g["sf"].iloc[0], sigma_q=g["sq"].iloc[0],
                         sigma_D=g["sigma_D"].iloc[0], final_cycle=g["final_cycle"].mean(), f_opt=g["f_opt"].mean(), n_histories=len(g)))
    t = pd.DataFrame(rows).sort_values(["lambda_opt_tau0", "sigma_zeta"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_csv, index=False)
    return t


# ----------------------------------------------------------------------------------------------------------------------
# panel D: rare-mutant thresholds versus M
# ----------------------------------------------------------------------------------------------------------------------
D_LOGD_MEAN = math.log(7.0)
D_TAU0 = 1.0


def sigma_crit_theory(lag: str, M: int) -> float:
    """Critical sigma_zeta of now-or-later hedging for symmetric transitions (lag: carbon = glycolytic, gluco = gluconeogenic)."""
    if lag == "carbon":
        return math.sqrt(1.0 / D_LOGD_MEAN + 1.0 / (LAMBDA_S * D_TAU0))
    den = math.sqrt((M - 1) * (LAMBDA_M - LAMBDA_S) * LAMBDA_S * D_TAU0)
    return math.sqrt(2.0 / D_LOGD_MEAN * (1.0 + math.sqrt(D_LOGD_MEAN * LAMBDA_M) / den))
# paper protocol (Table of simulation settings): M = 2,3,4,6,8 | 16 | 10,12,14, both lag types, 20 histories, 11 offsets of sigma_D around the theory value
D_OFFSETS_FULL = "-0.2,-0.1,0.0,0.1,0.15,0.2,0.25,0.3,0.4,0.55,0.7"
D_FULL_CASES = [  # (outdir name, M values, base seed)
    ("manyR_invasion_M2to8", "2,3,4,6,8", 20260523),
    ("manyR_invasion_M16", "16", 20260524),
    ("manyR_invasion_M10to14", "10,12,14", 20261009),
]


def invasion_env(outname: str, m_values: str, lags: str, offsets: str, reps: int, npheno: int, sigma_f_mut: float, ncycles_max: int,
                 min_cycles: int, stop_window: int, check_every: int, tail_window: int, seed: int, shard: tuple[int, int] = (1, 1)) -> dict:
    suffix = f"_shard{shard[0]:02d}of{shard[1]:02d}" if shard[1] > 1 else ""
    return {
        "MANYR_INV_MODE": "full", "MANYR_INV_OUTDIR": outname + suffix, "MANYR_INV_MUTANT_AXIS": "sigma_f",
        "MANYR_INV_R_VALUES": m_values, "MANYR_INV_LAG_TYPES": lags, "MANYR_INV_SIGMA_ZETA_OFFSETS": offsets,
        "MANYR_INV_SIGMA_F_MUTANT_VALUES": f"{sigma_f_mut:g}", "MANYR_INV_SIGMA_Q_MUTANT_FIXED": "0.0", "MANYR_INV_REPS": str(reps),
        "MANYR_INV_NPHENO": str(npheno), "MANYR_INV_NCYCLES_MAX": str(ncycles_max), "MANYR_INV_MIN_CYCLES": str(min_cycles),
        "MANYR_INV_STOP_WINDOW": str(stop_window), "MANYR_INV_STOP_CHECK_EVERY": str(check_every), "MANYR_INV_TAIL_WINDOW": str(tail_window),
        "MANYR_INV_SAVE_TRACE": "0", "MANYR_INV_BASE_SEED": str(seed),
        "MANYR_INV_SHARD_COUNT": str(shard[1]), "MANYR_INV_SHARD_INDEX": str(shard[0]),
    }


def _fit_logistic(x, succ, n):
    from scipy.optimize import minimize
    from scipy.special import expit
    keep = n > 0
    x, succ, n = x[keep].astype(float), succ[keep].astype(float), n[keep].astype(float)
    if len(x) < 3 or succ.sum() <= 0 or succ.sum() >= n.sum():
        return np.nan, False
    x0, sc = float(x.mean()), float(x.std()) or 1.0
    z = (x - x0) / sc

    def nll(p):
        pr = np.clip(expit(p[0] + p[1] * z), 1e-9, 1 - 1e-9)
        return float(-np.sum(succ * np.log(pr) + (n - succ) * np.log1p(-pr)))

    res = minimize(nll, np.array([0.0, 1.0]), method="Nelder-Mead")
    a, b = map(float, res.x)
    if abs(b) < 1e-9:
        return np.nan, False
    return x0 + sc * (-a / b), b > 0


def threshold_table(run_dirs: list[Path], out_csv: Path, n_boot: int = 200) -> pd.DataFrame:
    """Rare-mutant critical noise per (M, lag): logistic fit of P(tail log-ratio > 0) against the imposed sigma_D, converted to sigma_zeta
    with the biomass map; bootstrap interval over replicates (a sharp 0 -> n/n step gets the bracketing grid pair).  lag_type: carbon =
    glycolytic, gluco = gluconeogenic.  Columns as read by the figure builder."""
    runs = pd.concat([pd.read_csv(d / "invasibility_runs.csv") for d in run_dirs if (d / "invasibility_runs.csv").exists()], ignore_index=True)
    runs = runs.drop_duplicates(["R", "lag_type", "sigma_zeta", "sigma_f_mutant", "sigma_q_mutant", "rep"])
    runs["pos"] = (runs["tail_mean_delta_logratio"] > 0).astype(int)
    rng = np.random.default_rng(20260523)
    to_zeta = _imposed_to_zeta_converter(D_LOGD_MEAN)
    rows = []
    for (lag, m), g in runs.groupby(["lag_type", "R"]):
        agg = g.groupby("sigma_zeta").agg(succ=("pos", "sum"), n=("pos", "size")).reset_index()
        xc, up = _fit_logistic(agg["sigma_zeta"].to_numpy(), agg["succ"].to_numpy(), agg["n"].to_numpy())
        status = "fit" if (up and np.isfinite(xc)) else "not_fit"
        if np.isfinite(xc) and not (agg["sigma_zeta"].min() <= xc <= agg["sigma_zeta"].max()):
            status = "censored"
        lo = hi = np.nan
        if status == "fit":
            est = []
            for _ in range(n_boot):
                parts = [p.sample(n=len(p), replace=True, random_state=int(rng.integers(2**31))) for _, p in g.groupby("sigma_zeta")]
                b = pd.concat(parts).groupby("sigma_zeta").agg(succ=("pos", "sum"), n=("pos", "size")).reset_index()
                xb, ub = _fit_logistic(b["sigma_zeta"].to_numpy(), b["succ"].to_numpy(), b["n"].to_numpy())
                if ub and np.isfinite(xb):
                    est.append(xb)
            if len(est) >= max(20, n_boot // 10):
                lo, hi = np.quantile(est, [0.025, 0.975])
            if (hi - lo) < 1e-6 or not np.isfinite(lo):      # sharp step: bracketing grid pair
                below = agg[agg["succ"] <= 0.5 * agg["n"]]["sigma_zeta"].max()
                above = agg[agg["succ"] > 0.5 * agg["n"]]["sigma_zeta"].min()
                lo, hi = below, above
        theory = float(g["sigma_zeta_crit_theory"].iloc[0])
        row = dict(protocol_label="invasion", M=int(m), lag_type=lag, sigma_zeta_crit_theory=theory,
                   sigma_D_crit_numeric=xc, estimate_status=status, n_runs=int(agg["n"].sum()),
                   is_placeholder=status != "fit", sigma_zeta_crit_numeric=float(to_zeta(xc)) if np.isfinite(xc) else np.nan,
                   ci_low_eff=float(to_zeta(lo)) if np.isfinite(lo) else np.nan, ci_high_eff=float(to_zeta(hi)) if np.isfinite(hi) else np.nan)
        row["numeric_minus_theory"] = row["sigma_zeta_crit_numeric"] - theory
        rows.append(row)
    t = pd.DataFrame(rows).sort_values(["lag_type", "M"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_csv, index=False)
    return t


def _threshold_map(deltabar: float = D_LOGD_MEAN) -> tuple[np.ndarray, np.ndarray]:
    """(sigma_D, sigma_zeta monotone) at the mean log D of the threshold runs; cached in data/supporting."""
    path = SUP / "manyR_sigmaD_to_sigma_zeta_map_logD1p946.csv"
    if path.exists():
        m = pd.read_csv(path)
    else:
        sig = np.linspace(0.05, 3.6, 72)
        m = pd.DataFrame(dict(sigma_D=sig, sigma_zeta=sigma_zeta_of_sigma_D(deltabar, sig, ncycles=400_000)))
        path.parent.mkdir(parents=True, exist_ok=True)
        m.to_csv(path, index=False)
    m = m.sort_values("sigma_D")
    return m["sigma_D"].to_numpy(float), np.maximum.accumulate(m["sigma_zeta"].to_numpy(float))


def _imposed_to_zeta_converter(deltabar: float = D_LOGD_MEAN):
    """Interpolating function sigma_D -> sigma_zeta."""
    sd, z = _threshold_map(deltabar)
    return lambda s: np.interp(s, sd, z)


def zeta_to_imposed(targets, deltabar: float = D_LOGD_MEAN) -> np.ndarray:
    """Inverse map: imposed sigma_D that gives the target sigma_zeta (saturates at the edge of the table)."""
    sd, z = _threshold_map(deltabar)
    return np.interp(np.asarray(targets, float), z, sd)


# ----------------------------------------------------------------------------------------------------------------------
# panel E: joint evolution of f, sigma_f, sigma_q below the now-or-later threshold
# ----------------------------------------------------------------------------------------------------------------------
E_DELTABAR, E_SIGMA_ZETA = 3.5, 0.4          # mean log D = 3.5 (D = 33), sigma_zeta = 0.4 (sigma_D = 0.4157): below the now-or-later threshold
E_SIGMA_D = 0.4157
E_SQ_CAP = 10.0


def evo_plan(ms, xs, reps: int, ncycles: int, tail_start: int, npheno: int, max_lineages: int, sigma_m_phi=0.03, sigma_m_sf=0.02,
             sigma_m_sq=0.2, group="alphaevo", seed_base=20261020, inv_time=10.0) -> pd.DataFrame:
    """tau_0 is solved from the control coordinate x = lambda_opt tau_0 at deltabar: tau_0 = 1/(lambda* (1/x - 1/deltabar)).
    Start: f = f_opt of the homogeneous resident, sigma_f = 1e-3, sigma_q = 0.1 (near-homogeneous start)."""
    rows = []
    for M in ms:
        for x in xs:
            tau0 = 1.0 / (LAMBDA_S * (1.0 / x - 1.0 / E_DELTABAR))
            lam = LAMBDA_S / (1.0 + tau0 * LAMBDA_S / E_DELTABAR)
            f_opt = lam * (LAMBDA_M - LAMBDA_S) / (LAMBDA_M - lam) / LAMBDA_S
            delta_b = tau0 * LAMBDA_M * LAMBDA_S / ((M - 1) * (LAMBDA_M - LAMBDA_S))
            assert E_DELTABAR > delta_b, (M, x, tau0)      # interior (smooth-branch) optimum
            for rep in range(1, reps + 1):
                rows.append(dict(name=f"M{M}_x{x:g}_sz{E_SIGMA_ZETA:g}_cap{E_SQ_CAP:g}_ql_rep{rep}", M=M, tau0=round(tau0, 6), deltabar=E_DELTABAR,
                                 sigma_D=E_SIGMA_D, sigma_zeta_target=E_SIGMA_ZETA, init_label="ql", rep=rep, init_f=f_opt, init_sigma_f=1e-3,
                                 init_sigma_q=0.1, ncycles=ncycles, tail_start=tail_start, npheno=npheno, max_lineages=max_lineages,
                                 sq_cap=E_SQ_CAP, sigma_m_phi=sigma_m_phi, sigma_m_sf=sigma_m_sf, sigma_m_sq=sigma_m_sq,
                                 seed=seed_base + 1000 * M + int(100 * x) * 7 + 3 * rep + 3, l_thr=-12.0, seed_rel=1e-7, inv_time=inv_time,
                                 group=group, lambda_opt_tau0=x))
    return pd.DataFrame(rows)


def evo_env(r, outdir: str) -> dict:
    """STAGE36_* configuration of one evolution run (mutation of phi, sigma_f and sigma_q, independent axes, beta/Dirichlet phenotypes, relative
    pruning and relative seeding)."""
    return {
        "STAGE36_OUTDIR": outdir, "STAGE36_RANDOM_SEED": str(int(r["seed"])), "STAGE36_R": str(int(r["M"])), "STAGE36_LAG_TYPE": "carbon",
        "STAGE36_TRANSITION_MODE": "constant", "STAGE36_TRANSITION_RHO": "0.0", "STAGE36_LOGD_MEAN": f"{r['deltabar']:.16g}",
        "STAGE36_TAU0": f"{r['tau0']:.12g}", "STAGE36_ENV_PAIRS": f"{r['sigma_D']:.12g},0.0", "STAGE36_INV_TIME": f"{r['inv_time']:.12g}",
        "STAGE36_INV_TYPE": "mutation_both", "STAGE36_SIGMA_M_PHI": f"{r['sigma_m_phi']:.12g}", "STAGE36_SIGMA_M_SF": f"{r['sigma_m_sf']:.12g}",
        "STAGE36_SIGMA_M_SQ": f"{r['sigma_m_sq']:.12g}", "STAGE36_MUTATION_AXIS_MODE": "independent", "STAGE36_PHENO_DIST": "beta",
        "STAGE36_EXTINCTION_MODE": "relative", "STAGE36_SEED_MODE": "relative", "STAGE36_SEED_REL": f"{r['seed_rel']:.12g}",
        "STAGE36_L_THR": f"{r['l_thr']:.12g}", "STAGE36_NCYCLES": str(int(r["ncycles"])), "STAGE36_TAIL_START": str(int(r["tail_start"])),
        "STAGE36_PRINT_STEP": "1000", "STAGE36_STATUS_EVERY": "10000", "STAGE36_NPHENO": str(int(r["npheno"])),
        "STAGE36_MAX_LINEAGES": str(int(r["max_lineages"])), "STAGE36_INIT_F": f"{r['init_f']:.12g}",
        "STAGE36_INIT_SIGMA_F": f"{r['init_sigma_f']:.12g}", "STAGE36_INIT_SIGMA_Q": f"{r['init_sigma_q']:.12g}",
        "EVO_SIGMA_Q_CAP": f"{r['sq_cap']:.12g}",
    }


def evo_jobs(plan: pd.DataFrame, prefix: str, script: str = "sim/simulate_evolution.jl") -> list:
    jobs = []
    for r in plan.to_dict("records"):
        outdir = f"{prefix}__{r['name']}"
        if (SIMS / outdir / "sigmaonly_dynamics_summary.csv").exists():
            continue                                   # finished: skip (resumable)
        jobs.append((script, evo_env(r, outdir), outdir))
    return jobs


def write_evo_manifests(plan: pd.DataFrame, prefix: str) -> None:
    for r in plan.to_dict("records"):
        d = SIMS / f"{prefix}__{r['name']}"
        if d.exists():
            with (d / "manifest.csv").open("w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(r))
                w.writeheader()
                w.writerow(r)


def effective_futures(M: int, sigma_q: float, n: int = 20000, rng=None) -> float:
    """<e^H> for Dirichlet preparedness weights over the M-1 futures (mean 1/(M-1), precision 1/sigma_q^2), as sampled by the simulator."""
    rng = np.random.default_rng(3) if rng is None else rng
    if sigma_q < 1e-6:
        return float(M - 1)
    q = rng.dirichlet(np.full(M - 1, 1.0 / (M - 1)) / sigma_q ** 2 + 1e-9, size=n)
    return float(np.exp(-(q * np.log(np.clip(q, 1e-300, 1))).sum(1)).mean())


def evo_table(prefix: str, out_csv: Path) -> pd.DataFrame:
    """Tail means of the finished runs: realized <lambda tau_0>_post, f, sigma_f^B, sigma_q^B (summary file of the simulator) and <e^H> from
    the tail sigma_q^B.  x_target is the control coordinate lambda_opt tau_0 of the homogeneous resident."""
    rows = []
    for d in sorted(SIMS.glob(f"{prefix}__*")):
        sp, mp = d / "sigmaonly_dynamics_summary.csv", d / "manifest.csv"
        if not (sp.exists() and mp.exists()):
            continue
        s, m = pd.read_csv(sp).iloc[0], pd.read_csv(mp).iloc[0]
        rows.append(dict(M=int(m["M"]), x_target=float(m["lambda_opt_tau0"]), rep=int(m["rep"]), tau0=float(m["tau0"]), x_real=float(s["tail_mean_alpha_emp_post"]),
                         eH=effective_futures(int(m["M"]), float(s["tail_mean_sigma_q"])), sigma_q=float(s["tail_mean_sigma_q"]),
                         sigma_f=float(s["tail_mean_sigma_f"]), f=float(s["tail_mean_f"]), f_opt=float(s["theory_f"])))
    t = pd.DataFrame(rows).sort_values(["M", "x_target", "rep"]).reset_index(drop=True)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    t.to_csv(out_csv, index=False)
    return t
