#!/usr/bin/env python3
"""Plan of the gluconeogenic regime maps of the supplement (numerical counterpart of Fig. S4 right): four-genotype competition (H, F, Q, B) at Sobol points of
the plane (x_g, sigma_zeta), x_g = lambda_opt tau_0 / r_opt in [0.5, 12] (log-uniform), sigma_zeta in [0, 2.5], M = 5, lag_type "gluco" (T = tau_0 (1/r - 1)).

Physical parameters of a point: lambda_opt = 0.55 fixed (f_opt = 0.38, interior), lambda* = 1.1, lambda_max = 2.85. The resident has a circulant transition matrix with
probabilities pi_k of the switch b -> (b + k) mod M (symmetric: pi_k = 1/(M-1); non-symmetric: --pi), mean allocation (1 - f) q_k with q_k = sqrt(pi_k)/sum sqrt(pi)
(the gluconeogenic optimum), so that the mean completion time is  tau_0 (n_eff f/(1-f) - 1) + deltabar/lambda  with n_eff = (sum_k sqrt(pi_k))^2 (= M-1 if symmetric),
r_opt = (1-f)/(n_eff f). Then  tau_0 = x_g r_opt / lambda_opt  and stationarity in lambda gives  deltabar = lambda^2 tau_0 n_eff (df/dlambda)/(1-f)^2.
sigma_D is obtained by inverting the resident-biomass map data/supporting/supp_manyR_sigmaD_to_sigma_zeta_map.csv (independent of the lag; see sim/supp_manyR_sigmaD_zeta_map.jl).
usage: build_supp_manyR_regime_gneo_plan.py --out plan.csv [--pi 0.5,0.25,0.15,0.1] [--start 0 --n 1024] [--tag sym|circ]"""
import argparse
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import qmc

ROOT = Path(__file__).resolve().parents[1]
MAP = ROOT / "data/supporting/supp_manyR_sigmaD_to_sigma_zeta_map.csv"   # written by sim/supp_manyR_sigmaD_zeta_map.jl
SOBOL_SEED = 20261008
LS, LM, LAM, M = 1.1, 2.85, 0.55, 5


def sigma_D_for(deltabar: float, target: float, table: pd.DataFrame) -> float:
    """sigma_D giving sigma_zeta = target at mean log-dilution deltabar, by inverting the resident-biomass map (linear in log deltabar between columns)."""
    dbs = np.sort(table.deltabar.unique())
    cols = []
    for db in dbs:
        g = table[table.deltabar == db].sort_values("sigma_D")
        z = np.maximum.accumulate(g.sigma_zeta.to_numpy())          # enforce monotone
        cols.append(np.interp(target, z, g.sigma_D.to_numpy()))     # saturates at the table edges
    return float(np.interp(np.log(deltabar), np.log(dbs), cols))


def f_from_lambda(lam: float) -> float:
    """Allocation f giving the growth rate lam (inverse of the simulator's growth law lambda(f))."""
    return lam * (LM - LS) / (LM - lam) / LS


ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True); ap.add_argument("--pi", default=""); ap.add_argument("--start", type=int, default=0); ap.add_argument("--n", type=int, default=1024)
ap.add_argument("--ncycles", type=int, default=40000); ap.add_argument("--npheno", type=int, default=101); ap.add_argument("--map", default=str(MAP)); ap.add_argument("--sf", type=float, default=0.02); ap.add_argument("--sq", type=float, default=0.05)
ap.add_argument("--xrange", default="0.5,12"); ap.add_argument("--szmax", type=float, default=2.5); ap.add_argument("--tag", default="sym"); ap.add_argument("--seed_base", type=int, default=70000000)
a = ap.parse_args()
pi = np.full(M - 1, 1.0 / (M - 1)) if not a.pi else np.array([float(x) for x in a.pi.split(",")])
assert len(pi) == M - 1 and abs(pi.sum() - 1) < 1e-9
q = np.sqrt(pi) / np.sqrt(pi).sum(); n_eff = float(np.sqrt(pi).sum() ** 2)
f = f_from_lambda(LAM); r_opt = (1 - f) / (n_eff * f); dfdl = (LM - LS) * LM / (LS * (LM - LAM) ** 2)
# check: lambda(f) is the simulator's growth law and f_from_lambda its inverse
assert abs(f * LS / (1 - (1 - f) * LS / LM) - LAM) < 1e-9
xlo, xhi = map(float, a.xrange.split(","))
s = qmc.Sobol(d=2, scramble=True, seed=SOBOL_SEED)
if a.start: s.fast_forward(a.start)
u = s.random(a.n); table = pd.read_csv(a.map); rows = []
for i, (u1, u2) in zip(range(a.start, a.start + a.n), u):
    xg, sz = xlo * (xhi / xlo) ** u1, a.szmax * u2
    tau0 = xg * r_opt / LAM; deltabar = LAM**2 * tau0 * n_eff * dfdl / (1 - f) ** 2
    sD = sigma_D_for(deltabar, sz, table)
    rows.append(dict(run_id=f"g{a.tag}{i:06d}_rep1", point=f"g{a.tag}{i:06d}", index=i, M=M, tau0=round(tau0, 6), deltabar=round(deltabar, 6), sigma_D=round(sD, 5),
                     sf=a.sf, sq=a.sq, spread_set="small", rep=1, ncycles=a.ncycles, npheno=a.npheno, env_seed=a.seed_base + 10 * i + 1, pheno_seed=a.seed_base + 10_000_000 + 10 * i + 1,
                     lambda_m=LM, lambda_s=LS, a_target=xg, sigma_zeta_target=sz, lag_type="gluco", f_mean=round(f, 10),
                     qw="_".join(f"{v:.10f}" for v in q), pw="_".join(f"{v:.10f}" for v in pi), r_opt=r_opt, n_eff=n_eff))
pd.DataFrame(rows).to_csv(a.out, index=False)
print(len(rows), "points ->", a.out, "| f =", round(f, 4), "r_opt =", round(r_opt, 4), "n_eff =", round(n_eff, 4), "| deltabar/x_g =", round(rows[0]["deltabar"] / rows[0]["a_target"], 3))
