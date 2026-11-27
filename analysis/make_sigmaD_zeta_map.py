#!/usr/bin/env python3
"""Map from the imposed dilution noise sigma_D to the measured growth-factor noise sigma_zeta (fixed supply c).

Resident biomass map of the serial-dilution model with constant supply, b' = (b + 1)/D, cycle growth
factor delta = log(1 + 1/b), log D ~ Gamma(shape 1/sigma_D^2, scale deltabar sigma_D^2) with
mean log D = deltabar = log 7 (the value used by the two-resource evolution runs).
sigma_zeta_eff = sd(delta)/mean(delta) on the stationary trajectory.

Output: data/supporting/supp_manyR_sigmaD_to_sigma_eff_map.csv (columns used by the figure builders:
sigma_D, sigma_zeta_eff; the other columns are diagnostics). Deterministic (fixed seed). A few
seconds to ~1 minute; the file is not recomputed when it already exists (use --force).
"""
from __future__ import annotations

import argparse
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "supporting" / "supp_manyR_sigmaD_to_sigma_eff_map.csv"

LOGD_MEAN = 1.9459101490553132
D_MEAN = math.exp(LOGD_MEAN)
SIGMA_GRID = np.linspace(0.0, 2.25, 151)
N_MC = 180_000
BURN = 8_000
RNG_SEED = 2026052101


def _logaddexp0(x: float) -> float:
    """log(1 + e^x), stable."""
    return x + math.log1p(math.exp(-x)) if x > 0 else math.log1p(math.exp(x))


def simulate_effective_sigma(sigma_d: float, rng: np.random.Generator) -> dict[str, float]:
    if sigma_d <= 1e-12:
        return {
            "sigma_D": sigma_d,
            "sigma_logD_empirical": 0.0,
            "sigma_zeta_eff": 0.0,
            "mean_zeta_eff": 0.0,
            "mean_delta_eff": LOGD_MEAN,
            "std_delta_eff": 0.0,
            "autocorr_delta_eff_lag1": np.nan,
        }
    log_d = rng.gamma(shape=1.0 / sigma_d**2, scale=LOGD_MEAN * sigma_d**2, size=N_MC + BURN)
    log_b = -math.log(D_MEAN - 1.0)
    delta = np.empty(N_MC)
    j = 0
    for i, ld in enumerate(log_d.tolist()):
        d_i = _logaddexp0(-log_b)  # delta = log(1 + 1/b)
        log_b = _logaddexp0(log_b) - ld  # log b' = log(b + 1) - log D
        if i >= BURN:
            delta[j] = d_i
            j += 1
    zeta = delta / LOGD_MEAN - 1.0
    z0 = zeta[:-1] - zeta[:-1].mean()
    z1 = zeta[1:] - zeta[1:].mean()
    denom = math.sqrt(float(z0 @ z0) * float(z1 @ z1))
    return {
        "sigma_D": sigma_d,
        "sigma_logD_empirical": float(log_d[BURN:].std(ddof=1) / LOGD_MEAN),
        "sigma_zeta_eff": float(zeta.std(ddof=1)),
        "mean_zeta_eff": float(zeta.mean()),
        "mean_delta_eff": float(delta.mean()),
        "std_delta_eff": float(delta.std(ddof=1)),
        "autocorr_delta_eff_lag1": float(z0 @ z1) / denom if denom > 0 else np.nan,
    }


def build_map() -> pd.DataFrame:
    rng = np.random.default_rng(RNG_SEED)
    df = pd.DataFrame([simulate_effective_sigma(float(s), rng) for s in SIGMA_GRID])
    low = math.sqrt((D_MEAN - 1.0) / (D_MEAN + 1.0))
    df["sigma_zeta_eff_linear"] = low * df["sigma_D"]
    df["filter_ratio_exact"] = np.divide(
        df["sigma_zeta_eff"], df["sigma_D"], out=np.full(len(df), np.nan), where=df["sigma_D"].to_numpy() > 0
    )
    df["filter_ratio_linear"] = low
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--force", action="store_true", help="recompute even if the table exists")
    args = ap.parse_args()
    if OUT.exists() and not args.force:
        print(f"exists: {OUT}")
        return 0
    OUT.parent.mkdir(parents=True, exist_ok=True)
    build_map().to_csv(OUT, index=False)
    print(OUT)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
