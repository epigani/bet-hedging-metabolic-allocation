# Fig. 2: two-resource invasibility of heterogeneous genotypes (`figures/main_R2_invasibility`)

Model: $M=2$ resources, random dilution $D$ (gamma-distributed $\log D$), fixed supply $c$, carbon-source lag, mean allocation $f=f_{\rm opt}$ for all genotypes, beta phenotype distribution, no mutation.

- Panel A: mutant biomass fraction (median, 10-90% band) in competitions between a homogeneous resident ($\sigma_f=0$) and a heterogeneous mutant, equal initial biomass, three cases (below threshold; $\sigma_f=0.028$ at $\sigma_D=1.5$; $\sigma_f=0.47$ at $\sigma_D=1.5$).
- Panel B: mutant win probability over $(\sigma_D,\sigma_f)$, linear-interpolated 0.5 crossing (white curve) and the theoretical threshold $\sigma_{D,\rm crit}$ (dashed; $\sigma_{\zeta,c}$ mapped to $\sigma_D$ with the resident-biomass map).
- Panel C: invasion fitness $s=\Delta\log(B_m/B_r)/d_{\rm fin}$ of a rare mutant ($10^{-7}$) against a heterogeneous resident at $\sigma_D=1.5$, $D=7$ (note: $\bar\delta=\log D=\log 7$ here, $\log D=3$ in A, B, as in the production runs).

## Run (from the repository root)

    python pipelines/fig2/run.py            # --fast (default)
    python pipelines/fig2/run.py --full     # paper-scale protocol
    python pipelines/fig2/run.py --skip-sim # rebuild tables + figure from existing data/sims
    options: --jobs N (concurrent Julia processes, default 3), --clean (delete previous outputs of the mode)

Pipeline: `sim/supp_R2_randomD_fixedC_competition.jl` and `sim/supp_R2_randomD_fixedC_invasibility.jl` (sharded, `JULIA_NUM_THREADS=1`) -> `analysis/collect_supp_R2_randomD_fixedC_*.py` (merge shards, `data/sims/*_combined`) -> `analysis/make_main_R2_invasibility_tables.py` (win-probability map, transition line, trajectory quantiles, $\sigma_D\to\sigma_\zeta$ map, panel-C run table; `data/supporting/`) -> `analysis/build_main_R2_invasibility_figure.py` -> `figures/main_R2_invasibility.{pdf,png}`.

Noise coordinates: simulator tables name the column `sigma_zeta` but it stores the imposed $\sigma_D$; the growth-factor noise $\sigma_\zeta$ is obtained from the simulated resident biomass recursion (`sigma_zeta_eff`, noise-map table).

## Fast vs full

| | fast (~11 min with 3 processes on a loaded machine; ~4 min per stage unloaded) | full (CPU-days; shards: 10/10/10/4/11/11) |
|---|---|---|
| A, B grid | 12 $\sigma_f$ x 12 $\sigma_D$ x 20 histories, one run, traces saved | 14 $\sigma_f$ x 41 $\sigma_D$ x 100 (v04) + 4 low $\sigma_f$ x 41 x 150 (v05) + 7 very low $\sigma_f$ x 11 $\sigma_D\in[1,1.25]$ x 200, 60000 cycles (v07; supersedes others in its cells) |
| phenotype quadrature | `NPHENO`=51 | 201 |
| cycles | max 10000, min 2000, stop window 500 | max 20000, min 3000, window 750 (v07: 60000/10000/1500); stop at $|\Delta\log|>6$ |
| panel A | cases taken from the main grid (20 histories) | dedicated run, 2 $\sigma_f$ x 2 $\sigma_D$ x 50 histories, traces every 100 cycles |
| C | 10 x 10 $\sigma_f$ pairs in [0.004, 0.015], 8 histories, `NPHENO`=51, max 10000 cycles | 20 x 20 pairs, 10 histories (`NPHENO`=101, 20000 cycles), then pairs with non-unanimous outcome get histories 11-40 |
| noise map | 61 points, 60000 samples | 141 points, 120000 samples |

Full-mode parameters are copied from the metadata of the production runs (v04/v05/v07 competition, v04/v05 invasibility). Seeds: the base seeds are the production ones, but the dedicated trace run and the single-$\sigma_D$ invasibility run use different grid indices, hence different individual random histories (same distributions).

## Caveats

- Quantiles in panel A are taken over all histories with stopped runs carried forward at their last value (an earlier analysis dropped them after stopping).
- Fast mode: with 20 histories the 0.5 crossing of $P_{\rm mut}$ is jagged at small $\sigma_f$ (neutral regime), and the panel-C map (8 histories, 10 000 cycles, `NPHENO`=51) is noisy: the $s=0$ contours are ragged, and only the structure (diagonal, separatrix, sign pattern) is reproduced. `NPHENO`, number of histories and maximum cycles control this; finite-time effects bias $s$ for pairs near neutrality.
- Panel C uses $D=7$, panels A, B use $D=e^3$ (as in the production data).
