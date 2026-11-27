# figS_randomC: random supply can make a below-threshold dilution environment favor a heterogeneous mutant

Figure `figures/supp_R2_randomD_randomC_Dbelow_vs_addC_focused.{pdf,png}` (supplement, subsection "Supply fluctuations enter through the cycle growth factor").

Fixed-strategy competition, $M=2$, glycolytic (carbon-source) lag with $\lambda^*=1.1$, $\lambda_{\max}=2.85$, $\tau_0=1$, $\bar\delta=\log 7$, imposed dilution noise $\sigma_D=1.205$ (gamma-distributed $\log D$).
A homogeneous resident and a beta-distributed heterogeneous mutant ($\sigma_f\in\{0.004,0.0075\}$) share the mean allocation $f=f_{\rm opt}=0.5207$; no mutations.
Supply is fixed ($\sigma_c=0$, "D only", measured $\sigma_\zeta\simeq1.09$, below the threshold $\simeq1.19$) or lognormal with coefficient of variation $\sigma_c=4$ ("D + c", measured $\sigma_\zeta\simeq1.22$, above it).
Left: mutant biomass fraction vs serial dilution cycle (thin: histories, thick: mean, $\sigma_f=0.0075$). Right: tail log-ratio $\ell$ of the mutant over the resident for both $\sigma_f$.

## Commands (from the repository root, `JULIA_NUM_THREADS=1` is set by the driver)

    python pipelines/figS_randomC/run.py --fast      # default
    python pipelines/figS_randomC/run.py --full      # paper protocol
    python pipelines/figS_randomC/run.py --fast --skip-sim   # rebuild the figure from existing data

Chain: `sim/supp_R2_randomD_randomC_competition.jl` (shards, env vars `SUPP_RC_*`) -> `analysis/collect_supp_R2_randomD_randomC_competition.py` (collects shards into `*_combined`) -> `analysis/build_supp_R2_randomD_randomC_Dbelow_addC_figures.py` (writes `data/supporting/supp_R2_randomD_randomC_Dbelow_vs_addC_focused_{runs,trace}.csv` and the figure).
`analysis/launch_supp_R2_randomD_randomC_competition.py` is the generic launcher (smoke/pilot/full, shards) used for the archived runs; `run.py` calls the simulator directly.

## Outputs

- `data/sims/supp_R2_randomD_randomC_Dbelow_addC_fast_{shardNNof03,combined}/` (fast); `data/sims/supp_R2_randomD_randomC_Donly_v01_*` and `..._Dbelow_addC_v01_*` (full): `metadata.csv`, `manifest.csv`, `competition_runs.csv`, `competition_aggregated.csv`, `competition_trace_samples.csv`, `calibration_*.csv`.
- `data/supporting/supp_R2_randomD_randomC_Dbelow_vs_addC_focused_{runs,trace}.csv`, `figures/supp_R2_randomD_randomC_Dbelow_vs_addC_focused.{pdf,png}`.

## Protocol

| | fast | full (paper) |
|---|---|---|
| histories per condition | 12 | 50 |
| $N_{\rm pheno}$ | 101 | 201 |
| max cycles | 1.5e5 | 1e6 |
| min cycles / stop window / tail window | 2e4 / 5e3 / 2e4 | 5e4 / 1e4 / 5e4 |
| stopping | $\lvert\log$-ratio$\rvert>6$ over the stop window, after min cycles | same |
| trace step | 500 | 1000 |
| burn-in (initial biomass, calibration) | 5000 | 20000 |
| runs | one run, both $\sigma_c$ (seed 20260516, 3 shards) | two runs: $\sigma_c=0$ (seed 20260514) and $\sigma_c=4$ (seed 20260516), 10 shards each |

Environmental histories are pre-generated per ($\sigma_D,\sigma_c$, replicate) and shared by both $\sigma_f$; phenotype sampling uses a separate seed per run.
Fast runtime: about 3 minutes on 3 cores (about 30 MB of data). Full runtime: roughly 1 core-minute per 1e5 cycles at $N_{\rm pheno}=201$, i.e. a few core-hours per environment (each run stops at $|\ell|=6$ after about 5e4 to 1.1e5 cycles).

## Caveats

- The full-mode $\sigma_c=4$ run uses the single pair `1.205:4.0` instead of the archived triple `1.205:2.0;1.205:4.0;1.205:6.0` (only $\sigma_c=4$ enters the figure), so environmental/phenotype seeds differ from the archived data; the protocol is the same.
- Tail log-ratio magnitudes depend on the horizon and stopping rule (runs saturate near $\lvert\ell\rvert\simeq 6$); in fast mode the horizon is shorter and fewer histories are used, so the slower condition ($\sigma_f=0.004$, D only, $\ell\simeq-2.5$ instead of $\simeq-5.8$ in the paper) is not yet saturated. The sign (mutant eliminated with D only, mutant dominant with D + c) is the robust result.
- Dependence on $N_{\rm pheno}$ (quadrature of the beta distribution) is a numerical control; the paper uses 201.
