# Fig. 5: many-resource evolution in four regions of the strategy map

Joint evolution of the mean allocation $f$ and of the phenotypic variabilities $\sigma_f$, $\sigma_q$ (independent mutations in $f$, $\sigma_f$, $\sigma_q$)
for $M=5$ resources, glycolytic lag, $\bar\delta=3.5$, in four parameter points of the strategy map of Fig. 4C
(coordinates $(\lambda_{\rm opt}\tau_0,\sigma_\zeta)$: neither $(0.8,0.4)$, all-in $(1.5,0.4)$, now-or-later $(0.7,1.6)$, mixed $(1.5,1.6)$).
The figure shows trajectories of the biomass-weighted variabilities $(\bar\sigma_f^B,\bar\sigma_q^B)$ (2x2 panels, one per region) from different initial conditions;
squares mark the start, circles the end.

## Commands (from the repository root)

```
python pipelines/fig5/run.py --fast      # default, about 3-5 min with 3 processes (measured 4.3 min on a heavily loaded machine)
python pipelines/fig5/run.py --full      # paper-scale protocol (32 runs x ~2-3.5 h each on one core)
python pipelines/fig5/run.py --full --plan-only   # only write the plan table
```
Options: `--jobs N` (concurrent Julia processes, default 3), `--force` (re-run existing run directories), `--no-figure`.
`JULIA=/path/to/julia` selects the Julia executable (default `julia` in the PATH).

Chain: plan -> `sim/simulate_evolution.jl` (configured through `STAGE36_*` environment variables, `JULIA_NUM_THREADS=1`; one run per region,
initial condition and replicate) -> `analysis/build_main_fig5_evolution_figure.py --prepare` (uses `analysis/analyze_supp_manyR_fq_both_evolution.py:snapshots`)
-> figure.

## Outputs

- `data/sims/<prefix>__M5_<region>_<init>_rep<k>/`: `metadata.csv`, `manifest.csv`, `raw_sigmazeta_*.csv` (all genotypes at every `print_step` cycles), `trace_*`, `final_state_*`, `sigmaonly_dynamics_summary.csv`
  (`<prefix>` = `fast_fig5` or `supp_manyR_fig5_long_v01`).
- `data/supporting/<prefix>_plan.csv`: the full parameter table (seeds, $\tau_0$, $\sigma_D$, initial state, mutation steps, `NPHENO`, lineage cap, cycles, tail).
- `data/supporting/<prefix>_trajectories.csv`: $\bar\sigma_f^B,\bar\sigma_q^B$, mean $f$ per snapshot.
- `data/supporting/<prefix>_tail_runs.csv`: tail means, tail drifts, lineage entropy $e^H$ per run.
- `figures/main_fig5_evolution.{pdf,png}`.

## Protocol

Common to both modes: $M=5$, transitions $w_{a|b}=1/(M-1)$ ($a\ne b$), random dilution $D$ with gamma-distributed $\log D$ of mean $\bar\delta=3.5$ and constant supply $c$,
$\lambda_m=2.85$, $\lambda_s=1.1$, carbon-source (glycolytic) lag, $\tau_0$ solved from $\lambda_{\rm opt}\tau_0$ at $\bar\delta=3.5$ ($0.942761,\,2.386364,\,0.795455,\,2.386364$ in the order of the regions above),
raw dilution noise $\sigma_D=0.4157$ ($\sigma_\zeta=0.4$) or $1.6658$ ($\sigma_\zeta=1.6$), initial mean $f=f_{\rm opt}$ of the homogeneous resident, Beta phenotype distribution,
relative pruning (log threshold $-12$), relative seeding $10^{-7}$, $\sigma_q\le10$, mutations in $\phi$, $\sigma_f$, $\sigma_q$ on independent axes.

|                              | `--full` (paper, `supp_manyR_fig5_long_v01`) | `--fast` (`fast_fig5`) |
|------------------------------|----------------------------------------------|------------------------|
| initial conditions $(\sigma_f,\sigma_q)$ | $(0.01,0.1),(0.15,0.1),(0.01,3),(0.15,3)$ | $(0.01,0.1),(0.15,3)$ |
| replicates per initial condition | 2 (8 histories per region, 32 runs) | 1 (8 runs) |
| cycles (tail)                | $5\times10^5$ ($2.5\times10^5$)              | $1.5\times10^4$ ($7.5\times10^3$) |
| `NPHENO`                     | 101                                          | 31 |
| mutation steps $\sigma_{m,\phi},\sigma_{m,\sigma_f},\sigma_{m,\sigma_q}$ | 0.03, 0.02, 0.2 | 0.03, 0.08, 0.5 |
| mutant introduced every $\tau_{\rm mut}$ cycles | 10 | 3 |
| lineage cap $K$              | 50                                           | 30 |
| snapshot interval            | 1000 cycles                                  | 100 cycles |
| seeds                        | 20261130 + 100 (region) + 10 (init) + rep    | same |

## Runtime

Fast: about 3-5 min wall time for 8 runs with 3 processes (50-110 s per run). Full: 2-3.5 h per run on one core (neither / now-or-later about 1.7 h, all-in / mixed about 3.4 h), 32 runs; run them on a cluster (`--jobs` = number of cores).

## What is reduced / not converged in fast mode

- The runs are 30 times shorter than the paper runs, so they are **not** converged to the evolutionary endpoints: the tails are still drifting
  (see `drift_*` in the tail table; e.g. $\bar\sigma_q^B$ in the all-in and mixed regions fluctuates by tens of percent in the tail) and the lineage population is dominated by a few lineages that have not reached mutation-selection balance.
  The qualitative separation between regions (low-low for neither, $\bar\sigma_f^B\sim0.1$ with small $\bar\sigma_q^B$ for now-or-later,
  large $\bar\sigma_q^B$ with small $\bar\sigma_f^B$ for all-in, both large for mixed) is the trend to look at, not the endpoint values.
- To make the trajectories move in 15000 cycles the mutation steps in $\sigma_f$, $\sigma_q$ and the mutation rate are larger than in the paper. This changes the speed
  and the width of the stationary cloud of lineages (mutation-step artifact: a larger $\sigma_{m,\sigma_f}$ biases the floor of $\bar\sigma_f^B$ upward;
  in the neither region the fast runs reach $\bar\sigma_f^B\sim10^{-3}$ - $4\times10^{-3}$ and $\bar\sigma_q^B\approx0.05$, the paper runs $\bar\sigma_q^B\approx0.02$).
- `NPHENO=31` instead of 101 and $K=30$ instead of 50 make the phenotype quadrature coarser and the lineage space smaller (numerical-control dependence, notably near the
  $\sigma_f\to0$ boundary and for the sub-dominant lineages).
- Only one history per initial condition: no estimate of the history-to-history scatter.

## Known caveats

- The result depends on the numerical controls ($\sigma_q$ cap = 10, mutation steps, `NPHENO`, lineage cap); the cap at $\sigma_q=10$ is visible as the endpoint plateau of the all-in and mixed regions.
- The values of $\sigma_D$ for the target $\sigma_\zeta$ are stored in `run.py` (solved once on the stationary resident biomass map); the column `sigma_zeta_target` of the plan is the target, not a measured value.
