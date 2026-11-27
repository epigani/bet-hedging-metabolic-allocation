# Fig. 4 -- many resources: strategies and local map

`figures/main_manyR_strategies.{pdf,png}`

Panels A, B are schemes (no data). The other panels:

| panel | content | simulator | table written by the pipeline |
|---|---|---|---|
| C | map of the homogeneous resident in $(\lambda_{\rm opt}\tau_0,\sigma_\zeta)$ (analytic curves) with the winners of four-genotype competitions (homogeneous / $\sigma_f$ / $\sigma_q$ / both; $M=5$, same mean allocation, no mutations) at random points | `sim/manyR_regime_competition.jl` | `data/supporting/manyR_competition_map_points.csv` |
| D | critical noise $\sigma_{\zeta,c}$ of now-or-later hedging versus $M$ (glycolytic and gluconeogenic lag): theory lines and rare-mutant ($\sigma_f$ only) invasion thresholds, logistic fit of the sign of the tail log-ratio against the imposed $\sigma_D$, converted to $\sigma_\zeta$ | `sim/manyR_symmetric_invasibility.jl` | `data/supporting/manyR_threshold_vs_M.csv` |
| E | effective number of prepared futures $\langle e^H\rangle$ of the evolved populations versus $\lambda_{\rm opt}\tau_0$ for several $M$ (joint evolution of $\bar\phi$, $\sigma_f$, $\sigma_q$ at $\sigma_\zeta=0.4$, $\sigma_q\le10$, start $\sigma_q=0.1$) | `sim/simulate_evolution.jl` (shared, `STAGE36_*` variables) | `data/supporting/manyR_prepared_futures.csv` |

Builder: `analysis/build_main_manyR_strategies_figure.py` (helpers: `analysis/build_main_manyR_q_figure.py`, `analysis/build_supp_manyR_regime_map.py`).
Pipeline helpers (plans, noise-coordinate map, job runner, tables): `pipelines/fig4/fig4_lib.py`.

## Commands (from the repository root, `JULIA_NUM_THREADS=1` is set by the driver)

```
python pipelines/fig4/run.py                 # --fast (default)
python pipelines/fig4/run.py --full --procs 12
python pipelines/fig4/run.py --only D        # one stage (C, D, E, comma separated); --force deletes the outputs of the stage first
python pipelines/fig4/run.py --figure-only   # rebuild the figure from the tables in data/supporting
```
`JULIA=/path/to/julia` selects the Julia executable (default `julia` in the `PATH`). Julia logs are in `data/logs/`, simulation outputs in `data/sims/manyR_*`.

## Noise coordinates
The simulators impose $\sigma_D=\mathrm{sd}(\log D)/\overline{\log D}$ (gamma law of $\log D$, fixed supply $c=10^{12}$); the figure and the theory use
$\sigma_\zeta=\mathrm{sd}(\delta)/\bar\delta$, $\delta=\log(1+c/N)$ on the stationary resident biomass map $N'=(N+c)/D$. The conversion
$\sigma_D\mapsto\sigma_\zeta$ is computed by direct simulation of that map (`fig4_lib.sigma_zeta_of_sigma_D`; cached tables
`data/supporting/manyR_sigmaD_to_sigma_zeta_map*.csv`). Panel C uses the $\sigma_\zeta$ measured in each run; panel D converts the fitted threshold.

## Protocols
Paper-scale (`--full`, Table of simulation settings of the paper; days of CPU, shard the runs with `--procs`):

* C: $M=5$, glycolytic lag, $\lambda^\star=1.1$, $\lambda_{\max}=2.85$, $\lambda_{\rm opt}=0.55$, $\tau_0=\lambda_{\rm opt}\tau_0/0.55$, $\bar\delta=2\lambda_{\rm opt}\tau_0$; 2 x 1024 scrambled Sobol points
  ($\lambda_{\rm opt}\tau_0$ log-uniform in $[0.25,8]$, $\sigma_\zeta$ uniform in $[0,2.5]$), $\sigma_f=0.03$, $\sigma_q=0.05$, `NPHENO` 101, uniform switches without self transitions, equal initial biomass, no mutation/pruning, $\le4\times10^4$ cycles,
  stop when one genotype holds $>0.999$ of the biomass for 300 cycles after $10^3$ cycles (otherwise "undecided", not drawn), $\log D\le600$. The four genotypes of a point share the environmental history; separate phenotype seed per run.
* D: $M=2,3,4,6,8$ / $16$ / $10,12,14$, both lag types, $\bar\delta=\log7$, $\tau_0=1$, 11 offsets of the imposed $\sigma_D$ around the theoretical $\sigma_{\zeta,c}$, 20 histories, mutant $\sigma_f=0.004$ at initial fraction $10^{-7}$, `NPHENO` 101,
  stop at $|\Delta\log{\rm ratio}|>6$ over 1500 cycles after $10^4$ cycles (max $2\times10^5$), tail window 5000, 400 bootstrap resamples.
* E: $M=5,8,12$, $\bar\delta=3.5$, $\sigma_D=0.4157$ ($\sigma_\zeta=0.4$), $\lambda_{\rm opt}\tau_0\in\{0.6,0.8,0.9,0.95,0.975,1,1.025,1.05,1.1,1.25,1.5,2\}$ ($M=12$ up to 1.1), 1-2 histories, $5\times10^5$ cycles (tail $2.5\times10^5$),
  `NPHENO` 101, $K=50$ lineages, mutations of $\bar\phi$, $\sigma_f$, $\sigma_q$ with steps $0.03$, $0.02$, $0.2$ (independent axes, $\tau_{\rm mut}=10$), relative pruning $10^{-12}$ and seeding $10^{-7}$, $\sigma_q\le10$.
  Seeds of the paper campaigns are not reproduced exactly (the plans are regenerated here); statistical results are.

## Fast mode (about 7 minutes on 3 processes when the machine is idle; what is reduced)
* C: 192 Sobol points (instead of 2048), $\le1.2\times10^4$ cycles, `NPHENO` 41, stop after 100 cycles above 0.999 (after 500); a run that reaches the maximum number of cycles is accepted when the leader holds more than 0.9 of the biomass (the slow
  homogeneous-wins region would otherwise stay "undecided"). Points near a boundary are more often mis-assigned than in the paper figure.
* D: $M=3,4,8,16$ (instead of $M=2$-$16$, 9 values), 6 values of $\sigma_\zeta$ around the theory (imposed $\sigma_D$ from the inverse map) x 6 histories, mutant $\sigma_f=0.03$ (not 0.004: a larger $\sigma_f$ shortens the time to resolve the sign of the
  selection coefficient), $\le10^4$ cycles, `NPHENO` 31, stop at $|\Delta\log{\rm ratio}|>5$ over 400 cycles, 100 bootstrap resamples. The numerical thresholds lie $\sim0.03$-$0.06$ above the theory (finite $\sigma_f$ and short runs); error bars are wider than in the paper.
  $M=2$ is not included: at $M=2$ a mutant with $\sigma_f\ge0.02$ is strongly penalized at all tested noise values (log-ratio $\approx-0.01$ per cycle at $\sigma_\zeta\approx1.8$ for $\sigma_f=0.04$), the threshold exists only for $\sigma_f\lesssim0.01$ (carbon) and
  for the gluconeogenic lag needs much smaller $\sigma_f$ and longer runs (the paper's $M=2$ point uses $\sigma_f=0.004$).
* E: $M=5,8,12$, $\lambda_{\rm opt}\tau_0\in\{0.8,1,1.25,1.5\}$ (12 values in the paper), 1 history, $2\times10^4$ cycles (tail from $1.2\times10^4$), `NPHENO` 21, $K=8$, mutation steps $\sigma_{m,\sigma_f}=0.04$, $\sigma_{m,\sigma_q}=0.5$ (accelerates
  the switch to the all-in state; in the paper runs the switch needs $10^4$-$2\times10^5$ cycles and slows down near threshold). The jump is resolved only between 1.0 and 1.25 (the paper shows it between 1.0 and 1.025); at $M=12$ the switch is still incomplete at $\lambda_{\rm opt}\tau_0=1.25$.

## Caveats
* Numerical controls matter (see the Supplement): `NPHENO` (a finite phenotype sample gives a rare mutant a bonus $\sim1/N_{\rm pheno}$), the lineage cap $K$, the mutation steps, the $\sigma_q$ cap (10) and the finite run length
  (near $\lambda_{\rm opt}\tau_0=1$ the switch to the all-in state takes up to $\sim2\times10^5$ cycles). Fast-mode values are not suitable for quantitative comparison with the theory.
* In the paper, gluconeogenic $M=2$ in panel D lies close to the boundary of the smooth branch; the paper reports a numerical threshold about 0.09 above the theoretical one.
