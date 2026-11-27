# Supplementary Fig. S5: evolved variability does not depend on the supply of mutations (`supp_R2_ci_regimes`)

Two resources, random dilution ($\sigma_D=1.5$, mean $\log D=\log 7$), fixed supply, carbon-source lag, one-axis mutations in $(f,\sigma_f)$
(f-mutation with probability 0.25, step $0.01$; $\sigma_f$-mutation step $0.0025$), start at $\sigma_f=0.03$, lineage cap 50, relative pruning $10^{-12}$,
relative seeding $10^{-7}$. A mutant is introduced on average every $\tau_{\rm mut}=10$ (strong interference), $10^3$ (weak), $4\times10^4$ cycles (rare mutations).

Panels A-C: relative abundance of every lineage in a window containing four successive takeovers (one replicate per regime, colour $\sigma_f$).
D: biomass-weighted $\bar\sigma_f^B$ versus serial dilution cycle $d$. E: trajectories in $(\bar f,\bar\sigma_f^B)$ from different initial conditions.
Claim: all regimes relax to the same $\bar\sigma_f^B\approx 0.01$, $\bar f\approx f_{\rm opt}=0.5207$; the mutation supply only sets how fast.

## Commands (from the repository root)

    python pipelines/figS_ci/run.py              # --fast (default)
    python pipelines/figS_ci/run.py --full       # paper-scale (see below)
    python pipelines/figS_ci/run.py --skip-sim   # tables + figure from existing data/sims

Steps: `pipelines/figS_ci/launch_ci_regimes.py` (Julia runs of the shared `sim/simulate_evolution.jl`, configured by `STAGE36_*` variables, one single-thread process per run, `--jobs` concurrent; finished runs are skipped on restart)
-> `analysis/collect_supp_ci_regimes.py` (reads the raw lineage tables in chunks; writes `data/supporting/supp_R2_ci_regimes_{runs,series,windows}.csv`)
-> `analysis/build_supp_ci_regimes_figure.py` (writes `figures/supp_R2_ci_regimes.{pdf,png}`; accepts any subset of the runs, missing panels are left empty).
`launch_ci_regimes.py --set {main,initcond,initcond_rare_long,extra,succ_long,kfixed,kfixed_long}` also contains the control campaigns of the supplement (strictly successional protocol, fixed number $K$ of undecided mutants, lineage cap 200) that are not part of this figure.

## Fast mode

Outputs `data/sims/supp_R2_ci_regimes_fast_*` (9 runs, ~41 MB). Measured wall time 17 min on 3 processes with a heavily loaded machine (about 8 other jobs running); expected 8-12 min on an idle machine.

| | paper-scale | fast |
|---|---|---|
| replicates per regime (A-D) | 3 | 1 |
| cycles, strong / weak / rare | 1.5M / 3M / 4M | 60k / 180k / 2M |
| initial conditions (E) | 4: $(f_0,\sigma_{f,0})\in\{0.5,0.6\}\times\{0.03,0.004\}$ | 2: $(0.5,0.03)$, $(0.6,0.004)$ |
| cycles of the IC runs, strong / weak / rare | 2M / 4M / 30M | 40k / 120k / 1.5M |
| phenotype quadrature `NPHENO` | 201 | 51 |

Everything else (mutation kernel, pruning, seeding, cap, $\sigma_D$, saving every 500 cycles) is identical.

## What is NOT converged in fast mode (be careful when reading the fast figure)

* $\bar\sigma_f^B$ is still decreasing at the end of every run (fast: 0.017-0.021 at the end vs. $\approx0.008$-$0.01$ at paper scale). The panel D ordering strong < weak < rare in time is reproduced, the common endpoint is not reached. The figure carries a footnote "reduced-protocol run (not converged)".
* Panel E: only the start from $(0.5,0.03)$ shows the descent in $\sigma_f$. The start from $(0.6,0.004)$ has barely moved in $f$ (final $\bar f\approx0.565$, $0.585$, $0.598$ for strong, weak, rare, versus $f_{\rm opt}=0.5207$) and not at all in $\sigma_f$, so convergence from different initial conditions to a common point is NOT demonstrated by the fast data, only by the full run.
* With a single replicate, the takeover window of panels A-C is chosen from the first four takeovers of that run; in the rare regime the number of takeovers in 2M cycles is small and the window can be less clean.
* `NPHENO=51` instead of 201 is a quadrature reduction for speed, not tested against 201 for this figure (the paper-scale runs use 201); it may bias small-$\sigma_f$ numbers slightly.

## Full mode

`run.py --full` launches `main` (9 runs), `initcond` restricted to the strong/weak regimes (8 runs) and `initcond_rare_long` (4 runs of 30M cycles), i.e. 21 runs, with seeds and `STAGE36_*` settings identical to the paper-scale campaign (checked against the `metadata.csv` of the 41 original runs). Cost on one core (from the original campaign): ~3 h for a strong-interference run (1.5M cycles, ~130 cycles/s), ~6 h for a weak one (3M), ~2 h for a rare one (4M, ~500 cycles/s), ~33 h for each 30M-cycle rare IC run; total roughly 10 CPU-days. Raw tables reach ~1 GB for the 30M-cycle runs (not kept in the repository; the collector reduces them to ~MB tables).

## Caveats

Numerical controls that matter here (see supplement): $\sigma_{m,\sigma_f}=0.0025$ (sets the resolution of the evolved $\sigma_f$), `NPHENO`, relative seeding $10^{-7}$, pruning $10^{-12}$, lineage cap 50 (raising it to 200 was checked separately), finite run length (convergence is slow for rare mutations).
