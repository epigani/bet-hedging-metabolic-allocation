# fig3: two-resource evolution (main Fig. 3)

Coevolution of the mean allocation $\bar f$ and the phenotypic variability $\sigma_f$ for $M=2$ resources, random dilution $D$ (gamma-distributed $\log D$, mean $\log 7$), constant supply, one-axis mutations (a mutation changes either $f$, with probability 0.25, or $\sigma_f$).

- Panels A, B: trajectories in the plane (mean allocation $\bar f$, biomass-weighted variability $\bar\sigma_f^B$) from different initial conditions, at dilution noise $\sigma_D=0.8$ (below threshold) and $1.4$ (above). Squares: start, dots: end, dashed line: $f_{\rm opt}$.
- Panel C: tail variability $\bar\sigma_f^B$ versus imposed dilution noise $\sigma_D$ (replicates as grey dots, mean $\pm$ s.e.m.); dashed line: theoretical threshold $\sigma_{D,\rm crit}\simeq1.32$, obtained by converting $\sigma_{\zeta,c}=1.193$ with the resident map $\sigma_D\mapsto\sigma_\zeta$.

## Commands (from the repository root)

    python pipelines/fig3/run.py --fast          # default, reduced
    python pipelines/fig3/run.py --full          # paper protocol (days of CPU)
    python pipelines/fig3/run.py --full --shard 3/64 --jobs 1   # one slice (cluster); then, once all slices exist, run --full --no-sim
    python pipelines/fig3/run.py --fast --dry-run               # list the cases

Steps: `analysis/make_sigmaD_zeta_map.py` (map $\sigma_D\to\sigma_\zeta$, deterministic Monte Carlo, ~40 s, written once) -> Julia runs `sim/simulate_evolution.jl` configured through `STAGE36_*` variables -> collection into light tables -> `analysis/build_main_R2_evolution_figure.py`.

Outputs
- runs: `data/sims/main_R2_evolution_{fast,full}_*` (logs in `data/logs/`)
- tables: `data/supporting/main_R2_evolution_{fast,full}_{trajectories.csv.gz,endpoints.csv,plan.csv}`, `data/supporting/supp_manyR_sigmaD_to_sigma_eff_map.csv`
- figure: `figures/main_R2_evolution.{pdf,png}` (the builder can be re-run alone: `python analysis/build_main_R2_evolution_figure.py --tag fast|full`)

## Protocols

Full (paper; all parameters from the metadata of the original runs; 64 runs of 2e6-4e6 cycles, about 6-9 CPU hours each when 11 run in parallel):
- long runs: $\sigma_D\in\{0.8,1.1,1.15,1.2,1.25,1.3,1.4,1.6\}$, 5 replicates, $4\times10^6$ cycles, start at $f_{\rm opt}=0.5207$ with $\sigma_f=0.03$, tail window = last $8\times10^5$ cycles;
- initial-condition runs at $\sigma_D=0.8,1.4$: $f_0\in\{0.5,f_{\rm opt},0.6\}$, $\sigma_{f,0}\in\{5\times10^{-4},2\times10^{-3}\}$ ($4\times10^6$ cycles) and $\{10^{-2},3\times10^{-2}\}$ ($2\times10^6$ cycles);
- settings: one mutation every 10 cycles on average, mutation steps $\sigma_{m,\phi}=0.01$, $\sigma_{m,\sigma_f}=0.0025$, 201 phenotype quadrature points (beta distribution), at most 50 lineages, relative pruning (threshold $\log$-abundance $-12$), relative seeding $10^{-7}$, carbon-source lag ($\lambda_m=2.85$, $\lambda_s=1.1$, $\tau_0=1$), $\log D$ mean $\log 7$.

Fast (about 3 min per run, ~10-12 min in total with 3 processes on a quiet machine; up to ~20 min when the machine is heavily loaded): 10 runs of $2\times10^5$ cycles, 1 replicate.
- long runs only at $\sigma_D\in\{0.8,1.2,1.4,1.6\}$ (panel C has 4 points, no error bars), starting at $f_{\rm opt}$ with $\sigma_f=0.01$ (paper: 0.03);
- panels A, B: 4 initial conditions each ($(f_0,\sigma_{f,0})=(f_{\rm opt},0.01)$, $(0.5,5\times10^{-4})$, $(0.6,5\times10^{-4})$, $(0.6,10^{-2})$);
- numerical controls changed to make short runs informative and cheap: one mutation per cycle on average (paper: one per 10), mutation steps $\sigma_{m,\phi}=0.03$ and $\sigma_{m,\sigma_f}=0.005$ (paper: 0.01, 0.0025), new mutants seeded at relative abundance $10^{-4}$ (paper: $10^{-7}$), 61 phenotype points (paper: 201), at most 20 lineages (paper: 50).

## Caveats

- Fast mode is qualitative only. $\bar f$ relaxes to $f_{\rm opt}$ (within about $\pm5\times10^{-3}$, set by the larger $f$ step) and $\sigma_f$ relaxes from 0.01 to a $\sigma_D$-dependent level (about $1\times10^{-3}$ at 0.8, rising to $\sim10^{-2}$ at 1.6, to be compared with $7\times10^{-4}$ and $10^{-2}$ in the paper), but the endpoint variability (panel C) is not converged and its scale depends on the enlarged $\sigma_f$ step (it is a numerical floor, not a biological prediction): in the paper runs the growth of $\sigma_f$ above the threshold from $\sigma_{f,0}\sim5\times10^{-4}$ takes about $2\times10^6$ cycles and the tail is evaluated after $3.2\times10^6$. The accelerated mutation supply also changes the clonal-interference regime. Near-threshold points ($\sigma_D\sim1.2$-$1.3$) converge slowest and are the most affected; trajectories started at $5\times10^{-4}$ remain almost flat in fast mode.
- Results depend on numerical controls (`NPHENO`, lineage cap, mutation step $\sigma_{m,\sigma_f}$, relative seeding, pruning threshold, finite run length); the transition location in the simulations is not a sharp threshold at finite time.
- The legacy simulator variable `STAGE36_SIGMA_ZETA_VALUES` (and the column `sigma_zeta` of the run summaries) holds the imposed $\sigma_D$, not the measured $\sigma_\zeta$.
