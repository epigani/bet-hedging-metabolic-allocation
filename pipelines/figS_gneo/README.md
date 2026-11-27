# figS_gneo: supp_manyR_regime_gneo

Supplementary figure: numerical regions of the gluconeogenic lag, M = 5 resources. Four panels (symmetric, mildly, strongly and extremely asymmetric circulant
transitions, probabilities of the switch b -> b+1..b+4 shown in the flask insets). Each point is a fixed-strategy competition of four genotypes with the same
mean allocation: homogeneous (H), now-or-later only (F, sigma_f = 0.02), all-in only (Q, sigma_q = 0.05), both (B). Points are placed on the plane
(lambda_opt tau_0 / r_opt, sigma_zeta) (Sobol, log-uniform in x in [0.5, 12], uniform in sigma_zeta in [0, 2.5]) and coloured by the winner; the analytic regions
(neither / now-or-later / all-in / both) are drawn behind the points. sigma_D is chosen by inverting the resident-biomass map sigma_D -> sigma_zeta; the
figure uses the sigma_zeta measured on each run's environment history.

## Commands (from the repository root)

    python pipelines/figS_gneo/run.py            # --fast (default)
    python pipelines/figS_gneo/run.py --full     # paper protocol; --jobs N = concurrent Julia processes (default 8)
    python pipelines/figS_gneo/run.py --plot-only [--full]   # rebuild the figure from existing data

Steps: `sim/supp_manyR_sigmaD_zeta_map.jl` (map sigma_D -> sigma_zeta) -> `analysis/build_supp_manyR_regime_gneo_plan.py` (plan CSV per panel/batch) ->
`sim/supp_manyR_regime_competition_gneo.jl` (competition, one process per shard) -> shards collected in `data/sims/<prefix>_<tag>_v01_b001_combined` ->
`analysis/plot_supp_manyR_regime_gneo.py`.

Outputs: `figures/supp_manyR_regime_gneo.{pdf,png}`, `data/supporting/supp_manyR_regime_gneo_points.csv` (one row per point), plans and the sigma_D map in
`data/supporting/`, runs in `data/sims/supp_manyR_regime_gneo_{fast,final}_<tag>_v01_b00N_{shardIIofNN,combined}`. Prefix `..._fast` for --fast, `..._final` for --full.

## Fast vs full

| | fast | full (paper) |
|---|---|---|
| points per panel | 128 (first 128 Sobol points of the paper set) | 2048 (2 batches x 1024) |
| maximum cycles | 8000 | 40000 |
| shards / processes | 12 shards, 3 concurrent | 8 batches x 4 shards, `--jobs` concurrent |
| map sigma_D -> sigma_zeta | 2e5 steps per cell | 1e6 steps per cell |
| runtime | about 8 min on 3 cores | CPU-days (about 8200 runs, up to 40000 cycles each) |

Common to both: M = 5, gluconeogenic lag, lambda_opt = 0.55 (f_opt = 0.38), lambda* = 1.1, lambda_max = 2.85, sigma_f = 0.02, sigma_q = 0.05, NPHENO = 101 (beta in f,
Dirichlet in q), random D (gamma in log D, cap log D <= 600), constant c_0 = 1e12, equal initial biomass, no mutations, no pruning, no lineage cap, dominance stop
(largest fraction > 0.999 for 300 consecutive cycles after at least 1000 cycles; otherwise "undecided", not plotted).

Transition probabilities pi (b -> b+1..b+4): sym 1/4 each; circ (0.5, 0.25, 0.15, 0.1); circ2 (0.7, 0.15, 0.1, 0.05); circ4 (0.8, 0.1, 0.06, 0.04).
Seeds: environment seed 70000000 + 10 i + 1 (shared by the four genotypes of a point), phenotype seed 80000000 + 10 i + 1.

## Caveats

- In fast mode fewer points and the 8000-cycle cap leave more undecided points near the boundaries (slow competitions), which are not drawn; the boundaries themselves
  are only visible as a change of colour of the scatter, with the noise of 128 points per panel.
- Winners near the boundaries depend on the numerical controls (NPHENO, sigma_f, sigma_q, finite horizon): small sigma_f, sigma_q make F and Q lose to H or B close to the
  analytic boundary (second order in the variabilities), so a few "wrong-side" points are expected also in the full figure.
- The analytic all-in boundary for asymmetric transitions (`x_star` in the builder) is second order in the spread of q.
