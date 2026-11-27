# figS_map: regime map for M > 2 and critical noise variance

Two analytic supplementary figures (no simulations, no input data).

- `figures/supp_manyR_regime_map` (S4): local stability map of the homogeneous resident for $M>2$ resources in the plane $(x,\sigma_\zeta)$, with $x=\lambda_{\rm opt}\tau_0$ (glycolytic lag, thresholds $x=1$, $\sigma_\zeta^2 x=1$) and $x=\lambda_{\rm opt}\tau_0/r^{\rm opt}$ (gluconeogenic lag, thresholds $x=2$, $\sigma_\zeta^2 x=2$). Four regions: neither block, only the now-or-later block, only the all-in block, both. Builder: `analysis/build_supp_manyR_regime_map.py` (its `draw_map(...)` is imported by `analysis/plot_supp_manyR_regime_gneo.py` and the Fig. 4 builder; interface unchanged).
- `figures/critical_variance` (S3): critical growth-factor variance $\sigma_{\zeta,{\rm crit}}^2$ versus mean log growth factor $\bar\delta$ for glycolytic ($\theta=1$) and gluconeogenic ($\theta=2$) lag, from the closed forms of the supplement ($\lambda_{\max}=2.85$, $\lambda_*=1.1$, $\tau_0=1$). Builder: `analysis/figS_critical_variance.py` (ported from the notebook cells of `supporting.ipynb`); also writes `data/supporting/critical_variance_theta_comparison.csv`.

Commands (from the repository root):

    python pipelines/figS_map/run.py --fast     # or --full: identical, analytic

Runtime: a few seconds. Nothing is reduced in `--fast`.

Caveats: the regime map in the paper is analytic only; simulation points from the regime-competition runs are not overlaid in the final PDF (they appear in other figures, e.g. `plot_supp_manyR_regime_gneo.py`).
