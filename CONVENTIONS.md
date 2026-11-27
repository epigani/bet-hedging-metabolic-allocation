# Conventions of this repository (read before editing)

Code only. Nothing generated is committed (`data/` and `figures/` are git-ignored).

Layout
- `src/`            Julia package `EvoPhenotypes` (model, simulator core). Shared, do not edit without need.
- `sim/`            Julia simulators (one script per kind of simulation; configured through environment variables or CLI). `sim/common.jl` and `sim/simulate_evolution.jl` (evolution simulator) are shared.
- `analysis/`       Python: analysis of simulation outputs and figure builders (matplotlib + seaborn). `ROOT = Path(__file__).resolve().parents[1]` is the repository root.
- `pipelines/<id>/` one directory per figure of the paper with `run.py` (`--fast` default, `--full`) and `README.md`.
- `data/sims/<run>` simulation outputs (DrWatson `datadir("sims", ...)`), `data/supporting/` intermediate tables, `figures/` final figures (PDF + PNG, written by the builders).

Modes
- `--fast`: reduced grids/cycles/replicates, must finish in about 10 minutes on 4 cores and give qualitatively the same figure.
- `--full`: the paper-scale protocol (days of CPU on a cluster); parameters must be copied from the metadata of the real runs; it need not be executed in tests, but the commands must be correct and complete.

Rules
- No absolute paths (/Volumes/..., /Users/...), no reference to the old repository layout (`paper/`, `figure_data/`, `reports/`, `notebooks/`, `logs/`).
- Julia is run as `julia --project=<repo root> sim/<script>.jl` with `JULIA_NUM_THREADS=1`; Python is run from the repository root.
- Intermediate files go to `data/` and figures to `figures/` only.
