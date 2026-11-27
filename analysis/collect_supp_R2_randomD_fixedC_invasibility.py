#!/usr/bin/env python3
from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
SIMS = ROOT / "data" / "sims"


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect sharded rare-mutant invasibility outputs.")
    parser.add_argument("--prefix", default="supp_R2_randomD_fixedC_invasibility_v01_shard")
    parser.add_argument("--combined", default="supp_R2_randomD_fixedC_invasibility_v01_combined")
    parser.add_argument(
        "--source-dirs",
        nargs="*",
        default=None,
        help="Explicit data/sims directories to concatenate instead of globbing sharded directories from --prefix.",
    )
    args = parser.parse_args()

    if args.source_dirs:
        shard_dirs = []
        for source in args.source_dirs:
            path = Path(source)
            if not path.is_absolute():
                path = SIMS / path
            if not path.is_dir():
                raise SystemExit(f"Source directory not found: {path}")
            shard_dirs.append(path)
    else:
        shard_dirs = sorted(path for path in SIMS.glob(f"{args.prefix}*") if path.is_dir())
        if not shard_dirs:
            raise SystemExit(f"No shard directories found for prefix {args.prefix!r}")

    outdir = SIMS / args.combined
    outdir.mkdir(parents=True, exist_ok=True)

    tables = {
        "invasibility_runs.csv": [],
        "manifest.csv": [],
        "invasibility_trace_samples.csv": [],
    }
    metadata_written = False
    for shard in shard_dirs:
        for name in tables:
            path = shard / name
            if path.exists():
                table = pd.read_csv(path)
                table["source_outdir"] = shard.name
                tables[name].append(table)
        metadata = shard / "metadata.csv"
        if metadata.exists() and not metadata_written:
            shutil.copyfile(metadata, outdir / "metadata.csv")
            metadata_written = True

    for name, pieces in tables.items():
        if pieces:
            pd.concat(pieces, ignore_index=True).to_csv(outdir / name, index=False)

    runs_path = outdir / "invasibility_runs.csv"
    if runs_path.exists():
        runs = pd.read_csv(runs_path)
        dedupe_cols = ["sigma_zeta", "sigma_f_resident", "sigma_f_mutant", "rep"]
        if all(col in runs.columns for col in dedupe_cols):
            runs = runs.drop_duplicates(subset=dedupe_cols, keep="last")
            runs.to_csv(runs_path, index=False)
        group_cols = [
            "sigma_zeta",
            "sigma_f_resident",
            "sigma_f_mutant",
            "sigma_f_resident_relative",
            "sigma_f_mutant_relative",
            "theory_f",
            "sigma_crit",
        ]
        agg = (
            runs.groupby(group_cols, as_index=False)
            .agg(
                n_reps_completed=("winner_score", "size"),
                mean_completion_fraction=("completion_fraction", "mean"),
                mean_final_cycle=("final_cycle", "mean"),
                mean_final_delta_logratio=("final_delta_logratio", "mean"),
                std_final_delta_logratio=("final_delta_logratio", "std"),
                mean_tail_delta_logratio=("tail_mean_delta_logratio", "mean"),
                std_tail_delta_logratio=("tail_mean_delta_logratio", "std"),
                mean_tail_slope_delta_logratio=("tail_slope_delta_logratio", "mean"),
                mean_tail_mutant_fraction=("tail_mean_mutant_fraction", "mean"),
                mean_tail_t_s=("tail_mean_t_s", "mean"),
                mean_empirical_sigma_zeta=("empirical_sigma_zeta", "mean"),
                min_log10_total_b=("min_log10_total_b", "min"),
                mean_winner_score=("winner_score", "mean"),
                mutant_win_prob=("winner_score", lambda x: (x > 0).mean()),
                resident_win_prob=("winner_score", lambda x: (x < 0).mean()),
                unresolved_fraction=("winner_score", lambda x: (x == 0).mean()),
                mutant_threshold_fraction=("stopping_reason", lambda x: (x == "mutant_invasion_threshold").mean()),
                resident_threshold_fraction=("stopping_reason", lambda x: (x == "resident_resistance_threshold").mean()),
                max_cycles_fraction=("stopping_reason", lambda x: (x == "max_cycles").mean()),
                numerical_failure_fraction=("stopping_reason", lambda x: (x == "numerical_failure").mean()),
            )
            .fillna(0.0)
        )
        agg.to_csv(outdir / "invasibility_aggregated.csv", index=False)

    print(f"wrote {outdir}")


if __name__ == "__main__":
    main()
