#!/usr/bin/env python3
from __future__ import annotations

import argparse
from glob import glob
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GLOB = ROOT / "data" / "sims" / "supp_R2_randomD_fixedC_competition_v03_shard*of*"
DEFAULT_OUTDIR = ROOT / "data" / "sims" / "supp_R2_randomD_fixedC_competition_v03_combined"


def safe_std(values: pd.Series) -> float:
    return float(values.std(ddof=1)) if len(values) > 1 else 0.0


def mean_true(values: pd.Series, target) -> float:
    return float((values == target).mean()) if len(values) else float("nan")


def read_table(path: Path, source_outdir: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["source_outdir"] = str(source_outdir)
    return df


def aggregate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["sigma_f", "sigma_f_relative", "sigma_zeta", "theory_f", "sigma_crit"]
    rows = []
    for keys, group in runs.groupby(group_cols, sort=True, dropna=False):
        row = dict(zip(group_cols, keys))
        row.update(
            n_reps_completed=len(group),
            mean_completion_fraction=group["completion_fraction"].mean(),
            mean_final_cycle=group["final_cycle"].mean(),
            mean_final_logratio=group["final_logratio"].mean(),
            std_final_logratio=safe_std(group["final_logratio"]),
            mean_tail_logratio=group["tail_mean_logratio"].mean(),
            std_tail_logratio=safe_std(group["tail_mean_logratio"]),
            mean_final_mutant_fraction=group["final_mutant_fraction"].mean(),
            mean_tail_mutant_fraction=group["tail_mean_mutant_fraction"].mean(),
            std_tail_mutant_fraction=safe_std(group["tail_mean_mutant_fraction"]),
            mean_tail_t_s=group["tail_mean_t_s"].mean(),
            std_tail_t_s=safe_std(group["tail_mean_t_s"]),
            mean_empirical_sigma_zeta=group["empirical_sigma_zeta"].mean(),
            min_log10_total_b=group["min_log10_total_b"].min(),
            mean_winner_score=group["winner_score"].mean(),
            mutant_win_prob=(group["winner_score"] > 0).mean(),
            resident_win_prob=(group["winner_score"] < 0).mean(),
            mutant_threshold_fraction=mean_true(group["stopping_reason"], "mutant_logratio_threshold"),
            resident_threshold_fraction=mean_true(group["stopping_reason"], "resident_logratio_threshold"),
            max_cycles_fraction=mean_true(group["stopping_reason"], "max_cycles"),
            numerical_failure_fraction=mean_true(group["stopping_reason"], "numerical_failure"),
        )
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description="Collect sharded R2 random-D fixed-c competition outputs.")
    parser.add_argument("--input-glob", default=str(DEFAULT_GLOB))
    parser.add_argument("--outdir", default=str(DEFAULT_OUTDIR))
    parser.add_argument("--skip-trace", action="store_true", help="Do not concatenate competition_trace_samples.csv.")
    parser.add_argument("--require-complete", action="store_true", help="Fail if any manifest row is not completed.")
    args = parser.parse_args()

    shard_dirs = [Path(p) for p in sorted(glob(args.input_glob))]
    if not shard_dirs:
        raise SystemExit(f"No shard directories matched {args.input_glob!r}")

    manifests = []
    metadata = []
    runs = []
    traces = []
    for shard_dir in shard_dirs:
        manifest_path = shard_dir / "manifest.csv"
        metadata_path = shard_dir / "metadata.csv"
        runs_path = shard_dir / "competition_runs.csv"
        trace_path = shard_dir / "competition_trace_samples.csv"
        if not manifest_path.exists():
            raise SystemExit(f"Missing manifest: {manifest_path}")
        manifests.append(read_table(manifest_path, shard_dir))
        if metadata_path.exists():
            metadata.append(read_table(metadata_path, shard_dir))
        if runs_path.exists():
            runs.append(read_table(runs_path, shard_dir))
        if trace_path.exists() and not args.skip_trace:
            traces.append(read_table(trace_path, shard_dir))

    manifest = pd.concat(manifests, ignore_index=True)
    if "global_index" in manifest.columns:
        manifest = manifest.sort_values(["global_index", "sigma_f", "sigma_zeta", "rep"])
    else:
        manifest = manifest.sort_values(["sigma_f", "sigma_zeta", "rep"])

    if args.require_complete:
        bad = manifest[manifest["status"] != "completed"]
        if not bad.empty:
            raise SystemExit(f"{len(bad)} manifest rows are not completed.")

    if not runs:
        raise SystemExit("No competition_runs.csv files were found.")
    runs_df = pd.concat(runs, ignore_index=True)
    manifest_cols = ["run_id", "global_index"]
    if all(col in manifest.columns for col in manifest_cols) and "global_index" not in runs_df.columns:
        runs_df = runs_df.merge(manifest[manifest_cols], on="run_id", how="left")
    sort_cols = [col for col in ["global_index", "sigma_f", "sigma_zeta", "rep"] if col in runs_df.columns]
    runs_df = runs_df.sort_values(sort_cols)
    runs_df = runs_df.drop_duplicates(["run_id"], keep="last")

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(outdir / "manifest.csv", index=False)
    runs_df.to_csv(outdir / "competition_runs.csv", index=False)
    aggregate_runs(runs_df).to_csv(outdir / "competition_aggregated.csv", index=False)

    if metadata:
        pd.concat(metadata, ignore_index=True).to_csv(outdir / "metadata_shards.csv", index=False)
    if traces:
        traces_df = pd.concat(traces, ignore_index=True)
        sort_cols = [col for col in ["run_id", "cycle"] if col in traces_df.columns]
        traces_df = traces_df.sort_values(sort_cols)
        traces_df.to_csv(outdir / "competition_trace_samples.csv", index=False)

    print(f"Read {len(shard_dirs)} shard directories.")
    print(f"Wrote {outdir}")
    print(f"Completed run rows: {len(runs_df)}/{len(manifest)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
