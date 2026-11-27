#!/usr/bin/env python3
from __future__ import annotations

import argparse
from glob import glob
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
DEFAULT_GLOB = ROOT / "data" / "sims" / "supp_R2_randomD_randomC_competition_v01_shard*of*"
DEFAULT_OUTDIR = ROOT / "data" / "sims" / "supp_R2_randomD_randomC_competition_v01_combined"


def safe_std(values: pd.Series) -> float:
    return float(values.std(ddof=1)) if len(values) > 1 else 0.0


def mean_true(values: pd.Series, target: str) -> float:
    return float((values == target).mean()) if len(values) else float("nan")


def read_table(path: Path, source_outdir: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    df["source_outdir"] = str(source_outdir)
    return df


def aggregate_calibration(rows: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["sigma_D", "sigma_c", "sigma_eff_predicted"]
    out = []
    for keys, group in rows.groupby(group_cols, sort=True, dropna=False):
        row = dict(zip(group_cols, keys))
        row.update(
            n_reps_completed=len(group),
            mean_sigma_eff_measured=group["sigma_eff_measured"].mean(),
            std_sigma_eff_measured=safe_std(group["sigma_eff_measured"]),
            mean_sigma_eff_measured_mean_norm=group["sigma_eff_measured_mean_norm"].mean(),
            mean_delta=group["mean_delta"].mean(),
            mean_std_delta=group["std_delta"].mean(),
            mean_std_logD=group["std_logD"].mean(),
            mean_std_logc=group["std_logc"].mean(),
            min_log10_biomass=group["min_log10_biomass"].min(),
        )
        out.append(row)
    return pd.DataFrame(out)


def aggregate_runs(runs: pd.DataFrame) -> pd.DataFrame:
    group_cols = ["sigma_D", "sigma_c", "sigma_f", "sigma_f_relative", "theory_f", "sigma_crit", "sigma_eff_predicted"]
    rows = []
    for keys, group in runs.groupby(group_cols, sort=True, dropna=False):
        row = dict(zip(group_cols, keys))
        row.update(
            n_reps_completed=len(group),
            mean_sigma_eff_measured=group["sigma_eff_measured"].mean(),
            std_sigma_eff_measured=safe_std(group["sigma_eff_measured"]),
            mean_completion_fraction=group["completion_fraction"].mean(),
            mean_final_cycle=group["final_cycle"].mean(),
            mean_final_logratio=group["final_logratio"].mean(),
            std_final_logratio=safe_std(group["final_logratio"]),
            mean_tail_logratio=group["tail_mean_logratio"].mean(),
            std_tail_logratio=safe_std(group["tail_mean_logratio"]),
            mean_tail_mutant_fraction=group["tail_mean_mutant_fraction"].mean(),
            std_tail_mutant_fraction=safe_std(group["tail_mean_mutant_fraction"]),
            mean_tail_t_s=group["tail_mean_t_s"].mean(),
            std_tail_t_s=safe_std(group["tail_mean_t_s"]),
            mean_empirical_sigma_D=group["empirical_sigma_D"].mean(),
            mean_empirical_sigma_eff_competition=group["empirical_sigma_eff_competition"].mean(),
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
    parser = argparse.ArgumentParser(description="Collect sharded R2 random-D random-c competition outputs.")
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
    calibration = []
    traces = []
    for shard_dir in shard_dirs:
        manifest_path = shard_dir / "manifest.csv"
        metadata_path = shard_dir / "metadata.csv"
        runs_path = shard_dir / "competition_runs.csv"
        calibration_path = shard_dir / "calibration_runs.csv"
        trace_path = shard_dir / "competition_trace_samples.csv"
        if not manifest_path.exists():
            raise SystemExit(f"Missing manifest: {manifest_path}")
        manifests.append(read_table(manifest_path, shard_dir))
        if metadata_path.exists():
            metadata.append(read_table(metadata_path, shard_dir))
        if runs_path.exists():
            runs.append(read_table(runs_path, shard_dir))
        if calibration_path.exists():
            calibration.append(read_table(calibration_path, shard_dir))
        if trace_path.exists() and not args.skip_trace:
            traces.append(read_table(trace_path, shard_dir))

    manifest = pd.concat(manifests, ignore_index=True)
    sort_cols = [col for col in ["global_index", "sigma_D", "sigma_c", "sigma_f", "rep"] if col in manifest.columns]
    manifest = manifest.sort_values(sort_cols)

    if args.require_complete:
        bad = manifest[manifest["status"] != "completed"]
        if not bad.empty:
            raise SystemExit(f"{len(bad)} manifest rows are not completed.")

    if not runs:
        raise SystemExit("No competition_runs.csv files were found.")
    runs_df = pd.concat(runs, ignore_index=True).drop_duplicates(["run_id"], keep="last")
    if "global_index" in manifest.columns and "global_index" not in runs_df.columns:
        runs_df = runs_df.merge(manifest[["run_id", "global_index"]], on="run_id", how="left")
    sort_cols = [col for col in ["global_index", "sigma_D", "sigma_c", "sigma_f", "rep"] if col in runs_df.columns]
    runs_df = runs_df.sort_values(sort_cols)

    if calibration:
        calibration_df = pd.concat(calibration, ignore_index=True)
        calibration_df = calibration_df.drop_duplicates(["calibration_id"], keep="last")
    else:
        calibration_df = pd.DataFrame()

    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(outdir / "manifest.csv", index=False)
    runs_df.to_csv(outdir / "competition_runs.csv", index=False)
    aggregate_runs(runs_df).to_csv(outdir / "competition_aggregated.csv", index=False)
    if not calibration_df.empty:
        calibration_df.to_csv(outdir / "calibration_runs.csv", index=False)
        aggregate_calibration(calibration_df).to_csv(outdir / "calibration_aggregated.csv", index=False)

    if metadata:
        metadata_df = pd.concat(metadata, ignore_index=True)
        metadata_df.to_csv(outdir / "metadata.csv", index=False)
        metadata_df.to_csv(outdir / "metadata_shards.csv", index=False)
    if traces:
        traces_df = pd.concat(traces, ignore_index=True)
        sort_cols = [col for col in ["run_id", "cycle"] if col in traces_df.columns]
        traces_df = traces_df.sort_values(sort_cols)
        traces_df.to_csv(outdir / "competition_trace_samples.csv", index=False)

    print(f"Read {len(shard_dirs)} shard directories.")
    print(f"Wrote {outdir}")
    print(f"Completed run rows: {len(runs_df)}/{len(manifest)}")
    if not calibration_df.empty:
        print(f"Calibration rows: {len(calibration_df)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
