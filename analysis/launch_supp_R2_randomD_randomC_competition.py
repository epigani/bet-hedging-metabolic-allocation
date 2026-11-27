#!/usr/bin/env python3
from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "sim" / "supp_R2_randomD_randomC_competition.jl"
LOGDIR = ROOT / "data" / "logs"


def parse_key_value(items: list[str]) -> dict[str, str]:
    parsed: dict[str, str] = {}
    for item in items:
        if "=" not in item:
            raise SystemExit(f"Expected KEY=VALUE for --env, got {item!r}")
        key, value = item.split("=", 1)
        key = key.strip()
        if not key:
            raise SystemExit(f"Empty environment key in {item!r}")
        parsed[key] = value
    return parsed


def main() -> int:
    parser = argparse.ArgumentParser(description="Launch R2 random-D random-c fixed-strategy competition simulations.")
    parser.add_argument("--mode", choices=["smoke", "pilot", "full"], default="smoke")
    parser.add_argument("--outdir", default="", help="Optional SUPP_RC_OUTDIR override.")
    parser.add_argument("--julia", default="julia", help="Julia executable.")
    parser.add_argument("--background", action="store_true", help="Run in the background and write a pid file.")
    parser.add_argument("--dry-run", action="store_true", help="Print the command and environment without running.")
    parser.add_argument("--no-trace", action="store_true", help="Disable competition_trace_samples.csv.")
    parser.add_argument("--save-trace", action="store_true", help="Force writing competition_trace_samples.csv.")
    parser.add_argument("--no-resume", action="store_true", help="Do not skip completed rows from an existing run table.")
    parser.add_argument("--shards", type=int, default=1, help="Launch N independent grid shards.")
    parser.add_argument("--shard-index", type=int, default=0, help="Launch only this 1-based shard index.")
    parser.add_argument(
        "--env",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Extra SUPP_RC_* environment override. Can be repeated.",
    )
    args = parser.parse_args()

    env = os.environ.copy()
    env["SUPP_RC_MODE"] = args.mode
    env["SUPP_RC_RESUME"] = "0" if args.no_resume else "1"
    if args.no_trace and args.save_trace:
        raise SystemExit("Use only one of --no-trace and --save-trace")
    if args.no_trace:
        env["SUPP_RC_SAVE_TRACE"] = "0"
    if args.save_trace:
        env["SUPP_RC_SAVE_TRACE"] = "1"
    if args.outdir:
        env["SUPP_RC_OUTDIR"] = args.outdir
    env.update(parse_key_value(args.env))

    cmd = [args.julia, "--project=.", str(SCRIPT.relative_to(ROOT))]
    shard_indices = [args.shard_index] if args.shard_index else list(range(1, args.shards + 1))
    if args.shards < 1:
        raise SystemExit("--shards must be >= 1")
    if any(i < 1 or i > args.shards for i in shard_indices):
        raise SystemExit("--shard-index must satisfy 1 <= index <= shards")

    launched: list[tuple[int, Path, Path]] = []
    for shard_index in shard_indices:
        shard_env = env.copy()
        shard_env["SUPP_RC_SHARD_COUNT"] = str(args.shards)
        shard_env["SUPP_RC_SHARD_INDEX"] = str(shard_index)
        if args.outdir and args.shards > 1 and not args.shard_index:
            suffix = f"_shard{shard_index:02d}of{args.shards:02d}"
            shard_env["SUPP_RC_OUTDIR"] = f"{args.outdir}{suffix}"

        shown_env = {k: shard_env[k] for k in sorted(shard_env) if k.startswith("SUPP_RC_")}
        print("Command:", " ".join(cmd))
        print("SUPP_RC environment:")
        for key, value in shown_env.items():
            print(f"  {key}={value}")

        if args.dry_run:
            continue

        if args.background:
            LOGDIR.mkdir(parents=True, exist_ok=True)
            if "SUPP_RC_OUTDIR" in shard_env:
                tag = shard_env["SUPP_RC_OUTDIR"]
            else:
                tag = (
                    "supp_R2_randomD_randomC_competition_v01"
                    if args.mode == "full"
                    else f"supp_R2_randomD_randomC_competition_v01_{args.mode}"
                )
                if args.shards > 1:
                    tag += f"_shard{shard_index:02d}of{args.shards:02d}"
            safe_tag = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in tag)
            log_path = LOGDIR / f"{safe_tag}.log"
            pid_path = LOGDIR / f"{safe_tag}.pid"
            with log_path.open("ab") as log_file:
                proc = subprocess.Popen(
                    cmd,
                    cwd=ROOT,
                    env=shard_env,
                    stdout=log_file,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
            pid_path.write_text(f"{proc.pid}\n")
            launched.append((proc.pid, log_path, pid_path))
        else:
            code = subprocess.run(cmd, cwd=ROOT, env=shard_env).returncode
            if code != 0:
                return code

    for pid, log_path, pid_path in launched:
        print(f"Started pid {pid}")
        print(f"Log: {log_path}")
        print(f"Pid: {pid_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
