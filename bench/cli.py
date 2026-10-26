"""`bench run <experiment>`: resolve the configs, then run the benchmark on Modal or print the plan."""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from bench import config as cfg
from bench import worker


def _git() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def build_job(args: argparse.Namespace) -> dict[str, Any]:
    config, experiment, cli_overrides = cfg.resolve(Path(args.experiment), args.set)
    return {
        "run_id": cfg.make_run_id(config),
        "spec_hash": config.spec_hash(),
        "experiment": str(args.experiment),
        "config": config.model_dump(),
        "overrides": {"experiment": experiment.overrides, "cli": cli_overrides},
        "tags": [*experiment.tags, *args.tag],
        "git": _git(),
    }


def _write_failed_manifest(job: dict[str, Any], error: str) -> None:
    """Record a launch failure, unless the worker already wrote its own manifest."""
    import boto3

    s3 = boto3.client("s3")
    key = f"runs/{job['run_id']}/manifest.json"
    if s3.list_objects_v2(Bucket=job["bucket"], Prefix=key).get("KeyCount"):
        return
    manifest = {**job, "status": "failed", "error": error, "finished_at": datetime.now(timezone.utc).isoformat()}
    manifest.pop("bucket")
    s3.put_object(Bucket=job["bucket"], Key=key, Body=json.dumps(manifest, indent=2).encode())


def cmd_run(args: argparse.Namespace) -> int:
    job = build_job(args)
    if args.dry_run:
        base = worker.bench_cmd(job["config"], worker.metadata(job))
        print(json.dumps({
            **job,
            "serve_cmd": worker.serve_cmd(job["config"]),
            "bench_cmds": [
                worker.level_cmd(base, c, worker.seed_for(job["config"]["workload"]["seed"], level, 0),
                                 (Path("results") / f"c{c}", "run=0.json"))
                for level, c in enumerate(job["config"]["workload"]["concurrency"])
            ],
        }, indent=2))
        return 0

    bucket = os.environ.get("BENCH_S3_BUCKET")
    if not bucket:
        print(json.dumps({"error": "BENCH_S3_BUCKET is not set"}))
        return 2
    job["bucket"] = bucket

    from bench import modal_app

    try:
        code = modal_app.launch(job)
    except Exception:
        error = traceback.format_exc()
        _write_failed_manifest(job, error)
        print(error, file=sys.stderr)
        code = 1
    print(json.dumps({"run_id": job["run_id"], "exit_code": code, "s3": f"s3://{bucket}/runs/{job['run_id']}/"}))
    return code


def main() -> None:
    parser = argparse.ArgumentParser(prog="bench")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run one experiment.")
    run.add_argument("experiment", help="Path to configs/experiments/<name>.yaml")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="Override a resolved value, for example vllm_args.max_num_seqs=256. Repeatable.")
    run.add_argument("--tag", action="append", default=[], help="Label for queries. Repeatable.")
    run.add_argument("--dry-run", action="store_true", help="Print the resolved job and commands. Run nothing.")
    args = parser.parse_args()
    sys.exit(cmd_run(args))


if __name__ == "__main__":
    main()
