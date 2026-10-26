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

from bench import analysis
from bench import config as cfg
from bench import worker


def _git() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def build_job(args: argparse.Namespace, now: datetime | None = None) -> dict[str, Any]:
    config, experiment, cli_overrides = cfg.resolve(Path(args.experiment), args.set)
    return {
        "run_id": cfg.make_run_id(config, now),
        "spec_hash": config.spec_hash(),
        "experiment": str(args.experiment),
        "config": config.model_dump(),
        "overrides": {"experiment": experiment.overrides, "cli": cli_overrides},
        "tags": [*experiment.tags, *args.tag],
        "objective": experiment.objective.model_dump(),
        "evals": experiment.evals.model_dump(),
        "profile": experiment.profile.model_dump() if experiment.profile else None,
        "git": _git(),
        "parent_run_id": getattr(args, "parent", None),
        "hypothesis": getattr(args, "hypothesis", None),
    }


def build_pair(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Two jobs that run on one host in alternating rounds. Both arms run the candidate's number of trials."""
    for key in ("image", "hardware"):
        if baseline["config"][key] != candidate["config"][key]:
            raise ValueError(f"a pair must use the same {key} for both arms")
    baseline = {**baseline, "config": {**baseline["config"], "trials": candidate["config"]["trials"]}}
    pair_id = candidate["run_id"].rsplit("-", 1)[0] + "-pair"
    runs = [{**job, "run_id": f"{job['run_id']}-{arm}", "pair_id": pair_id, "arm": arm}
            for job, arm in ((baseline, "base"), (candidate, "cand"))]
    return {"pair_id": pair_id, "rounds": candidate["config"]["trials"], "runs": runs}


def _jobs(job: dict[str, Any]) -> list[dict[str, Any]]:
    return job["runs"] if "runs" in job else [job]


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


def plan(job: dict[str, Any]) -> dict[str, Any]:
    """The job with its vLLM commands, for --dry-run."""
    base = worker.bench_cmd(job["config"], worker.metadata(job))
    return {
        **job,
        "serve_cmd": worker.serve_cmd(job["config"]),
        "bench_cmds": [
            worker.level_cmd(base, c, worker.seed_for(job["config"]["workload"]["seed"], level, 0),
                             (Path("results") / f"c{c}", "run=0.json"))
            for level, c in enumerate(job["config"]["workload"]["concurrency"])
        ],
    }


def cmd_run(args: argparse.Namespace) -> int:
    now = datetime.now(timezone.utc)
    job = build_job(args, now)
    if args.paired:
        job = build_pair(build_job(argparse.Namespace(**{**vars(args), "set": []}), now), job)
    if args.dry_run:
        out = {**job, "runs": [plan(j) for j in job["runs"]]} if "runs" in job else plan(job)
        print(json.dumps(out, indent=2))
        return 0

    bucket = os.environ.get("BENCH_S3_BUCKET")
    if not bucket:
        print(json.dumps({"error": "BENCH_S3_BUCKET is not set"}))
        return 2
    job["bucket"] = bucket

    code = launch(job)
    for j in _jobs(job):
        print(json.dumps({"run_id": j["run_id"], "exit_code": code, "s3": f"s3://{bucket}/runs/{j['run_id']}/"}))
    return code


def launch(job: dict[str, Any]) -> int:
    """Run a job (with its `bucket`) on Modal. If the launch fails, write a failed manifest for each run."""
    from bench import modal_app

    try:
        return modal_app.launch(job)
    except Exception:
        error = traceback.format_exc()
        for j in _jobs(job):
            _write_failed_manifest({**j, "bucket": job["bucket"]}, error)
        print(error, file=sys.stderr)
        return 1


def _store(args: argparse.Namespace) -> analysis.Store:
    if args.local:
        return analysis.LocalStore(Path(args.local))
    bucket = os.environ.get("BENCH_S3_BUCKET")
    if not bucket:
        raise SystemExit("BENCH_S3_BUCKET is not set; pass --local DIR to read a local copy")
    return analysis.S3Store(bucket)


def _objective(run: analysis.Run) -> cfg.Objective:
    return cfg.Objective(**run.manifest.get("objective", {}))


def cmd_report(args: argparse.Namespace) -> int:
    run = analysis.load_run(_store(args), args.run_id)
    objective = _objective(run)
    stats = analysis.run_stats(run, objective)
    best = analysis.best_feasible(stats, objective)
    print(f"{run.run_id}  status={run.manifest.get('status')}  metric={objective.metric} ({objective.direction})")
    print(f"{'conc':>6} {'n':>3} {'mean':>12} {'cv':>7}  flags")
    for s in stats.values():
        flags = [*(["noisy"] if s.noisy else []), *(f"slo:{m}" for m in s.slo_misses)]
        print(f"{s.concurrency:>6} {s.n:>3} {s.mean:>12.2f} {s.cv:>7.2%}  {' '.join(flags)}")
    print(f"best feasible: c{best.concurrency} {best.mean:.2f}" if best else "best feasible: none")
    cost = run.manifest.get("cost") or {}
    if cost:
        print(f"cost: {cost['gpu_hours']:.3f} GPU-hours" + (f", ${cost['usd']:.2f}" if cost.get("usd") is not None else ""))
    return 0


def cmd_compare(args: argparse.Namespace) -> int:
    store = _store(args)
    base, cand = analysis.load_run(store, args.baseline), analysis.load_run(store, args.candidate)
    result = analysis.compare(base, cand, _objective(cand))
    if args.record:
        analysis.record_outcome(store, cand, base, result, decided_by="bench compare")
    if args.json:
        print(json.dumps(result.summary(), indent=2))
        return 0
    print(f"{'conc':>6} {'baseline':>12} {'candidate':>12} {'delta':>8} {'95% CI':>18}  verdict")
    for v in result.levels:
        ci = f"[{v.ci[0]:+.1%}, {v.ci[1]:+.1%}]"
        print(f"{v.concurrency:>6} {v.base.mean:>12.2f} {v.cand.mean:>12.2f} {v.delta:>+8.1%} {ci:>18}  {v.verdict}")
    print(" ".join([f"verdict: {result.verdict}", *result.reasons]))
    return 0


def _bucket() -> str:
    bucket = os.environ.get("BENCH_S3_BUCKET")
    if not bucket:
        raise SystemExit("BENCH_S3_BUCKET is not set")
    return bucket


def cmd_search(args: argparse.Namespace) -> int:
    from bench import search as srch

    path = Path(args.search)
    spec = cfg.load_search(path)
    experiment = path.resolve().parent.parent / "experiments" / f"{spec.experiment}.yaml"
    if args.dry_run:
        proposer = srch.RandomProposer(spec.space, spec.seed) if spec.proposer == "llm" else None
        searcher = srch.Searcher(spec, experiment, analysis.LocalStore(Path(".")), lambda job: 0, proposer=proposer)
        proposal = searcher.proposer.propose({}, {})
        pair = searcher.make_pair({}, proposal.point if proposal else {}, None)
        print(json.dumps({"search": spec.model_dump(), "first_pair": {**pair, "runs": [plan(j) for j in pair["runs"]]}},
                         indent=2, default=str))
        return 0
    bucket = _bucket()
    searcher = srch.Searcher(spec, experiment, analysis.S3Store(bucket), lambda job: launch({**job, "bucket": bucket}))
    print(json.dumps(searcher.run(), indent=2))
    return 0


def cmd_promote(args: argparse.Namespace) -> int:
    from bench import promote

    result = promote.promote(_store(args), args.search_id, Path.cwd(), args.dry_run)
    if result.get("body") is not None:
        print(result.pop("body"))
    print(json.dumps(result, indent=2))
    return 0


def cmd_traces(args: argparse.Namespace) -> int:
    from bench import traces

    with open(args.log) as f:
        rows, skipped = traces.convert(f)
    with open(args.out, "w") as f:
        f.writelines(json.dumps(row) + "\n" for row in rows)
    print(json.dumps({"rows": len(rows), "skipped": skipped, "out": args.out}))
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(prog="bench")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="Run one experiment.")
    run.add_argument("experiment", help="Path to configs/experiments/<name>.yaml")
    run.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                     help="Override a resolved value, for example vllm_args.max_num_seqs=256. Repeatable.")
    run.add_argument("--tag", action="append", default=[], help="Label for queries. Repeatable.")
    run.add_argument("--dry-run", action="store_true", help="Print the resolved job and commands. Run nothing.")
    run.add_argument("--parent", metavar="RUN_ID", help="The run that this run changes, for lineage queries.")
    run.add_argument("--hypothesis", help="Why this change should help, for lineage queries.")
    run.add_argument("--paired", action="store_true",
                     help="Also run the experiment without --set as a baseline on the same host, in alternating rounds.")
    report = sub.add_parser("report", help="Print the statistics of one run per concurrency level.")
    report.add_argument("run_id")
    report.add_argument("--local", metavar="DIR", help="Read runs from DIR/runs/ instead of S3.")
    compare = sub.add_parser("compare", help="Compare a candidate run with a baseline run.")
    compare.add_argument("baseline")
    compare.add_argument("candidate")
    compare.add_argument("--local", metavar="DIR", help="Read runs from DIR/runs/ instead of S3.")
    compare.add_argument("--json", action="store_true", help="Print the comparison as JSON.")
    compare.add_argument("--record", action="store_true", help="Write the verdict to the candidate's outcome.json.")
    search = sub.add_parser("search", help="Search a config space: run each candidate paired against the incumbent.")
    search.add_argument("search", help="Path to configs/searches/<name>.yaml")
    search.add_argument("--dry-run", action="store_true", help="Print the search and its first pair. Run nothing.")
    promote = sub.add_parser("promote", help="Write a search's incumbent to the configs and open a PR with the evidence.")
    promote.add_argument("search_id")
    promote.add_argument("--local", metavar="DIR", help="Read the search from DIR instead of S3.")
    promote.add_argument("--dry-run", action="store_true", help="Print the PR body. Change nothing.")
    trace = sub.add_parser("traces", help="Turn a JSONL request log into the prompt file of a custom workload.")
    trace.add_argument("log", help="JSONL: one OpenAI-style request per line, optionally with its response")
    trace.add_argument("out", help="The JSONL prompt file to write")
    args = parser.parse_args()
    commands = {"run": cmd_run, "report": cmd_report, "compare": cmd_compare, "search": cmd_search,
                "promote": cmd_promote, "traces": cmd_traces}
    sys.exit(commands[args.command](args))


if __name__ == "__main__":
    main()
