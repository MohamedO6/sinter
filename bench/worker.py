"""Run one benchmark on a GPU host and upload the outputs to S3.

Runs inside the vLLM image as `python3 -m bench.worker '<job json>'`. It uses no Modal code.
`vllm bench sweep serve` starts the server, waits for it, and runs each concurrency level and repeat.
"""

from __future__ import annotations

import json
import shlex
from pathlib import Path
from typing import Any

PORT = 8000
SERVER_READY_TIMEOUT_S = 3600


def to_flags(args: dict[str, Any]) -> list[str]:
    """{"max_num_seqs": 256, "enforce_eager": True} -> ["--max-num-seqs", "256", "--enforce-eager"].

    `False` gives `--no-<flag>`. `None` omits the flag, so `--set vllm_args.x=null` removes a model default.
    """
    flags: list[str] = []
    for key, value in args.items():
        name = key.replace("_", "-")
        if value is None:
            continue
        if value is True:
            flags.append(f"--{name}")
        elif value is False:
            flags.append(f"--no-{name}")
        elif isinstance(value, dict):
            flags += [f"--{name}", json.dumps(value)]
        elif isinstance(value, list):
            flags += [f"--{name}", *map(str, value)]
        else:
            flags += [f"--{name}", str(value)]
    return flags


def serve_cmd(config: dict[str, Any]) -> list[str]:
    model = config["model"]
    return [
        "vllm", "serve", model["hf_repo"],
        "--revision", model["revision"],
        "--port", str(PORT),
        *to_flags(config["vllm_args"]),
    ]


def bench_cmd(config: dict[str, Any], metadata: dict[str, str]) -> list[str]:
    workload = config["workload"]
    cmd = [
        "vllm", "bench", "serve",
        "--model", config["model"]["hf_repo"],
        "--port", str(PORT),
        "--dataset-name", workload["dataset"],
        "--input-len", str(workload["input_len"]),
        "--output-len", str(workload["output_len"]),
        "--num-prompts", str(workload["num_prompts"]),
        "--seed", str(workload["seed"]),
        "--metric-percentiles", "50,90,99",
    ]
    if workload["ignore_eos"]:
        cmd.append("--ignore-eos")
    return [*cmd, "--metadata", *(f"{k}={v}" for k, v in metadata.items())]


def bench_params(config: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"_benchmark_name": f"c{c}", "max_concurrency": c} for c in config["workload"]["concurrency"]]


def sweep_cmd(config: dict[str, Any], metadata: dict[str, str], params_path: Path, out_dir: Path) -> list[str]:
    return [
        "vllm", "bench", "sweep", "serve",
        "--serve-cmd", shlex.join(serve_cmd(config)),
        "--bench-cmd", shlex.join(bench_cmd(config, metadata)),
        "--bench-params", str(params_path),
        "--num-runs", str(config["repeats"]),
        "--warmup-num-prompts", str(config["workload"]["warmup_prompts"]),
        "--server-ready-timeout", str(SERVER_READY_TIMEOUT_S),
        "--show-stdout",
        "-o", str(out_dir),
        "-e", "results",
    ]


def metadata(job: dict[str, Any]) -> dict[str, str]:
    """Labels that `vllm bench serve` writes into each result JSON, for DuckDB queries."""
    config = job["config"]
    return {
        "run_id": job["run_id"],
        "spec_hash": job["spec_hash"],
        "model": config["model"]["name"],
        "hardware": config["hardware"]["name"],
        "workload": config["workload"]["name"],
        "tags": ",".join(job["tags"]),
    }

