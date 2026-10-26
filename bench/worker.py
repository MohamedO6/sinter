"""Run one benchmark on a GPU host and upload the outputs to S3.

Runs inside the vLLM image as `python3 -m bench.worker '<job json>'`. It uses no Modal code.
`vllm bench sweep serve` starts the server, waits for it, and runs each trial at each concurrency level.
"""

from __future__ import annotations

import json
import shlex
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PORT = 8000
SERVER_READY_TIMEOUT_S = 3600
OUT_ROOT = Path("/tmp/bench")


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
        "--num-runs", str(config["trials"]),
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


def fingerprint() -> dict[str, Any]:
    env: dict[str, Any] = {}
    try:
        import torch
        import vllm

        env.update(vllm=vllm.__version__, torch=torch.__version__, cuda=torch.version.cuda)
    except Exception as e:
        env["import_error"] = repr(e)
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,driver_version,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=True,
        ).stdout
        env["gpus"] = [line.strip() for line in out.splitlines() if line.strip()]
    except Exception as e:
        env["nvidia_smi_error"] = repr(e)
    return env


def upload_dir(local: Path, bucket: str, prefix: str) -> None:
    import boto3

    s3 = boto3.client("s3")
    for path in sorted(local.rglob("*")):
        if path.is_file():
            s3.upload_file(str(path), bucket, prefix + path.relative_to(local).as_posix())


def run(job: dict[str, Any]) -> int:
    out = OUT_ROOT / job["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    manifest = {k: v for k, v in job.items() if k != "bucket"}
    manifest.update(status="failed", error=None, started_at=datetime.now(timezone.utc).isoformat())
    try:
        manifest["env"] = fingerprint()
        params_path = out / "bench_params.json"
        params_path.write_text(json.dumps(bench_params(job["config"]), indent=2))
        cmd = sweep_cmd(job["config"], metadata(job), params_path, out)
        with open(out / "sweep.log", "w") as log:
            proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in proc.stdout:
                sys.stdout.write(line)
                log.write(line)
            code = proc.wait()
        failures = sorted(p.relative_to(out).as_posix() for p in out.rglob("*failure.json"))
        if code != 0 or failures:
            manifest["error"] = f"vllm bench sweep serve exited with {code}; failure files: {failures}"
        else:
            manifest["status"] = "succeeded"
    except Exception:
        manifest["error"] = traceback.format_exc()
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["duration_s"] = round(time.monotonic() - start, 1)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        upload_dir(out, job["bucket"], f"runs/{job['run_id']}/")
    print(json.dumps({"run_id": job["run_id"], "status": manifest["status"], "error": manifest["error"]}))
    return 0 if manifest["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(run(json.loads(sys.argv[1])))
