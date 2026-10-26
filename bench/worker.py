"""Run one benchmark on a GPU host and upload the outputs to S3.

Runs inside the vLLM image as `python3 -m bench.worker '<job json>'`. It uses no Modal code.
The worker starts `vllm serve`, waits for it, and runs `vllm bench serve` for each trial at each concurrency level.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import IO, Any

from bench import runtime

PORT = 8000
SERVER_READY_TIMEOUT_S = 3600
POLL_INTERVAL_S = 2.0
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


def level_cmd(
    base: list[str], concurrency: int, seed: int, result: tuple[Path, str] | None = None, num_prompts: int | None = None,
) -> list[str]:
    """One `vllm bench serve` call at one concurrency level. `result` is (dir, file name) to save the result JSON."""
    cmd = base[:base.index("--metadata")]
    cmd[cmd.index("--seed") + 1] = str(seed)
    if num_prompts is not None:
        cmd[cmd.index("--num-prompts") + 1] = str(num_prompts)
    cmd += ["--max-concurrency", str(concurrency)]
    if result:
        cmd += ["--save-result", "--result-dir", str(result[0]), "--result-filename", result[1]]
    return [*cmd, *base[base.index("--metadata"):]]


def seed_for(base_seed: int, level: int, trial: int | None) -> int:
    """A different seed for each (level, trial), so no measured prompt is in the prefix cache from an earlier call.

    `trial=None` gives the warmup seed of the level.
    """
    return base_seed + 1000 * level + (0 if trial is None else trial + 1)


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


GPU_FIELDS = [
    "name", "uuid", "pci.bus_id", "driver_version", "memory.total", "clocks.sm", "clocks.max.sm", "clocks.mem",
    "power.limit", "ecc.mode.current", "persistence_mode",
]
HOST_ENV = ["MODAL_TASK_ID", "MODAL_IMAGE_ID", "MODAL_REGION", "MODAL_CLOUD_PROVIDER"]


def gpu_info() -> list[dict[str, str]]:
    out = subprocess.run(
        ["nvidia-smi", f"--query-gpu={','.join(GPU_FIELDS)}", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True,
    ).stdout
    return [dict(zip(GPU_FIELDS, (v.strip() for v in line.split(",")))) for line in out.splitlines() if line.strip()]


def fingerprint() -> dict[str, Any]:
    """Software versions, GPUs, and host IDs. The GPU UUIDs identify the physical GPUs across runs."""
    env: dict[str, Any] = {"hostname": socket.gethostname(), **{k: os.environ[k] for k in HOST_ENV if k in os.environ}}
    try:
        import torch
        import vllm

        env.update(vllm=vllm.__version__, torch=torch.__version__, cuda=torch.version.cuda)
    except Exception as e:
        env["import_error"] = repr(e)
    try:
        env["gpus"] = gpu_info()
    except Exception as e:
        env["nvidia_smi_error"] = repr(e)
    return env


def lock_clocks(gpus: list[dict[str, str]]) -> dict[str, Any]:
    """Try to lock the SM clock of each GPU at its max. Most cloud hosts do not allow it."""
    if not gpus:
        return {"locked": False, "error": "no GPU info"}
    clock = min(int(g["clocks.max.sm"]) for g in gpus)
    proc = subprocess.run(["nvidia-smi", "--lock-gpu-clocks", f"{clock},{clock}"], capture_output=True, text=True)
    if proc.returncode != 0:
        return {"locked": False, "error": (proc.stdout + proc.stderr).strip()}
    return {"locked": True, "sm_clock_mhz": clock}


def unlock_clocks() -> None:
    subprocess.run(["nvidia-smi", "--reset-gpu-clocks"], capture_output=True)


def upload_dir(local: Path, bucket: str, prefix: str) -> None:
    import boto3

    s3 = boto3.client("s3")
    for path in sorted(local.rglob("*")):
        if path.is_file():
            s3.upload_file(str(path), bucket, prefix + path.relative_to(local).as_posix())


class StartupFailure(RuntimeError):
    pass


class StartupTimeout(TimeoutError):
    pass


class BenchFailure(RuntimeError):
    pass


OOM_PATTERNS = [
    "CUDA out of memory",
    "OutOfMemoryError",
    "No available memory for the cache blocks",
    "larger than the maximum number of tokens that can be stored in KV cache",
]


def classify_failure(exc: BaseException, server_log: str) -> dict[str, str]:
    """Return {"kind", "detail"}. Kinds: oom, startup_timeout, startup_failure, bench_failure, unknown.

    An OOM line in the server log wins over the exception type, because an OOM can kill the server mid-benchmark.
    """
    for line in server_log.splitlines():
        if any(p in line for p in OOM_PATTERNS):
            return {"kind": "oom", "detail": line.strip()}
    kinds = {StartupTimeout: "startup_timeout", StartupFailure: "startup_failure", BenchFailure: "bench_failure"}
    kind = next((k for t, k in kinds.items() if isinstance(exc, t)), "unknown")
    return {"kind": kind, "detail": str(exc)}


class Server:
    """`vllm serve` in a child process, with its output in `log`."""

    def __init__(self, cmd: list[str], log: IO[str]):
        self.cmd = cmd
        self.log = log
        self.proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> Server:
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, text=True)
        deadline = time.monotonic() + SERVER_READY_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise StartupFailure(f"vllm serve exited with {self.proc.returncode} before it was ready")
            try:
                with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5) as resp:
                    if resp.status == 200:
                        return self
            except OSError:
                pass
            time.sleep(POLL_INTERVAL_S)
        raise StartupTimeout(f"vllm serve was not ready after {SERVER_READY_TIMEOUT_S} s")

    def __exit__(self, *exc: object) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait()


def run_bench(cmd: list[str], log: IO[str]) -> None:
    """Run one `vllm bench serve` call. Stream its output to stdout and the log."""
    log.write(f"$ {' '.join(cmd)}\n")
    log.flush()
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    assert proc.stdout
    for line in proc.stdout:
        sys.stdout.write(line)
        log.write(line)
    if proc.wait() != 0:
        raise BenchFailure(f"vllm bench serve exited with {proc.returncode}")


def benchmark(job: dict[str, Any], out: Path) -> None:
    """Start the server and run each trial at each concurrency level."""
    config = job["config"]
    base = bench_cmd(config, metadata(job))
    with open(out / "server.log", "w") as server_log, open(out / "bench.log", "w") as bench_log:
        with Server(serve_cmd(config), server_log):
            workload = config["workload"]
            for level, concurrency in enumerate(workload["concurrency"]):
                if workload["warmup_prompts"]:
                    seed = seed_for(workload["seed"], level, None)
                    run_bench(level_cmd(base, concurrency, seed, num_prompts=workload["warmup_prompts"]), bench_log)
                result_dir = out / "results" / f"c{concurrency}"
                before = runtime.scrape(PORT)
                for trial in range(config["trials"]):
                    seed = seed_for(workload["seed"], level, trial)
                    run_bench(level_cmd(base, concurrency, seed, (result_dir, f"run={trial}.json")), bench_log)
                metrics = runtime.level_metrics(before, runtime.scrape(PORT))
                (result_dir / "metrics.json").write_text(json.dumps(metrics, indent=2))


def run(job: dict[str, Any]) -> int:
    out = OUT_ROOT / job["run_id"]
    out.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    manifest = {k: v for k, v in job.items() if k != "bucket"}
    manifest.update(status="failed", error=None, started_at=datetime.now(timezone.utc).isoformat())
    try:
        manifest["env"] = fingerprint()
        manifest["clocks"] = lock_clocks(manifest["env"].get("gpus", []))
        try:
            benchmark(job, out)
        finally:
            if manifest["clocks"]["locked"]:
                unlock_clocks()
        manifest["status"] = "succeeded"
        manifest["runtime"] = runtime.parse_server_log((out / "server.log").read_text(errors="replace"))
    except Exception as e:
        manifest["error"] = traceback.format_exc()
        log = out / "server.log"
        manifest["failure"] = classify_failure(e, log.read_text(errors="replace") if log.exists() else "")
    finally:
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["duration_s"] = round(time.monotonic() - start, 1)
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        upload_dir(out, job["bucket"], f"runs/{job['run_id']}/")
    print(json.dumps({"run_id": job["run_id"], "status": manifest["status"], "error": manifest["error"]}))
    return 0 if manifest["status"] == "succeeded" else 1


if __name__ == "__main__":
    sys.exit(run(json.loads(sys.argv[1])))
