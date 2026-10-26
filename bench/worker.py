"""Run one benchmark on a GPU host and upload the outputs to S3.

Runs inside the vLLM image as `python3 -m bench.worker -`, with the job JSON on stdin. It uses no Modal code.
The worker starts `vllm serve`, waits for it, and runs `vllm bench serve` for each trial at each concurrency level.
"""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from contextlib import contextmanager
from typing import IO, Any, Iterator

from bench import evals, overlays, runtime

PORT = 8000
SERVER_READY_TIMEOUT_S = 3600
POLL_INTERVAL_S = 2.0
OUT_ROOT = Path("/tmp/bench")
OVERLAY_ROOT: Path | None = None  # where overlays go; None means the site-packages of the installed vllm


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


def bench_cmd(config: dict[str, Any], metadata: dict[str, str], dataset_file: Path | None = None) -> list[str]:
    """`dataset_file` is the local copy of `workload.dataset_path`."""
    workload = config["workload"]
    cmd = [
        "vllm", "bench", "serve",
        "--model", config["model"]["hf_repo"],
        "--port", str(PORT),
        "--dataset-name", workload["dataset"],
        *(["--dataset-path", str(dataset_file or workload["dataset_path"])] if workload.get("dataset_path") else []),
        *(["--input-len", str(workload["input_len"])] if workload.get("input_len") is not None else []),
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
    try:
        clock = min(int(g["clocks.max.sm"]) for g in gpus)
    except (KeyError, ValueError):  # for example "[N/A]" on MIG or vGPU
        return {"locked": False, "error": f"no max SM clock: {[g.get('clocks.max.sm') for g in gpus]}"}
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
    """`vllm serve` in its own process group, with its output in `log`.

    The whole group stops on exit, and also when startup fails, so no engine process keeps the GPU or the port.
    """

    def __init__(self, cmd: list[str], log: IO[str], env: dict[str, str] | None = None):
        self.cmd = cmd
        self.log = log
        self.env = env
        self.proc: subprocess.Popen[str] | None = None

    def __enter__(self) -> Server:
        self.proc = subprocess.Popen(self.cmd, stdout=self.log, stderr=subprocess.STDOUT, text=True, env=self.env,
                                     start_new_session=True)
        try:
            self._wait_ready()
        except BaseException:
            self.stop()
            raise
        return self

    def _wait_ready(self) -> None:
        assert self.proc
        deadline = time.monotonic() + SERVER_READY_TIMEOUT_S
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise StartupFailure(f"vllm serve exited with {self.proc.returncode} before it was ready")
            try:
                with urllib.request.urlopen(f"http://localhost:{PORT}/health", timeout=5) as resp:
                    if resp.status == 200:
                        return
            except OSError:
                pass
            time.sleep(POLL_INTERVAL_S)
        raise StartupTimeout(f"vllm serve was not ready after {SERVER_READY_TIMEOUT_S} s")

    def stop(self) -> None:
        if not self.proc:
            return
        for sig, wait_s in ((signal.SIGTERM, 60), (signal.SIGKILL, None)):
            try:
                os.killpg(self.proc.pid, sig)
            except ProcessLookupError:
                break
            try:
                self.proc.wait(timeout=wait_s)
                if sig == signal.SIGTERM:
                    # The leader exited; kill whatever is left in its group.
                    os.killpg(self.proc.pid, signal.SIGKILL)
                break
            except subprocess.TimeoutExpired:
                continue
            except ProcessLookupError:
                break

    def __exit__(self, *exc: object) -> None:
        self.stop()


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


def fetch_dataset(path: str) -> Path:
    """A local copy of a workload's prompt file. `s3://` files are downloaded once per host."""
    if not path.startswith("s3://"):
        return Path(path)
    import boto3

    bucket, _, key = path[len("s3://"):].partition("/")
    local = OUT_ROOT / "datasets" / bucket / key
    if not local.exists():
        local.parent.mkdir(parents=True, exist_ok=True)
        boto3.client("s3").download_file(bucket, key, str(local))
    return local


def sha256(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()


def _dataset_file(config: dict[str, Any]) -> Path | None:
    dataset = config["workload"].get("dataset_path")
    return fetch_dataset(dataset) if dataset else None


@contextmanager
def serving(config: dict[str, Any], cmd: list[str], log: IO[str]) -> Iterator[Server]:
    """The config's overlays, then a server. A changed kernel must not reuse compiled graphs from the shared
    vllm-cache volume, so overlays turn the compile cache off."""
    files = config.get("overlays") or []
    env = {**os.environ, "VLLM_DISABLE_COMPILE_CACHE": "1"} if files else None
    with overlays.applied(files, OVERLAY_ROOT), Server(cmd, log, env) as server:
        yield server


def profile(job: dict[str, Any], out: Path) -> None:
    """Run one short `vllm bench serve --profile` on a server with the torch profiler. Traces go to `profile/`."""
    config, spec = job["config"], job["profile"]
    trace_dir = out / "profile"
    trace_dir.mkdir(parents=True, exist_ok=True)
    cmd = [*serve_cmd(config), "--profiler-config", json.dumps({"profiler": "torch", "torch_profiler_dir": str(trace_dir)})]
    seed = seed_for(config["workload"]["seed"], 999, None)
    bench = level_cmd(bench_cmd(config, metadata(job), _dataset_file(config)), spec["concurrency"], seed,
                      num_prompts=spec["num_prompts"])
    bench.insert(bench.index("--metadata"), "--profile")
    with open(out / "server.log", "a") as server_log, open(out / "bench.log", "a") as bench_log:
        with serving(config, cmd, server_log):
            run_bench(bench, bench_log)


def benchmark(job: dict[str, Any], out: Path, trials: list[int], run_evals: bool) -> dict[int, dict[str, float]]:
    """Start the server and run the given trials at each concurrency level, then the evals if `run_evals`.

    Returns the /metrics counter deltas per level. The logs are appended to, so a paired run keeps one log per arm.
    """
    config = job["config"]
    base = bench_cmd(config, metadata(job), _dataset_file(config))
    deltas: dict[int, dict[str, float]] = {}
    with open(out / "server.log", "a") as server_log, open(out / "bench.log", "a") as bench_log:
        with serving(config, serve_cmd(config), server_log):
            workload = config["workload"]
            for level, concurrency in enumerate(workload["concurrency"]):
                if workload["warmup_prompts"]:
                    seed = seed_for(workload["seed"], level, None)
                    run_bench(level_cmd(base, concurrency, seed, num_prompts=workload["warmup_prompts"]), bench_log)
                result_dir = out / "results" / f"c{concurrency}"
                before = runtime.scrape(PORT)
                for trial in trials:
                    seed = seed_for(workload["seed"], level, trial)
                    run_bench(level_cmd(base, concurrency, seed, (result_dir, f"run={trial}.json")), bench_log)
                deltas[concurrency] = runtime.delta(before, runtime.scrape(PORT))
            eval_cfg = job.get("evals") or {}
            if run_evals and eval_cfg.get("tasks"):
                evals.run_all(PORT, config["model"]["hf_repo"], eval_cfg, out / "evals")
    return deltas


def cost(hardware: dict[str, Any], busy_s: float) -> dict[str, Any]:
    """GPU-hours of the time this run held the GPUs, and dollars when the hardware file has a price."""
    gpu_hours = busy_s / 3600 * hardware["gpu_count"]
    price = hardware.get("usd_per_gpu_hour")
    return {"busy_s": round(busy_s, 1), "gpu_hours": round(gpu_hours, 4),
            "usd": round(gpu_hours * price, 2) if price is not None else None}


class Arm:
    """The outputs and the manifest of one run while it executes."""

    def __init__(self, job: dict[str, Any], env: dict[str, Any], clocks: dict[str, Any]):
        self.job = job
        self.out = OUT_ROOT / job["run_id"]
        self.out.mkdir(parents=True, exist_ok=True)
        self.start = time.monotonic()
        self.deltas: dict[int, dict[str, float]] = {}
        self.busy_s = 0.0
        self.evals_done = False  # a pair runs the evals in its first round only
        self.manifest = {k: v for k, v in job.items() if k != "bucket"}
        self.manifest.update(status="running", error=None, started_at=datetime.now(timezone.utc).isoformat(),
                             env=env, clocks=clocks)

    def run_trials(self, trials: list[int]) -> None:
        if self.manifest["status"] == "failed":
            return
        start = time.monotonic()
        try:
            for c, d in benchmark(self.job, self.out, trials, run_evals=not self.evals_done).items():
                self.deltas[c] = runtime.add(self.deltas.get(c, {}), d)
            self.evals_done = True
        except Exception as e:
            self.fail(e)
        finally:
            self.busy_s += time.monotonic() - start

    def run_profile(self) -> None:
        """A failed profile is recorded but does not fail the run, whose measurements are complete."""
        if self.manifest["status"] == "failed" or not self.job.get("profile"):
            return
        start = time.monotonic()
        try:
            profile(self.job, self.out)
        except Exception as e:
            self.manifest["profile_error"] = repr(e)
        finally:
            self.busy_s += time.monotonic() - start

    def fail(self, e: BaseException) -> None:
        log = self.out / "server.log"
        self.manifest.update(status="failed", error="".join(traceback.format_exception(e)),
                             failure=classify_failure(e, log.read_text(errors="replace") if log.exists() else ""))

    def finish(self) -> int:
        manifest = self.manifest
        if manifest["status"] == "running":
            manifest["status"] = "succeeded"
            manifest["runtime"] = runtime.parse_server_log((self.out / "server.log").read_text(errors="replace"))
            dataset = _dataset_file(self.job["config"])
            if dataset and dataset.is_file():  # a Hugging Face dataset ID is not a local file
                manifest["dataset_sha256"] = sha256(dataset)
            for c, d in self.deltas.items():
                (self.out / "results" / f"c{c}" / "metrics.json").write_text(json.dumps(runtime.derive(d), indent=2))
        manifest["finished_at"] = datetime.now(timezone.utc).isoformat()
        manifest["duration_s"] = round(time.monotonic() - self.start, 1)
        manifest["cost"] = cost(self.job["config"]["hardware"], self.busy_s)
        (self.out / "manifest.json").write_text(json.dumps(manifest, indent=2))
        upload_dir(self.out, self.job["bucket"], f"runs/{self.job['run_id']}/")
        print(json.dumps({"run_id": self.job["run_id"], "status": manifest["status"], "error": manifest["error"]}))
        return 0 if manifest["status"] == "succeeded" else 1


def run_arms(jobs: list[dict[str, Any]], rounds: int | None) -> int:
    """Run one job, or a pair of jobs on this host.

    A single job runs all its trials on one server. A pair alternates in rounds, one trial per arm per round, in the
    order AB, BA, AB, ..., so drift on the host affects both arms alike. Each arm starts its own server each round.
    When one arm fails, the pair stops after that round.
    """
    env, clocks = {}, {"locked": False}
    arms: list[Arm] = []
    try:
        env = fingerprint()
        clocks = lock_clocks(env.get("gpus", []))
        arms = [Arm(job, env, clocks) for job in jobs]
        if rounds is None:
            arms[0].run_trials(list(range(jobs[0]["config"]["trials"])))
        else:
            for r in range(rounds):
                for arm in arms if r % 2 == 0 else arms[::-1]:
                    arm.run_trials([r])
                if any(a.manifest["status"] == "failed" for a in arms):
                    break  # the pair cannot be compared; stop spending GPU time on the other arm
        if all(a.manifest["status"] == "running" for a in arms):
            for arm in arms:
                arm.run_profile()
    except Exception as e:
        arms = arms or [Arm(job, env, clocks) for job in jobs]
        for arm in arms:
            if arm.manifest["status"] == "running":
                arm.fail(e)
    finally:
        if clocks.get("locked"):
            unlock_clocks()
    codes = []
    for arm in arms:  # one arm's upload error must not keep the other from writing its manifest
        try:
            codes.append(arm.finish())
        except Exception:
            traceback.print_exc()
            codes.append(1)
    return max(codes)


def run(job: dict[str, Any]) -> int:
    """Run a job: one run, or a pair `{"pair_id", "rounds", "runs": [baseline, candidate]}`."""
    if "runs" in job:
        return run_arms([{**j, "bucket": job["bucket"]} for j in job["runs"]], job["rounds"])
    return run_arms([job], None)


if __name__ == "__main__":
    # `-` reads the job from stdin. A job can be larger than one command-line argument may be (128 KiB on Linux).
    sys.exit(run(json.load(sys.stdin) if sys.argv[1] == "-" else json.loads(sys.argv[1])))
