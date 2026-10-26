"""Run a worker job in a Modal Sandbox. The image and the GPU come from the run config."""

from __future__ import annotations

import json
import sys
from typing import Any

import modal

APP_NAME = "inference-testing"
SANDBOX_TIMEOUT_S = 24 * 60 * 60
VOLUMES = {
    "/root/.cache/huggingface": "hf-cache",
    "/root/.cache/vllm": "vllm-cache",
}
SECRETS = ["inference-testing-hf", "inference-testing-aws"]


def launch(job: dict[str, Any]) -> int:
    """Run the job to completion and return the worker exit code. A pair runs on one sandbox."""
    config = (job["runs"][0] if "runs" in job else job)["config"]
    hardware = config["hardware"]
    image = (
        modal.Image.from_registry(config["image"])
        .entrypoint([])
        .run_commands("python3 -m pip install boto3 pandas")  # the vLLM image has no `python`, so pip_install fails
        .add_local_python_source("bench")
    )
    app = modal.App.lookup(APP_NAME, create_if_missing=True)
    with modal.enable_output():
        sandbox = modal.Sandbox.create(
            "python3", "-m", "bench.worker", "-",
            app=app,
            image=image,
            gpu=f"{hardware['gpu']}:{hardware['gpu_count']}",
            timeout=SANDBOX_TIMEOUT_S,
            workdir="/root",
            env={"PYTHONUNBUFFERED": "1"},
            volumes={path: modal.Volume.from_name(name, create_if_missing=True) for path, name in VOLUMES.items()},
            secrets=[modal.Secret.from_name(name) for name in SECRETS],
        )
        sandbox.stdin.write(json.dumps(job))  # the job can be larger than one command-line argument may be
        sandbox.stdin.write_eof()
        sandbox.stdin.drain()
        for line in sandbox.stdout:
            print(line, end="", flush=True)
        sandbox.wait(raise_on_termination=False)
        stderr = sandbox.stderr.read()
        if stderr:
            print(stderr, end="", file=sys.stderr)
    return sandbox.returncode
