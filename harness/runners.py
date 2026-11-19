"""Where an evaluation runs: on this machine, or in a fresh Modal sandbox with one GPU.

A runner takes jobs for ``harness.gpu.evaluate``. The ``arms`` of a job name local folders of inference code.
"""

import io
import json
import os
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from harness.adapter import TARGETS
from harness.config import AWS_KEYS, GPU_DOLLARS_PER_SECOND, MODAL_APP, ROOT, WEIGHTS_VOLUME
from harness.records import record_spend
from harness.store import open_store


@dataclass(frozen=True)
class Run:
    gpu: str
    seconds: float
    dollars: float
    log: str


def runtime(target: str) -> dict:
    return json.loads((TARGETS / target / "runtime.json").read_text())


class LocalRunner:
    gpu = "cpu"

    def __init__(self, store: str):
        self.store = store

    def run(self, jobs: list[dict]) -> Run:
        start = time.time()
        with tempfile.NamedTemporaryFile("w", suffix=".json") as file:
            json.dump([job | {"store": self.store} for job in jobs], file)
            file.flush()
            done = subprocess.run([sys.executable, "-m", "harness.gpu.evaluate", file.name], cwd=ROOT,
                                  env=os.environ | {"PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
        return Run("cpu", time.time() - start, 0.0, done.stdout + done.stderr)


def tar_bytes(folder: Path, keep=lambda path: True) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w") as tar:
        for path in sorted(folder.rglob("*")):
            if path.is_file() and "__pycache__" not in path.parts and keep(path):
                tar.add(path, arcname=str(path.relative_to(folder)))
    return buffer.getvalue()


def harness_tar(target: str) -> bytes:
    """The harness and the adapter of one target. The target's starting code is not part of it."""
    code = TARGETS / target / "code"
    wanted = (ROOT / "harness", TARGETS / target)
    return tar_bytes(ROOT, lambda path: any(root in path.parents for root in wanted) and code not in path.parents
                     or path == TARGETS / "__init__.py")


class ModalRunner:
    def __init__(self, target: str, store: str, gpu: str | None = None, timeout_s: int = 3600):
        self.target, self.store, self.timeout_s = target, store, timeout_s
        self.gpu = gpu or runtime(target)["gpu"]

    def image(self):
        import modal

        settings = runtime(self.target)
        return modal.Image.debian_slim(python_version=settings["python"]).pip_install(
            *settings["pip"], extra_index_url=settings.get("extra_index_url"))

    def download_weights(self) -> None:
        """Puts the weight files of the target on the weights volume. It runs on a CPU."""
        import modal

        weights = runtime(self.target)["weights"]
        script = ("from huggingface_hub import snapshot_download; import sys, json; "
                  "print(snapshot_download(sys.argv[1], allow_patterns=json.loads(sys.argv[2]), local_dir=sys.argv[3]))")
        sandbox = modal.Sandbox.create(
            app=modal.App.lookup(MODAL_APP, create_if_missing=True), image=self.image(), timeout=3600,
            volumes={"/weights": modal.Volume.from_name(WEIGHTS_VOLUME, create_if_missing=True)},
            secrets=[modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})])
        try:
            process = sandbox.exec("bash", "-c", 'python -c "$0" "$@" 2>&1 | tail -5 && sync /weights && du -sh "$3"',
                                   script, weights["repo"], json.dumps(weights["files"]),
                                   f"/weights/{weights['folder']}")
            print("".join(process.stdout))
            process.wait()
        finally:
            sandbox.terminate()

    def run(self, jobs: list[dict]) -> Run:
        import modal

        folders = sorted({folder for job in jobs for folder in job["arms"].values()})
        remote = {folder: f"/job/code/{index}" for index, folder in enumerate(folders)}
        jobs = [job | {"store": self.store, "arms": {name: remote[folder] for name, folder in job["arms"].items()}}
                for job in jobs]
        app = modal.App.lookup(MODAL_APP, create_if_missing=True)
        secret = modal.Secret.from_dict({key: os.environ[key] for key in AWS_KEYS})
        volume = modal.Volume.from_name(WEIGHTS_VOLUME).read_only()
        start = time.time()
        sandbox = modal.Sandbox.create(app=app, image=self.image(), gpu=self.gpu, volumes={"/weights": volume},
                                       secrets=[secret], timeout=self.timeout_s, env={"WEIGHTS_DIR": "/weights"})
        try:
            files = sandbox.filesystem
            files.make_directory("/job/code")
            files.write_bytes(harness_tar(self.target), "/job/harness.tar")
            unpack = ["mkdir -p /job/harness && tar -xf /job/harness.tar -C /job/harness"]
            for folder, path in remote.items():
                files.write_bytes(tar_bytes(Path(folder)), f"{path}.tar")
                unpack.append(f"mkdir -p {path} && tar -xf {path}.tar -C {path}")
            files.write_text(json.dumps(jobs), "/job/jobs.json")
            command = " && ".join(unpack + ["cd /job/harness", "python -m harness.gpu.evaluate /job/jobs.json 2>&1"])
            process = sandbox.exec("bash", "-c", command)
            log = "".join(process.stdout)
            process.wait()
        finally:
            sandbox.terminate()
        seconds = time.time() - start
        run = Run(self.gpu, seconds, seconds * GPU_DOLLARS_PER_SECOND[self.gpu], log)
        record_spend(open_store(self.store), run.gpu, run.seconds, run.dollars, [job["out"] for job in jobs])
        return run
