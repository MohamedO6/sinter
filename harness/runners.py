"""Where an evaluation runs: on this machine, or in a fresh Modal sandbox with one GPU.

A runner takes jobs for ``harness.gpu.evaluate``. The ``arms`` of a job name local folders of inference code.
It also runs the agent's scripts (``harness.gpu.scratch``). Its ``scratch`` returns the result and the paid run, and
the caller records the spend. The scripts of one campaign share a home folder that outlives their sandboxes: on Modal
a volume of the campaign (``scratch_volume``), on this machine a folder (``LocalRunner.home``). Only the agent's own
scripts ever see it, so it holds nothing about a hidden case.
"""

import io
import json
import os
import shlex
import subprocess
import sys
import tarfile
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from harness.adapter import TARGETS
from harness.config import AWS_KEYS, GPU_DOLLARS_PER_SECOND, MODAL_APP, ROOT, SCRATCH_IDLE_S, WEIGHTS_VOLUME
from harness.gpu.scratch import run as run_script
from harness.records import record_spend
from harness.store import open_store


@dataclass(frozen=True)
class Run:
    gpu: str
    seconds: float
    dollars: float
    log: str


def scratch_volume(campaign: str) -> str:
    """The Modal volume that holds the home folder of the scratch runs of a campaign."""
    return f"scratch-{campaign}"


def runtime(target: str) -> dict:
    return json.loads((TARGETS / target / "runtime.json").read_text())


# Fails the image build when installing the kernel tools changed the version of any package that was there before.
SAME_PACKAGES = ("import sys; before, after = (set(open(name).read().split()) for name in sys.argv[1:]); "
                 "sys.exit(f'the kernel tools changed {sorted(before - after)}' if before - after else 0)")


def tool_commands(tools: dict) -> list[str]:
    """The commands that install the kernel tools of a runtime next to its pinned packages.

    Every package that is installed already is a constraint, so pip installs only packages that are new. The CUDA
    toolkit of the pip wheels (``nvidia/<cuda>``, for example ``nvidia/cu13``) becomes ``/usr/local/cuda``, where ``torch.utils.cpp_extension``
    looks for ``nvcc`` and the headers. The runtime's own ``commands`` run last, for tools that pip does not have.
    """
    packages = " ".join(shlex.quote(package) for package in tools["pip"])
    cuda = f"$(python -c 'import nvidia, os; print(os.path.join(nvidia.__path__[0], \"{tools['cuda']}\"))')"
    return ["pip freeze --all > /opt/pinned.txt",
            f"pip install --no-cache-dir -c /opt/pinned.txt {packages}",
            "pip freeze --all > /opt/tools.txt",
            f"python -c {shlex.quote(SAME_PACKAGES)} /opt/pinned.txt /opt/tools.txt",
            f"ln -s {cuda} /usr/local/cuda",
            "ln -s lib /usr/local/cuda/lib64 && ln -s libcudart.so.13 /usr/local/cuda/lib/libcudart.so",
            *tools.get("commands", [])]


class LocalRunner:
    gpu = "cpu"

    def __init__(self, store: str, homes: Path | None = None):
        self.store = store
        self.homes = homes or Path(tempfile.gettempdir()) / "harness-scratch"  # one home folder for each campaign

    def run(self, jobs: list[dict]) -> Run:
        start = time.time()
        with tempfile.NamedTemporaryFile("w", suffix=".json") as file:
            json.dump([job | {"store": self.store} for job in jobs], file)
            file.flush()
            done = subprocess.run([sys.executable, "-m", "harness.gpu.evaluate", file.name], cwd=ROOT,
                                  env=os.environ | {"PYTHONPATH": str(ROOT)}, capture_output=True, text=True)
        return Run("cpu", time.time() - start, 0.0, done.stdout + done.stderr)

    def home(self, campaign: str) -> Path:
        return self.homes / campaign

    def scratch(self, request: dict) -> tuple[dict, Run]:
        start = time.time()
        home = self.home(request["campaign"])
        home.mkdir(parents=True, exist_ok=True)
        result = run_script(request | {"home": str(home)})
        seconds = time.time() - start
        return result, Run(self.gpu, seconds, seconds * GPU_DOLLARS_PER_SECOND[self.gpu], "")

    def close_scratch(self, idle_s: float = 0.0) -> None:
        return None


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
    def __init__(self, target: str, store: str, gpu: str | None = None, timeout_s: int = 1800):
        self.target, self.store, self.timeout_s = target, store, timeout_s
        self.gpu = gpu or runtime(target)["gpu"]
        self.box, self.box_runs, self.paid_until, self.used = None, 0, 0.0, 0.0  # the sandbox of the scripts

    def image(self):
        import modal

        settings = runtime(self.target)
        image = modal.Image.debian_slim(python_version=settings["python"]).pip_install(
            *settings["pip"], extra_index_url=settings.get("extra_index_url"))
        if tools := settings.get("kernel_tools"):  # layers on top, so the layer of the pinned packages stays as it is
            image = image.apt_install(*tools["apt"]).run_commands(*tool_commands(tools))
        return image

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

    def python(self, script: str, files: dict[str, str], *arguments: str, timeout_s: int = 900) -> str:
        """Runs a Python script on a CPU, in the target's image with the weights. Returns what the script printed.

        ``files`` are written to /job/ first, so that their text is in no log.
        """
        import modal

        sandbox = modal.Sandbox.create(
            app=modal.App.lookup(MODAL_APP, create_if_missing=True), image=self.image(), timeout=timeout_s,
            volumes={"/weights": modal.Volume.from_name(WEIGHTS_VOLUME).read_only()})
        try:
            sandbox.filesystem.make_directory("/job")
            for name, text in ({"script.py": script} | files).items():
                sandbox.filesystem.write_text(text, f"/job/{name}")
            process = sandbox.exec("python", "/job/script.py", *arguments)
            printed = process.stdout.read()
            if process.wait():
                raise RuntimeError(process.stderr.read()[-3000:])
            return printed
        finally:
            sandbox.terminate()

    def run(self, jobs: list[dict]) -> Run:
        """Runs the jobs in one sandbox. The sandbox ends when the jobs end, also when this machine is offline."""
        import modal

        folders = sorted({folder for job in jobs for folder in job["arms"].values()})
        remote = {folder: f"/job/code/{index}" for index, folder in enumerate(folders)}
        jobs = [job | {"store": self.store, "arms": {name: remote[folder] for name, folder in job["arms"].items()}}
                for job in jobs]
        steps = ["mkdir -p /job/code /job/harness", "until [ -f /job/ready ]; do sleep 0.5; done",
                 "tar -xf /job/harness.tar -C /job/harness"]
        steps += [f"mkdir -p {path} && tar -xf {path}.tar -C {path}" for path in remote.values()]
        steps += ["cd /job/harness", "python -m harness.gpu.evaluate /job/jobs.json 2>&1"]
        app = modal.App.lookup(MODAL_APP, create_if_missing=True)
        secret = modal.Secret.from_dict({key: os.environ[key] for key in AWS_KEYS})
        volume = modal.Volume.from_name(WEIGHTS_VOLUME).read_only()
        start = time.time()
        # Without a CPU request, Modal promises a sandbox an eighth of a core, and loading and the harness's own work
        # slow down when the host is busy.
        sandbox = modal.Sandbox.create("bash", "-c", " && ".join(steps), app=app, image=self.image(), gpu=self.gpu,
                                       cpu=runtime(self.target).get("cpu"),
                                       volumes={"/weights": volume}, secrets=[secret], timeout=self.timeout_s,
                                       env={"WEIGHTS_DIR": "/weights"})
        log = ""
        try:
            files = sandbox.filesystem
            files.make_directory("/job/code")
            files.write_bytes(harness_tar(self.target), "/job/harness.tar")
            for folder, path in remote.items():
                files.write_bytes(tar_bytes(Path(folder)), f"{path}.tar")
            files.write_text(json.dumps(jobs), "/job/jobs.json")
            files.write_text("", "/job/ready")
            while time.time() - start < self.timeout_s + 60:
                try:  # a lost connection is not the end of the run: the results go to the store
                    if sandbox.poll() is not None:
                        log = sandbox.stdout.read()
                        break
                except Exception as error:
                    log = f"lost the connection to the sandbox: {error!r}"
                time.sleep(5)
        finally:
            seconds = time.time() - start
            run = Run(self.gpu, seconds, seconds * GPU_DOLLARS_PER_SECOND[self.gpu], log)
            for attempt in range(5):  # the cost is recorded also when the network is down for a moment
                try:
                    record_spend(open_store(self.store), run.gpu, run.seconds, run.dollars,
                                 [job["out"] for job in jobs])
                    break
                except Exception as error:
                    print(f"could not record ${run.dollars:.2f} of spend, try {attempt + 1}: {error!r}")
                    time.sleep(10)
            try:
                sandbox.terminate()
            except Exception as error:
                print(f"could not stop sandbox {sandbox.object_id}: {error!r}. It stops on its own when the jobs end.")
        return run

    # The agent's scripts. One sandbox serves them while they come often, and the time since the last charge is
    # charged after each script and when the sandbox ends.

    def charge(self) -> Run:
        now = time.time()
        seconds, self.paid_until = now - self.paid_until, now
        return Run(self.gpu, seconds, seconds * GPU_DOLLARS_PER_SECOND[self.gpu], "")

    def open_box(self, campaign: str) -> None:
        """A sandbox with the image and the GPU of an evaluation, the weights read-only, no secret, no network, and
        the campaign's volume as the home folder of the scripts."""
        import modal

        self.paid_until = time.time()
        home = modal.Volume.from_name(scratch_volume(campaign), create_if_missing=True, version=2)
        box = modal.Sandbox.create(app=modal.App.lookup(MODAL_APP, create_if_missing=True), image=self.image(),
                                   gpu=self.gpu, cpu=runtime(self.target).get("cpu"), timeout=3600,
                                   idle_timeout=SCRATCH_IDLE_S + 60,  # in case the harness is gone
                                   volumes={"/weights": modal.Volume.from_name(WEIGHTS_VOLUME).read_only(),
                                            "/scratch/home": home},
                                   env={"WEIGHTS_DIR": "/weights"}, block_network=True)
        self.box = box
        box.filesystem.make_directory("/scratch")
        box.filesystem.write_bytes(harness_tar(self.target), "/scratch/harness.tar")
        made = box.exec("bash", "-c", "mkdir -p /scratch/harness /scratch/home && "
                                      "tar -xf /scratch/harness.tar -C /scratch/harness")
        if made.wait():
            raise RuntimeError(f"the sandbox of the scripts did not start: {made.stderr.read()[-2000:]}")

    def scratch(self, request: dict) -> tuple[dict, Run]:
        """A failure of the sandbox is a result with ``harness_error``, so that its time is still charged."""
        dead = self.box is not None and self.box.poll() is not None  # it ended on its own
        if dead:
            self.box = None
        before = self.charge() if dead else Run(self.gpu, 0.0, 0.0, "")
        try:
            if self.box is None:
                self.open_box(request["campaign"])
            result = self.run_in_box(request)
        except Exception as error:
            result = {"harness_error": repr(error)}
        self.used = time.time()
        run = (self.close_scratch() or self.charge()) if "harness_error" in result else self.charge()
        return result, Run(self.gpu, before.seconds + run.seconds, before.dollars + run.dollars, "")

    def run_in_box(self, request: dict) -> dict:
        self.box_runs += 1
        path = f"/scratch/{self.box_runs}"
        files = self.box.filesystem
        files.make_directory(path)
        files.write_bytes(tar_bytes(Path(request["code"])), f"{path}/code.tar")
        files.write_text(json.dumps(request | {"code": f"{path}/code", "home": "/scratch/home"}), f"{path}/request.json")
        process = self.box.exec("bash", "-c", f"mkdir {path}/code && tar -xf {path}/code.tar -C {path}/code && "
                                f"cd /scratch/harness && python -m harness.gpu.scratch {path}/request.json; "
                                f"rm -rf {path}", timeout=int(request["seconds"]) + 300)
        lines = process.stdout.read().strip().splitlines()
        process.wait()
        if not lines:
            raise RuntimeError(f"the script runner printed nothing: {process.stderr.read()[-2000:]}")
        return json.loads(lines[-1])

    def close_scratch(self, idle_s: float = 0.0) -> Run | None:
        """Ends the sandbox of the scripts when no script ran for ``idle_s`` seconds. The run is what is left to pay."""
        if self.box is None or time.time() - self.used < idle_s:
            return None
        box, self.box = self.box, None
        try:
            box.terminate()
        except Exception as error:
            print(f"could not stop sandbox {box.object_id}: {error!r}. It stops on its own when idle.")
        return self.charge()
