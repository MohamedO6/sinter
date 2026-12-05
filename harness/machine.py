"""The machine that runs a campaign in local mode: its folder for the GPU Python, the weights, the store and the
scratch homes, and the name of its GPUs.

The folder is ``/var/tmp/sinter``, or the one that ``HARNESS_DATA`` names. As root, the code under test runs as the
user ``nobody``, which must read the GPU Python and the weights, so the folder is outside the home folders.
"""

import fcntl
import hashlib
import os
import re
import subprocess
from contextlib import contextmanager
from pathlib import Path

from harness.config import GPU_DOLLARS_PER_SECOND

DATA_ENV = "HARNESS_DATA"


def data() -> Path:
    return Path(os.environ.get(DATA_ENV) or "/var/tmp/sinter")


def default_store() -> Path:
    """The store of a run on this machine when none is set. A store folder is readable by its owner only."""
    return data() / "store"


def weights_dir() -> Path:
    """The weights of every target, each in the folder that its runtime.json names, as on the Modal volume."""
    return data() / "weights"


def scratch_homes() -> Path:
    """One home folder for the scratch runs of each campaign, with the compile caches of its scripts."""
    return data() / "scratch"


@contextmanager
def hold_gpus(needed: bool = True):
    """Waits until no other GPU run, of this process or another, holds the GPUs of the machine, and holds them."""
    if not needed:
        yield
        return
    path = data() / "gpu.lock"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as file:  # each holder opens the file, so threads of one process wait for each other too
        fcntl.flock(file, fcntl.LOCK_EX)
        yield


def python_env(target: str, runtime: bytes) -> Path:
    """The folder of the GPU Python of a target: a new one for each version of its runtime.json."""
    return data() / "python" / f"{target}-{hashlib.sha256(runtime).hexdigest()[:12]}"


def normal_name(name: str) -> str:
    """A GPU name as nvidia-smi prints it, such as "NVIDIA H100 80GB HBM3", in the form that originals and limits are
    keyed by: the GPU type of Modal's price list when the name holds one ("H100"), else the name without "NVIDIA"
    and with dashes for spaces."""
    words = re.sub(r"^NVIDIA\s+", "", name.strip()).split()
    known = [word for word in re.split(r"[\s-]+", " ".join(words)) if word in GPU_DOLLARS_PER_SECOND]
    return known[0] if known else "-".join(words)


def visible(names: list[str], devices: str | None) -> list[str]:
    """The GPUs that ``CUDA_VISIBLE_DEVICES`` leaves visible: those of the indices it lists, or as many as it lists
    when it lists UUIDs."""
    if devices is None:
        return names
    listed = [item.strip() for item in devices.split(",") if item.strip()]
    if all(item.isdigit() for item in listed):
        return [names[int(item)] for item in listed if int(item) < len(names)]
    return names[:1] * len(listed)


def gpu_name(query=None) -> str | None:
    """The GPUs of this machine in Modal's form: "B200" for one, "B200:8" for eight. None with no NVIDIA GPU. Every
    GPU that a test sees is of the first one's type."""
    try:
        printed = (query or nvidia_smi)()
    except (OSError, subprocess.CalledProcessError):
        return None
    found = visible([line for line in printed.splitlines() if line.strip()], os.environ.get("CUDA_VISIBLE_DEVICES"))
    if not found:
        return None
    name = normal_name(found[0])
    return name if len(found) == 1 else f"{name}:{len(found)}"


def nvidia_smi() -> str:
    return subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True,
                          check=True).stdout
