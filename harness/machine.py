"""The machine that runs a campaign in local mode: its folder for the GPU Python, the weights, the store and the
scratch homes, and the name of its GPUs.

The folder is ``/var/tmp/sinter``, or the one that ``HARNESS_DATA`` names. As root, the code under test runs as the
user ``nobody``, which must read the GPU Python and the weights, so the folder is outside the home folders.
"""

import hashlib
import os
from pathlib import Path

DATA_ENV = "HARNESS_DATA"


def data() -> Path:
    return Path(os.environ.get(DATA_ENV) or "/var/tmp/sinter")


def weights_dir() -> Path:
    """The weights of every target, each in the folder that its runtime.json names, as on the Modal volume."""
    return data() / "weights"


def python_env(target: str, runtime: bytes) -> Path:
    """The folder of the GPU Python of a target: a new one for each version of its runtime.json."""
    return data() / "python" / f"{target}-{hashlib.sha256(runtime).hexdigest()[:12]}"
