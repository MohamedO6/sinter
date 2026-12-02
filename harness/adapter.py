"""What a model-specific adapter provides. An adapter lives in ``targets/<name>/adapter.py`` as a class ``Target``.

A target whose model takes steps, as a diffusion model does, can also offer single steps: ``steps``, ``start``,
``step`` and ``decode``. A state is a float array, the same for every call of one case. ``generate`` must give the
output of the chain: ``decode`` of the state after the last ``step``, starting from ``start``. A target whose
``steps`` is 0 has no single steps. For a language model a step can be a layer, and a state the hidden states
between two layers.
"""

import importlib
import time
from pathlib import Path

import numpy as np

from harness.cases import Case, loads
from harness.compare import difference, png

TARGETS = Path(__file__).resolve().parent.parent / "targets"


class Target:
    name: str
    stages: tuple[str, ...] = ()  # the named stages that stage_seconds reports
    # The words of the target in the text that the agent reads. The defaults are those of an image model.
    output = "image"  # one output of generate; the text puts no "a" or "an" before it
    kind = "one image size with one prompt length"  # what the cases of one kind share
    # What "mean" and "worst" of ``difference`` measure, with the limits as {mean} and {worst}
    limits_text = ("On the 0 to 255 scale, the average difference over the image must be at most {mean:.4g}, and the "
                   "average difference of the worst 16 x 16 pixel spot must be at most {worst:.4g}.")
    # The smallest limits that calibration sets, on the scale of ``difference``, so that later rounding noise has room
    floor = {"mean": 0.001, "worst": 0.05}

    def load(self, code_dir: Path) -> None:
        """Loads the weights with the inference code in ``code_dir``."""
        raise NotImplementedError

    def import_paths(self, code_dir: Path) -> list[Path]:
        """The folders of ``code_dir`` from which its modules are imported."""
        return [code_dir]

    def generate(self, case: Case) -> np.ndarray:
        """The output of ``case``: an array of any shape and type that ``difference`` can compare with the original's.
        For an image model: uint8, height x width x 3, or x 4 for a model that makes an alpha channel."""
        raise NotImplementedError

    def difference(self, made: np.ndarray, original: np.ndarray) -> dict[str, float]:
        """How far an output is from its original: "mean" and "worst", which the limits in ``limits.json`` bound. The
        harness calls it without ``load``. The default compares two images (``harness.compare.difference``)."""
        return difference(made, original)

    def output_file(self, output: np.ndarray) -> tuple[str, bytes]:
        """An output as a file for a person: its suffix and its bytes. The default is a PNG image."""
        return "png", png(output)

    def steps(self, case: Case) -> int:
        """The number of steps that ``generate`` takes for ``case``. 0 when the code has no single steps."""
        return 0

    def start(self, case: Case) -> np.ndarray:
        """The state before the first step: for an image model, the seeded noise."""
        raise NotImplementedError

    def step(self, case: Case, state: np.ndarray, index: int) -> np.ndarray:
        """The state after step ``index`` (counted from 0), from ``state``, the state before that step."""
        raise NotImplementedError

    def decode(self, case: Case, state: np.ndarray) -> np.ndarray:
        """The output of the state after the last step, as ``generate`` returns it."""
        raise NotImplementedError

    def warm(self, case: Case) -> None:
        """Does the one-time work for the shape of ``case``, such as its size and its text length, so that the next
        output of that shape is not slower than a later one. The default makes the whole output."""
        self.generate(case)

    def clock(self) -> float:
        """The time in seconds that the worker reads before and after an output."""
        return time.perf_counter()

    def sync(self) -> None:
        """Waits until the GPU work that is queued is done, so that a wall-clock time is correct."""

    def stage_seconds(self) -> dict[str, float]:
        """The time of each stage in the last generate call. Empty when the code no longer shows its stages."""
        return {}

    def peak_memory_bytes(self) -> int:
        """The peak GPU memory of the last generate call."""
        return 0

    def profile(self, case: Case, trace_path: str | None) -> dict:
        """A profile of one generate call. The default has the stage times only. A trace is written when a path is given."""
        self.generate(case)
        stages = [{"name": name, "seconds": seconds} for name, seconds in self.stage_seconds().items()]
        return {"total_seconds": sum(stage["seconds"] for stage in stages), "stages": stages}

    def device(self) -> str:
        """The name of the device that runs the model."""
        return "cpu"

    def release_memory(self) -> None:
        """Returns cached GPU memory, so that two arms fit on a small GPU."""


def load_target(name: str) -> Target:
    return importlib.import_module(f"targets.{name}.adapter").Target()


def starting_code(name: str) -> Path:
    return TARGETS / name / "code"


def practice_cases(name: str) -> list[Case]:
    return loads((TARGETS / name / "cases" / "practice.json").read_text())
