"""What a model-specific adapter provides. An adapter lives in ``targets/<name>/adapter.py`` as a class ``Target``."""

import importlib
import time
from pathlib import Path

import numpy as np

from harness.cases import Case, loads

TARGETS = Path(__file__).resolve().parent.parent / "targets"


class Target:
    name: str
    stages: tuple[str, ...] = ()  # the named stages that stage_seconds reports

    def load(self, code_dir: Path) -> None:
        """Loads the weights with the inference code in ``code_dir``."""
        raise NotImplementedError

    def generate(self, case: Case) -> np.ndarray:
        """The image of ``case``: uint8, height x width x 3."""
        raise NotImplementedError

    def warm(self, case: Case) -> None:
        """Does the one-time work for the size and the text length of ``case``, so that the next image of that
        shape is not slower than a later one. The default makes the whole image."""
        self.generate(case)

    def clock(self) -> float:
        """The time in seconds that the worker reads before and after an image."""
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
