"""The adapter of the fake model. It runs on a laptop, with no GPU.

Its clock counts the work that the model does, so a time is the same on every run and on every machine.
"""

import sys
from pathlib import Path

import numpy as np

from harness.adapter import Target as Base
from harness.cases import Case


def size(case: Case) -> tuple[int, int]:
    """The width and the height of the image of ``case``."""
    return case.params["width"], case.params["height"]


class Target(Base):
    name = "fake"
    stages = ("generate",)
    SECONDS_PER_PIXEL = 1e-7  # one pixel of one row computed once

    def load(self, code_dir: Path) -> None:
        sys.path.insert(0, str(code_dir))
        import fakemodel

        self.model, self.pipeline = fakemodel, fakemodel.Pipeline()
        self.seconds = 0.0

    def generate(self, case: Case) -> np.ndarray:
        start = self.clock()
        image = self.pipeline.generate(case.prompt, case.seed, *size(case))
        self.seconds = self.clock() - start
        return image

    def steps(self, case: Case) -> int:
        return self.model.STEPS if hasattr(self.pipeline, "step") else 0

    def start(self, case: Case) -> np.ndarray:
        return self.pipeline.start(case.prompt, case.seed, *size(case))

    def step(self, case: Case, state: np.ndarray, index: int) -> np.ndarray:
        return self.pipeline.step(state, index)

    def decode(self, case: Case, state: np.ndarray) -> np.ndarray:
        return self.pipeline.decode(state)

    def warm(self, case: Case) -> None:
        self.pipeline.generate(case.prompt, case.seed, *size(case), steps=1)

    def clock(self) -> float:
        return self.model.WORK[0] * self.SECONDS_PER_PIXEL

    def stage_seconds(self) -> dict[str, float]:
        return {"generate": self.seconds}

    def profile(self, case: Case, trace_path: str | None) -> dict:
        """The time of each step, and of the rest of the image."""
        inner, each = getattr(self.pipeline, "step", None), []
        if inner is None:
            return super().profile(case, trace_path)

        def step(*args, **kwargs):
            start = self.clock()
            made = inner(*args, **kwargs)
            each.append(self.clock() - start)
            return made

        self.pipeline.step = step
        try:
            self.generate(case)
        finally:
            del self.pipeline.step
        steps = [{"name": "step", "seconds": sum(each), "calls": len(each), "each_seconds": each}] if each else []
        return {"total_seconds": self.seconds, "stages": steps + [{"name": "other", "seconds": self.seconds - sum(each)}]}
