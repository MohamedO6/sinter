"""The adapter of the fake model. It runs on a laptop, with no GPU."""

import sys
import time
from pathlib import Path

import numpy as np

from harness.adapter import Target as Base
from harness.cases import Case


class Target(Base):
    name = "fake"
    stages = ("generate",)

    def load(self, code_dir: Path) -> None:
        sys.path.insert(0, str(code_dir))
        import fakemodel

        self.pipeline = fakemodel.Pipeline()
        self.seconds = 0.0

    def generate(self, case: Case) -> np.ndarray:
        start = time.perf_counter()
        image = self.pipeline.generate(case.prompt, case.seed, case.width, case.height)
        self.seconds = time.perf_counter() - start
        return image

    def warm(self, case: Case) -> None:
        self.pipeline.generate(case.prompt, case.seed, case.width, case.height, steps=1)

    def stage_seconds(self) -> dict[str, float]:
        return {"generate": self.seconds}
