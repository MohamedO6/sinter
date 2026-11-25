"""A tiny stand-in for an image model, for tests of the harness. It turns a prompt and a seed into an image.

Like a diffusion model, it starts from seeded noise, takes ``STEPS`` steps on a float32 state and decodes the last
state into an image. ``generate`` is the chain of ``start``, ``step`` and ``decode``. A step computes its blur in
float16, so a change of the order of the additions changes the rounding, and the decode scales the state up, so that
such a change can move a few pixels of the final image.
"""

import hashlib

import numpy as np

STEPS = 8
SCALE = 300  # the decode multiplies the state by this


class Pipeline:
    def generate(self, prompt: str, seed: int, width: int, height: int, steps: int = STEPS) -> np.ndarray:
        x = self.start(prompt, seed, width, height)
        for index in range(steps):
            x = self.step(x, index, steps)
        return self.decode(x)

    def start(self, prompt: str, seed: int, width: int, height: int) -> np.ndarray:
        """The seeded noise: float32, height x width x 3."""
        key = int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % 2**32
        return np.random.default_rng([key, seed]).standard_normal((height, width, 3)).astype(np.float32)

    def step(self, x: np.ndarray, index: int, steps: int = STEPS) -> np.ndarray:
        """The state after step ``index`` of ``steps``, from the state before it."""
        rate = 0.3 + 0.4 * index / steps
        return x + rate * (blur(x.astype(np.float16)).astype(np.float32) - x)

    def decode(self, x: np.ndarray) -> np.ndarray:
        return (np.clip(x * SCALE + 128, 0, 255)).astype(np.uint8)


WORK = [0]  # how many pixels of a row the model has computed; the clock of the fake target


def blur(x: np.ndarray) -> np.ndarray:
    """Each pixel becomes the mean of itself and its four neighbours. Slow on purpose: one row at a time."""
    out = np.empty_like(x)
    last = x.shape[0] - 1
    for row in range(x.shape[0]):
        above, below = x[max(row - 1, 0)], x[min(row + 1, last)]
        left, right = np.roll(x[row], 1, axis=0), np.roll(x[row], -1, axis=0)
        for _ in range(4):  # the same row, computed four times
            out[row] = (x[row] + above + below + left + right) / 5
            WORK[0] += x.shape[1]
    return out
