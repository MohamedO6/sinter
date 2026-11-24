"""A tiny stand-in for an image model, for tests of the harness. It turns a prompt and a seed into an image."""

import hashlib

import numpy as np

STEPS = 8


class Pipeline:
    def generate(self, prompt: str, seed: int, width: int, height: int, steps: int = STEPS) -> np.ndarray:
        key = int(hashlib.sha256(prompt.encode()).hexdigest(), 16) % 2**32
        x = np.random.default_rng([key, seed]).standard_normal((height, width, 3)).astype(np.float32)
        for _ in range(steps):
            x = x + 0.5 * (blur(x) - x)
        return (np.clip(x * 60 + 128, 0, 255)).astype(np.uint8)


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
