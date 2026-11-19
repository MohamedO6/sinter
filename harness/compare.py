"""How far an image is from its original, measured two ways."""

from dataclasses import dataclass

import numpy as np

SPOT = 16  # side of a spot, in pixels
MAX_DIFFERENCE = 255.0


@dataclass(frozen=True)
class Limits:
    """The allowed difference. Calibration sets it once per target and GPU type."""

    mean: float
    worst: float


def difference(image: np.ndarray, original: np.ndarray, spot: int = SPOT) -> dict[str, float]:
    """Both images are uint8, height x width x 3. Values are on the 0 to 255 scale.

    mean: the average absolute difference over the whole image.
    worst: the largest average absolute difference of any spot x spot square.
    """
    if image.shape != original.shape or image.dtype != np.uint8:
        return {"mean": MAX_DIFFERENCE, "worst": MAX_DIFFERENCE}
    delta = np.abs(image.astype(np.int16) - original.astype(np.int16)).mean(axis=2, dtype=np.float64)
    rows, columns = delta.shape[0] // spot, delta.shape[1] // spot
    if rows == 0 or columns == 0:
        return {"mean": float(delta.mean()), "worst": float(delta.max())}
    spots = delta[: rows * spot, : columns * spot].reshape(rows, spot, columns, spot).mean(axis=(1, 3))
    return {"mean": float(delta.mean()), "worst": float(spots.max())}


def within(diff: dict[str, float], limits: Limits) -> bool:
    return diff["mean"] <= limits.mean and diff["worst"] <= limits.worst
