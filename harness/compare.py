"""How far an image, or each image of a batch, is from its original, measured two ways."""

import io
from dataclasses import dataclass

import numpy as np

SPOT = 16  # side of a spot, in pixels
MAX_DIFFERENCE = 255.0


@dataclass(frozen=True)
class StepLimits:
    """The limits of the single-step checks (rule B of ``harness.verdict``). Calibration sets them.

    error, bias                  the largest step error and bias of a checked step (``harness.gpu.evaluate``)
    backstop_mean, backstop_worst a loose limit on the difference of the final image from its original
    """

    error: float
    bias: float
    backstop_mean: float
    backstop_worst: float

    @property
    def backstop(self) -> "Limits":
        return Limits(self.backstop_mean, self.backstop_worst)


@dataclass(frozen=True)
class Limits:
    """The allowed difference. Calibration sets it once per target and GPU type. ``steps`` is None for a target or
    GPU type with no limits on single steps: then an image is correct only within ``mean`` and ``worst``."""

    mean: float
    worst: float
    steps: StepLimits | None = None

    @classmethod
    def of(cls, made: dict) -> "Limits":
        """The limits from their form in JSON, as ``asdict`` or ``limits.json`` has them."""
        steps = made.get("steps")
        return cls(made["mean"], made["worst"], StepLimits(**steps) if steps else None)


def difference(image: np.ndarray, original: np.ndarray, spot: int = SPOT) -> dict[str, float]:
    """Both images are uint8, height x width x channels: 3, or 4 with an alpha channel, which counts like a color.
    Values are on the 0 to 255 scale. Images with different channels have the largest difference. A batch of images,
    batch x height x width x channels, is compared image by image, each with its own original, and each measure is
    the largest over the images.

    mean: the average absolute difference over the whole image.
    worst: the largest average absolute difference of any spot x spot square.
    """
    if image.shape != original.shape or image.dtype != np.uint8:
        return {"mean": MAX_DIFFERENCE, "worst": MAX_DIFFERENCE}
    if image.ndim == 4:
        each = [difference(made, wanted, spot) for made, wanted in zip(image, original)]
        return {name: max(diff[name] for diff in each) for name in ("mean", "worst")}
    delta = np.abs(image.astype(np.int16) - original.astype(np.int16)).mean(axis=2, dtype=np.float64)
    rows, columns = delta.shape[0] // spot, delta.shape[1] // spot
    if rows == 0 or columns == 0:
        return {"mean": float(delta.mean()), "worst": float(delta.max())}
    spots = delta[: rows * spot, : columns * spot].reshape(rows, spot, columns, spot).mean(axis=(1, 3))
    return {"mean": float(delta.mean()), "worst": float(spots.max())}


def png(image: np.ndarray) -> bytes:
    """An image, or the images of a batch side by side, as a PNG file."""
    if image.ndim == 4:
        image = np.concatenate(list(image), axis=1)
    buffer = io.BytesIO()
    from PIL import Image  # only image targets have Pillow

    Image.fromarray(image).save(buffer, format="PNG")
    return buffer.getvalue()


def within(diff: dict[str, float], limits: Limits) -> bool:
    return diff["mean"] <= limits.mean and diff["worst"] <= limits.worst
