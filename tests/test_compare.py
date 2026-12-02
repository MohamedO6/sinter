import io
import json
from dataclasses import asdict

import numpy as np
from PIL import Image

from harness.compare import Limits, StepLimits, difference, png, within


def image(value=100, size=64):
    return np.full((size, size, 3), value, dtype=np.uint8)


def test_identical_images_have_no_difference():
    assert difference(image(), image()) == {"mean": 0.0, "worst": 0.0}


def test_uniform_shift_gives_equal_mean_and_worst():
    assert difference(image(101), image(100)) == {"mean": 1.0, "worst": 1.0}


def test_worst_finds_a_small_damaged_spot():
    damaged = image()
    damaged[16:32, 32:48] = 200
    diff = difference(damaged, image())
    assert diff["worst"] == 100.0
    assert diff["mean"] == 100.0 / 16  # one spot of the 16 in a 64 x 64 image


def test_the_alpha_channel_counts_like_a_color():
    original = np.full((32, 32, 4), 100, dtype=np.uint8)
    lost = original.copy()
    lost[..., 3] = 104
    assert difference(lost, original) == {"mean": 1.0, "worst": 1.0}
    assert difference(original[..., :3], original)["mean"] == 255.0


def test_a_different_shape_is_the_maximum_difference():
    assert difference(image(size=32), image(size=64))["mean"] == 255.0


def test_an_image_must_pass_both_limits():
    limits = Limits(mean=1.0, worst=5.0)
    assert within({"mean": 0.5, "worst": 4.0}, limits)
    assert not within({"mean": 0.5, "worst": 6.0}, limits)
    assert not within({"mean": 1.5, "worst": 4.0}, limits)


def test_limits_keep_their_step_limits_through_json():
    plain = Limits(mean=1.0, worst=5.0)
    steps = Limits(1.0, 5.0, StepLimits(error=0.01, bias=0.5, backstop_mean=2.0, backstop_worst=20.0))
    for limits in (plain, steps):
        assert Limits.of(json.loads(json.dumps(asdict(limits)))) == limits
    assert Limits.of({"mean": 1.0, "worst": 5.0}) == plain and steps.steps.backstop == Limits(2.0, 20.0)


def test_a_saved_image_keeps_its_alpha_channel():
    image = np.random.default_rng(0).integers(0, 256, (8, 8, 4), dtype=np.uint8)
    assert np.array_equal(np.asarray(Image.open(io.BytesIO(png(image)))), image)
