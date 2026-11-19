import numpy as np

from harness.compare import Limits, difference, within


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


def test_a_different_shape_is_the_maximum_difference():
    assert difference(image(size=32), image(size=64))["mean"] == 255.0


def test_an_image_must_pass_both_limits():
    limits = Limits(mean=1.0, worst=5.0)
    assert within({"mean": 0.5, "worst": 4.0}, limits)
    assert not within({"mean": 0.5, "worst": 6.0}, limits)
    assert not within({"mean": 1.5, "worst": 4.0}, limits)
