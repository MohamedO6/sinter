"""Cases of more than one image per call: each image against its own original, and the time of the whole call."""

import io
import json
import sys

import numpy as np
from PIL import Image
from conftest import base_job, edited

from harness.adapter import load_target, seeds, starting_code
from harness.cases import Case, dumps
from harness.compare import difference, png
from harness.gpu.evaluate import run_job
from harness.store import LocalStore

PAIR = Case("hb", "a kite over the sea", 12, "hidden", "b", {"width": 64, "height": 32, "batch": 2})
ONE = Case("h1", "a kite over the sea", 12, "hidden", "1", {"width": 64, "height": 32})
ODD_SEEDS_BLACK = ("        return self.decode(x)\n", "        return self.decode(x) * (seed % 2 == 0)\n")
BATCHED = ("class Pipeline:\n", "CALLS = []\n\n\nclass Pipeline:\n    def generate_batch(self, prompt, seeds, width, "
           "height, steps=STEPS):\n        CALLS.append(len(seeds))\n        return [self.generate(prompt, seed, width, "
           "height, steps) for seed in seeds]\n\n")


def test_a_batch_is_compared_image_by_image_and_saved_side_by_side():
    images = np.zeros((2, 32, 32, 3), np.uint8)
    other = images.copy()
    other[1, :16, :16] = 40
    assert difference(images, images) == {"mean": 0.0, "worst": 0.0}
    assert difference(other, images) == {"mean": 10.0, "worst": 40.0}  # the second image alone
    assert difference(images[:1], images)["mean"] == 255.0
    assert Image.open(io.BytesIO(png(images))).size == (64, 32)


def test_a_case_of_two_images_makes_both_in_one_call_and_its_single_steps_chain_to_them(tmp_path, monkeypatch):
    target = load_target("fake")
    target.load(starting_code("fake"))
    made = target.generate(PAIR)
    assert seeds(PAIR) == [12, 13] and made.shape == (2, 32, 64, 3)
    alone = [target.generate(Case("x", PAIR.prompt, seed, "hidden", "1", {"width": 64, "height": 32}))
             for seed in (12, 13)]
    assert np.array_equal(made, np.stack(alone)) and target.generate(ONE).shape == (32, 64, 3)
    state = target.start(PAIR)
    for index in range(target.steps(PAIR)):
        state = target.step(PAIR, state, index)
    assert np.array_equal(target.decode(PAIR, state), made)
    monkeypatch.delitem(sys.modules, "fakemodel")  # the second version of the code is a module of its own
    batched = load_target("fake")
    batched.load(edited(tmp_path, "batched", *BATCHED))
    assert np.array_equal(batched.generate(PAIR), made) and batched.model.CALLS == [2]


def test_an_evaluation_times_the_call_and_fails_a_batch_when_one_image_differs(tmp_path):
    store = LocalStore(tmp_path / "store")
    store.put("hidden.json", dumps([ONE, PAIR]).encode())
    job = base_job(store, groups=["hidden"])
    run_job(job | {"mode": "originals", "arms": {"original": str(starting_code("fake"))}, "out": "o"}, tmp_path)
    arms = {"best": str(starting_code("fake")), "candidate": str(edited(tmp_path, "odd", *ODD_SEEDS_BLACK))}
    run_job(job | {"mode": "evaluate", "arms": arms, "out": "e"}, tmp_path)
    made = json.loads(store.get("e/result.json"))
    best = {run["case"]: run for run in made["arms"]["best"]["runs"]}
    assert best["hb"]["seconds"] > 1.9 * best["h1"]["seconds"]  # two images in one call
    diff = {run["case"]: run["diff"] for run in made["arms"]["candidate"]["runs"]}
    assert diff["h1"]["worst"] == 0 and diff["hb"]["worst"] > 100  # the second image of the batch is black
