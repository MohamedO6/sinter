"""The Ergo adapter end to end on a tiny random checkpoint, on the CPU. Skipped without torch and safetensors."""

import hashlib
import io
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("safetensors")
from test_ergo import TINY, tiny_checkpoint  # noqa: E402

from harness.adapter import starting_code  # noqa: E402
from harness.cases import Case  # noqa: E402
from targets.ergo import adapter, workload  # noqa: E402

FROZEN = Path(adapter.__file__).parent / "frozen"
# The digest of frozen/*.py. It makes the input of every case: a change to it needs new originals.
FROZEN_SHA256 = "7f2b2adb9878f430fe285756e3c9bb1b800f1d45447e5d5d7e6ea3de9fbec64a"
CASE = Case("t", "", 5, "practice", "1", {"batch": 2, "prompt_tokens": 6, "new_tokens": 3})


@pytest.fixture
def target(tmp_path, monkeypatch):
    tiny_checkpoint(tmp_path / adapter.FOLDER)
    monkeypatch.setenv(adapter.WEIGHTS_ENV, str(tmp_path))
    monkeypatch.setattr(workload, "text_ids", lambda: np.arange(1000) % TINY["vocab_size"])
    made = adapter.Target()
    made.load(starting_code("ergo"))
    return made


def test_the_output_is_the_hidden_states_after_layer_3_at_the_positions_of_the_case(target):
    output = target.generate(CASE)
    rows, columns = workload.positions(CASE)
    assert output.shape == (len(rows), TINY["hidden_size"]) and output.dtype == np.float32
    x = target.case_input(CASE)
    whole = target.model.forward(x, target.model.new_cache(2, 9)).numpy()
    np.testing.assert_allclose(output, whole[rows, columns], rtol=1e-4, atol=1e-5)
    assert set(target.stage_seconds()) == {"prefill", "decode"} and target.steps(CASE) == 0


def test_the_positions_are_every_decoded_one_the_last_of_each_prompt_and_a_sample_of_the_rest():
    rows, columns = workload.positions(CASE)
    assert len(rows) == 2 * 9  # 2 requests of 6 + 3 tokens: fewer prompt positions than the sample
    big = Case("t", "", 5, "practice", "1", {"batch": 8, "prompt_tokens": 512, "new_tokens": 16})
    rows, columns = workload.positions(big)
    assert len(rows) == 8 * 17 + workload.PROMPT_SAMPLE and len(set(zip(rows, columns))) == len(rows)
    assert len(set(rows[columns < 511])) == 8
    again = workload.positions(big)
    assert np.array_equal(rows, again[0]) and np.array_equal(columns, again[1])
    assert not np.array_equal(columns, workload.positions(Case("t", "", 6, "practice", "1", big.params))[1])
    digest = hashlib.sha256(np.stack([rows, columns]).astype("<i8").tobytes()).hexdigest()[:16]
    assert digest == "a298f172bd90749b"


def test_the_time_of_making_the_input_is_left_out_once_per_case(target):
    before = target.clock()
    target.generate(CASE)
    excluded = target.excluded
    assert excluded > 0 and target.clock() - before < 10
    target.generate(CASE)
    assert target.excluded == excluded


def test_the_memory_rule_stops_a_model_that_holds_too_much(target, monkeypatch):
    monkeypatch.setattr(target, "allocated", lambda: adapter.REST_BYTES + 1)
    with pytest.raises(adapter.MemoryRule, match="at rest"):
        target.generate(CASE)
    monkeypatch.setattr(adapter, "PEAK_BYTES", -1)
    with pytest.raises(adapter.MemoryRule, match="peak"):
        target.generate(CASE)


def test_the_difference_is_the_relative_error_of_each_position():
    rng = np.random.default_rng(0)
    original = rng.standard_normal((2, 5, 64)).astype(np.float32)
    assert target_difference(original, original) == {"mean": 0.0, "worst": 0.0}
    noisy = original + 1e-3 * np.linalg.norm(original, axis=-1, keepdims=True) * unit(rng, original.shape)
    assert target_difference(noisy, original)["worst"] == pytest.approx(1e-3, rel=1e-3)
    off = original.copy()
    off[1, 2] = 0
    assert target_difference(off, original) == {"mean": pytest.approx(0.1), "worst": pytest.approx(1.0)}
    off[0, 0, 0] = np.nan
    assert target_difference(off, original)["worst"] == adapter.WORST
    assert target_difference(original[:, :4], original)["mean"] == adapter.WORST


def test_an_output_file_loads_as_the_output():
    output = np.ones((1, 2, 3), np.float32)
    suffix, data = adapter.Target().output_file(output)
    assert suffix == "npy" and np.array_equal(np.load(io.BytesIO(data)), output)


def test_the_frozen_code_is_the_start_code_and_does_not_change():
    files = sorted(FROZEN.glob("*.py"))
    assert [f.name for f in files] == sorted(f.name for f in (starting_code("ergo") / "ergo").glob("*.py"))
    for f in files:
        assert f.read_bytes() == (starting_code("ergo") / "ergo" / f.name).read_bytes()
    assert hashlib.sha256(b"".join(f.read_bytes() for f in files)).hexdigest() == FROZEN_SHA256


def target_difference(made, original):
    return adapter.Target().difference(made, original)


def unit(rng, shape):
    v = rng.standard_normal(shape)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)
