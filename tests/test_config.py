from pathlib import Path

import pytest
from pydantic import ValidationError

from bench import config as cfg

FIXTURES = Path(__file__).parent / "fixtures"
EXPERIMENT = FIXTURES / "experiments" / "tiny.yaml"


def test_merge_order():
    config, _, _ = cfg.resolve(EXPERIMENT, ["vllm_args.enforce_eager=false", "workload.concurrency=[4]"])
    assert config.vllm_args == {"max_model_len": 2048, "kv_cache_dtype": "fp8", "enforce_eager": False}
    assert config.workload.concurrency == [4]
    assert config.model.name == "tiny"


def test_parse_set_types():
    assert cfg.parse_set(["a.b=256", "a.c=true", "d=[1, 2]", "e=null", "f=fp8"]) == {
        "a": {"b": 256, "c": True},
        "d": [1, 2],
        "e": None,
        "f": "fp8",
    }


def test_parse_set_rejects_missing_value():
    with pytest.raises(ValueError):
        cfg.parse_set(["vllm_args.max_num_seqs"])


def test_hash_is_stable_and_ignores_repeats():
    a, _, _ = cfg.resolve(EXPERIMENT)
    b, _, _ = cfg.resolve(EXPERIMENT, ["repeats=5"])
    c, _, _ = cfg.resolve(EXPERIMENT, ["vllm_args.max_num_seqs=64"])
    assert a.spec_hash() == b.spec_hash()
    assert a.spec_hash() != c.spec_hash()


def test_unknown_field_is_an_error(tmp_path):
    for kind in ("models", "hardware", "workloads", "experiments"):
        (tmp_path / kind).mkdir()
        for src in (FIXTURES / kind).iterdir():
            (tmp_path / kind / src.name).write_text(src.read_text())
    (tmp_path / "workloads" / "short.yaml").write_text("input_len: 1\noutput_len: 1\nnum_prompts: 1\nconcurrency: [1]\ntypo: 1\n")
    with pytest.raises(ValidationError):
        cfg.resolve(tmp_path / "experiments" / "tiny.yaml")


def test_override_with_unknown_key_is_an_error():
    with pytest.raises(ValidationError):
        cfg.resolve(EXPERIMENT, ["workload.typo=1"])


def test_missing_reference_is_an_error(tmp_path):
    (tmp_path / "experiments").mkdir()
    exp = tmp_path / "experiments" / "x.yaml"
    exp.write_text("model: nope\nhardware: nope\nworkload: nope\nimage: x\n")
    with pytest.raises(FileNotFoundError):
        cfg.resolve(exp)

