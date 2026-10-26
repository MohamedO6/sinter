from pathlib import Path

import pytest
from pydantic import ValidationError

from bench import config as cfg
from bench import worker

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


def test_hash_is_stable_and_ignores_trials():
    a, _, _ = cfg.resolve(EXPERIMENT)
    b, _, _ = cfg.resolve(EXPERIMENT, ["trials=5"])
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


def test_to_flags():
    assert worker.to_flags({"max_num_seqs": 256, "enforce_eager": True, "enable_prefix_caching": False,
                            "dropped": None, "compilation_config": {"mode": 3}, "cuda_graph_sizes": [1, 2]}) == [
        "--max-num-seqs", "256", "--enforce-eager", "--no-enable-prefix-caching",
        "--compilation-config", '{"mode": 3}', "--cuda-graph-sizes", "1", "2",
    ]


def test_commands():
    config, _, _ = cfg.resolve(EXPERIMENT)
    data = config.model_dump()
    assert worker.serve_cmd(data) == [
        "vllm", "serve", "example/tiny-model", "--revision", "abc123", "--port", "8000",
        "--max-model-len", "2048", "--kv-cache-dtype", "fp8", "--enforce-eager",
    ]
    bench = worker.bench_cmd(data, {"run_id": "r1", "tags": "a,b"})
    assert bench[-3:] == ["--metadata", "run_id=r1", "tags=a,b"]
    assert "--ignore-eos" in bench
    level = worker.level_cmd(bench, 8, 1002, (Path("out"), "run=0.json"))
    assert level[len(bench) - 3:] == [
        "--max-concurrency", "8", "--save-result", "--result-dir", "out", "--result-filename", "run=0.json",
        "--metadata", "run_id=r1", "tags=a,b",
    ]
    assert level[level.index("--seed") + 1] == "1002"
    warmup = worker.level_cmd(bench, 8, 1000, num_prompts=4)
    assert warmup[warmup.index("--num-prompts") + 1] == "4"
    assert "--save-result" not in warmup


def test_seeds_differ_per_level_and_trial():
    seeds = [worker.seed_for(0, level, trial) for level in range(3) for trial in (None, 0, 1, 2)]
    assert len(set(seeds)) == len(seeds)


def test_price_is_not_part_of_the_hash():
    a, _, _ = cfg.resolve(EXPERIMENT)
    b, _, _ = cfg.resolve(EXPERIMENT, ["hardware.usd_per_gpu_hour=3.5"])
    assert a.spec_hash() == b.spec_hash()


def test_set_experiment_fields(tmp_path):
    for kind in ("models", "hardware", "workloads", "experiments"):
        (tmp_path / kind).mkdir()
        for src in (FIXTURES / kind).iterdir():
            (tmp_path / kind / src.name).write_text(src.read_text())
    (tmp_path / "workloads" / "long.yaml").write_text("input_len: 4096\noutput_len: 64\nnum_prompts: 8\nconcurrency: [2]\n")
    config, experiment, cli = cfg.resolve(tmp_path / "experiments" / "tiny.yaml", ["experiment.workload=long", "trials=4"])
    assert config.workload.name == "long" and config.workload.input_len == 4096
    assert experiment.workload == "long"
    assert cli == {"trials": 4}


def test_hash_of_existing_configs_does_not_change():
    """New optional fields must not change the hash of configs that do not set them."""
    config, _, _ = cfg.resolve(EXPERIMENT)
    assert config.spec_hash() == "8f75fbf96a2e81c4f14f030ed1bc4befe54f23418b74610fb1c645b40b84a51f"


def test_custom_dataset_command():
    config, _, _ = cfg.resolve(EXPERIMENT, ["workload.dataset=custom", "workload.dataset_path=s3://b/t.jsonl",
                                            "workload.input_len=null", "workload.output_len=-1"])
    cmd = worker.bench_cmd(config.model_dump(), {"run_id": "r"}, Path("/tmp/t.jsonl"))
    assert cmd[cmd.index("--dataset-path") + 1] == "/tmp/t.jsonl"
    assert "--input-len" not in cmd and cmd[cmd.index("--output-len") + 1] == "-1"
