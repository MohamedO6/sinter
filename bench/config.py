"""Load an experiment and its model, hardware, and workload files into one resolved run config."""

from __future__ import annotations

import copy
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Sequence

import yaml
from pydantic import BaseModel, ConfigDict

from bench import overlays as ovl


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class ModelRef(_Strict):
    name: str
    hf_repo: str
    revision: str


class Model(ModelRef):
    vllm_args: dict[str, Any] = {}


class Hardware(_Strict):
    name: str
    gpu: str
    gpu_count: int = 1
    usd_per_gpu_hour: float | None = None  # for cost records only; not part of spec_hash


class Workload(_Strict):
    """`dataset: custom` replays a JSONL prompt file at `dataset_path` (an `s3://` URI or a path on the GPU host).
    `dataset: hf` reads the Hugging Face dataset whose ID is `dataset_path`, for example `likaixin/InstructCoder`.

    For a replay, `input_len` is unused and `output_len: -1` keeps each request's `output_tokens` from the file.
    """

    name: str
    dataset: str = "random"
    dataset_path: str | None = None
    input_len: int | None = None
    output_len: int
    num_prompts: int
    concurrency: list[int]
    seed: int = 0
    ignore_eos: bool = True
    warmup_prompts: int = 0


class Objective(_Strict):
    """How to score and compare runs. It is not part of `spec_hash`, because it does not change the run.

    `slo` maps a result field to its maximum, for example `{p99_ttft_ms: 500}`. A level that misses one is infeasible.
    A level is noisy when the CV of `metric` over its trials is above `max_cv`.
    A delta counts as a win or loss only when it is at least `min_effect` and its 95% interval excludes zero.
    """

    metric: str = "output_throughput"
    direction: Literal["maximize", "minimize"] = "maximize"
    slo: dict[str, float] = {}
    max_cv: float = 0.05
    min_effect: float = 0.03
    quality_tolerance: float = 0.02  # an eval score drop larger than this, and significant, is a regression
    acceptance_tolerance: float = 0.02  # a drop in speculative-decoding acceptance at any position larger than this


class Evals(_Strict):
    """Quality checks that run against the server after the benchmark. Not part of `spec_hash`.

    `chat_template_kwargs` goes to each request, for example `{enable_thinking: false}`.
    `tools` needs the server flags `enable_auto_tool_choice` and `tool_call_parser`; without them it is skipped.
    """

    tasks: list[Literal["gsm8k", "needle", "tools"]] = []
    limit: int = 200
    needle_items: int = 20
    needle_tokens: int = 8000
    max_tokens: int = 1024
    concurrency: int = 32
    chat_template_kwargs: dict[str, Any] = {}


class Profile(_Strict):
    """A torch profiler trace of one short benchmark call, on its own server after the measured trials."""

    concurrency: int = 8
    num_prompts: int = 32


class Experiment(_Strict):
    model: str
    hardware: str
    workload: str
    image: str
    trials: int = 1
    overrides: dict[str, Any] = {}
    tags: list[str] = []
    objective: Objective = Objective()
    evals: Evals = Evals()
    overlays: dict[str, str] = {}  # site-packages target -> source file, relative to the repo root
    profile: Profile | None = None


OPTIONAL_HASH_FIELDS = [("workload", "dataset_path"), ("workload", "input_len")]


class RunConfig(_Strict):
    """Everything that decides the result of a run. `spec_hash` hashes this."""

    model: ModelRef
    hardware: Hardware
    workload: Workload
    image: str
    trials: int
    vllm_args: dict[str, Any]
    overlays: list[dict[str, Any]] = []  # target, source, sha256, content; see bench/overlays.py

    def spec_hash(self) -> str:
        data = self.model_dump(exclude={"trials": True, "hardware": {"usd_per_gpu_hour"}})
        if data["overlays"]:
            data["overlays"] = [{"target": o["target"], "sha256": o["sha256"]} for o in data["overlays"]]
        else:
            data.pop("overlays")
        # Optional fields that are unset stay out of the hash, so adding such a field keeps the old hashes.
        for section, key in OPTIONAL_HASH_FIELDS:
            if data[section].get(key) is None:
                data[section].pop(key, None)
        canonical = json.dumps(data, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode()).hexdigest()


def _load_yaml(path: Path) -> dict[str, Any]:
    data = yaml.safe_load(path.read_text()) or {}
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a mapping")
    return data


def _load_named(root: Path, kind: str, name: str) -> dict[str, Any]:
    path = root / kind / f"{name}.yaml"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found")
    return {"name": name, **_load_yaml(path)}


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    out = copy.deepcopy(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(out.get(key), dict):
            out[key] = deep_merge(out[key], value)
        else:
            out[key] = copy.deepcopy(value)
    return out


def parse_set(items: Sequence[str]) -> dict[str, Any]:
    """Turn ["vllm_args.max_num_seqs=256"] into {"vllm_args": {"max_num_seqs": 256}}."""
    out: dict[str, Any] = {}
    for item in items:
        key, sep, raw = item.partition("=")
        if not sep or not key:
            raise ValueError(f"--set {item!r}: expected KEY=VALUE")
        value = yaml.safe_load(raw)
        node = out
        *parents, leaf = key.split(".")
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return out


def resolve(experiment_path: Path, sets: Sequence[str] = ()) -> tuple[RunConfig, Experiment, dict[str, Any]]:
    """Return the run config, the experiment, and the CLI overrides.

    Merge order: model `vllm_args`, then experiment `overrides`, then `--set`.
    `--set experiment.<field>=...` changes the experiment itself first, for example `experiment.model=<name>`.
    Configs live next to the experiment: `<root>/experiments/x.yaml` refers to `<root>/models/`, and so on.
    """
    cli_overrides = parse_set(sets)
    experiment = Experiment(**deep_merge(_load_yaml(experiment_path), cli_overrides.pop("experiment", {})))
    root = experiment_path.resolve().parent.parent
    model = Model(**_load_named(root, "models", experiment.model))

    data = {
        "model": model.model_dump(exclude={"vllm_args"}),
        "hardware": Hardware(**_load_named(root, "hardware", experiment.hardware)).model_dump(),
        "workload": Workload(**_load_named(root, "workloads", experiment.workload)).model_dump(),
        "image": experiment.image,
        "trials": experiment.trials,
        "vllm_args": model.vllm_args,
        "overlays": ovl.resolve(root.parent, experiment.overlays),
    }
    data = deep_merge(data, experiment.overrides)
    data = deep_merge(data, cli_overrides)
    return RunConfig(**data), experiment, cli_overrides


def make_run_id(config: RunConfig, now: datetime | None = None) -> str:
    now = now or datetime.now(timezone.utc)
    return f"{now:%Y%m%d-%H%M%S}-{config.model.name}-{config.hardware.name}-{config.spec_hash()[:6]}"


class Screen(_Strict):
    """An external predictor that ranks candidates before they use GPUs.

    `command` reads `{"candidates": [{"point", "config"}]}` as JSON on stdin and prints a JSON list with one predicted
    score per candidate (higher is better, `null` for unknown). Each round draws `pool` points from the proposer and
    runs the best `keep` of them, plus every unknown one.
    """

    command: list[str]
    pool: int = 20
    keep: int = 5


class Search(_Strict):
    """A search: candidates over `space`, each run paired against the incumbent on one host.

    `space` maps a `--set` key to its allowed values, for example `vllm_args.max_num_seqs: [64, 128, 256]` or
    `experiment.model: [qwen3.8-27b-fp8, ...]`. The incumbent starts as the experiment with no changes.
    A win is accepted only if its confirmation and holdout pairs end in `win` or `tie`.
    """

    name: str
    experiment: str
    space: dict[str, list[Any]]
    proposer: Literal["random", "tpe", "llm"] = "random"
    llm_model: str = "claude-opus-5-5"  # for proposer: llm
    budget_gpu_hours: float
    max_candidates: int = 20
    seed: int = 0
    tags: list[str] = []
    holdout_workloads: list[str] = []  # a win must also not lose on each of these
    confirm: bool = True  # also re-run a win on the tuning workload with unseen prompts
    holdout_seed: int = 1_000_000  # the workload seed for confirmation and holdout runs
    screen: Screen | None = None  # only with proposer random or tpe


def load_search(path: Path) -> Search:
    return check_search(Search(name=path.stem, **_load_yaml(path)))


def check_search(search: Search) -> Search:
    if search.screen and search.proposer == "llm":
        raise ValueError("screen works with proposer random or tpe; the llm proposer proposes one change at a time")
    return search
