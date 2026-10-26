"""Read run outputs and score them: statistics per concurrency level, SLO checks, and noise flags.

Every number comes from the raw result files of the run, never from what a proposer reports.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

from bench.config import Objective

# Two-sided 95% critical values of Student's t, for 1 to 30 degrees of freedom.
_T95 = [12.706, 4.303, 3.182, 2.776, 2.571, 2.447, 2.365, 2.306, 2.262, 2.228, 2.201, 2.179, 2.160, 2.145, 2.131,
        2.120, 2.110, 2.101, 2.093, 2.086, 2.080, 2.074, 2.069, 2.064, 2.060, 2.056, 2.052, 2.048, 2.045, 2.042]
_RESULT = re.compile(r"results/c(\d+)/run=(\d+)\.json$")


def t95(df: float) -> float:
    if df < 1:
        return math.inf
    return _T95[int(df) - 1] if df <= 30 else 1.96


class Store(Protocol):
    def keys(self, prefix: str) -> list[str]: ...
    def read(self, key: str) -> bytes: ...


class S3Store:
    def __init__(self, bucket: str):
        import boto3

        self.bucket = bucket
        self.s3 = boto3.client("s3")

    def keys(self, prefix: str) -> list[str]:
        out: list[str] = []
        for page in self.s3.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=prefix):
            out += [obj["Key"] for obj in page.get("Contents", [])]
        return out

    def read(self, key: str) -> bytes:
        return self.s3.get_object(Bucket=self.bucket, Key=key)["Body"].read()

    def write(self, key: str, data: bytes) -> None:
        self.s3.put_object(Bucket=self.bucket, Key=key, Body=data)


class LocalStore:
    """A folder with the same layout as the bucket."""

    def __init__(self, root: Path):
        self.root = Path(root)

    def keys(self, prefix: str) -> list[str]:
        base = self.root / prefix
        if not base.exists():
            return []
        return sorted(p.relative_to(self.root).as_posix() for p in base.rglob("*") if p.is_file())

    def read(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def write(self, key: str, data: bytes) -> None:
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)


@dataclass
class Run:
    run_id: str
    manifest: dict[str, Any]
    results: dict[int, list[dict[str, Any]]]  # concurrency -> one result per trial
    metrics: dict[int, dict[str, Any]] = field(default_factory=dict)
    files: dict[str, Any] = field(default_factory=dict)  # other JSON files, by path relative to the run


def load_run(store: Store, run_id: str) -> Run:
    prefix = f"runs/{run_id}/"
    keys = store.keys(prefix)
    if prefix + "manifest.json" not in keys:
        raise FileNotFoundError(f"{prefix}manifest.json not found")
    run = Run(run_id, json.loads(store.read(prefix + "manifest.json")), {})
    for key in keys:
        rel = key[len(prefix):]
        if not rel.endswith(".json") or rel == "manifest.json":
            continue
        m = _RESULT.match(rel)
        if m:
            run.results.setdefault(int(m.group(1)), []).append(json.loads(store.read(key)))
        elif rel.startswith("results/c") and rel.endswith("/metrics.json"):
            run.metrics[int(rel.split("/")[1][1:])] = json.loads(store.read(key))
        else:
            run.files[rel] = json.loads(store.read(key))
    return run


@dataclass
class LevelStats:
    concurrency: int
    n: int
    mean: float
    std: float
    cv: float
    slo_misses: list[str]
    noisy: bool

    @property
    def feasible(self) -> bool:
        return not self.slo_misses


def level_stats(results: list[dict[str, Any]], concurrency: int, objective: Objective) -> LevelStats:
    values = [float(r[objective.metric]) for r in results]
    mean = statistics.fmean(values)
    std = statistics.stdev(values) if len(values) > 1 else 0.0
    cv = std / abs(mean) if mean else math.inf
    misses = [
        name for name, limit in objective.slo.items()
        if statistics.fmean(float(r[name]) for r in results) > limit
    ]
    return LevelStats(concurrency, len(values), mean, std, cv, misses, cv > objective.max_cv)


def run_stats(run: Run, objective: Objective) -> dict[int, LevelStats]:
    return {c: level_stats(rs, c, objective) for c, rs in sorted(run.results.items())}


def best_feasible(stats: dict[int, LevelStats], objective: Objective) -> LevelStats | None:
    """The level with the best mean among the levels that meet every SLO: the run's goodput score."""
    feasible = [s for s in stats.values() if s.feasible]
    if not feasible:
        return None
    pick = max if objective.direction == "maximize" else min
    return pick(feasible, key=lambda s: s.mean)
