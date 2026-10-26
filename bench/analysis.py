"""Read run outputs and score them: statistics per concurrency level, SLO checks, and noise flags.

Every number comes from the raw result files of the run, never from what a proposer reports.
"""

from __future__ import annotations

import json
import math
import re
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone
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
    def write(self, key: str, data: bytes) -> None: ...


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

    @property
    def objective(self) -> Objective:
        """The objective the run was made with. A comparison uses the candidate's."""
        return Objective(**self.manifest.get("objective", {}))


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
    # With one trial the noise is unknown, so the level counts as noisy.
    return LevelStats(concurrency, len(values), mean, std, cv, misses, len(values) < 2 or cv > objective.max_cv)


def run_stats(run: Run, objective: Objective) -> dict[int, LevelStats]:
    return {c: level_stats(rs, c, objective) for c, rs in sorted(run.results.items())}


def best_feasible(stats: dict[int, LevelStats], objective: Objective) -> LevelStats | None:
    """The level with the best mean among the levels that meet every SLO: the run's goodput score."""
    feasible = [s for s in stats.values() if s.feasible]
    if not feasible:
        return None
    pick = max if objective.direction == "maximize" else min
    return pick(feasible, key=lambda s: s.mean)


@dataclass
class LevelVerdict:
    """`delta` and its 95% interval are relative to the baseline mean, signed so that positive is better."""

    concurrency: int
    base: LevelStats
    cand: LevelStats
    delta: float
    ci: tuple[float, float]
    verdict: str  # win, loss, tie, noisy, slo_miss, slo_met, infeasible


@dataclass
class Comparison:
    levels: list[LevelVerdict]
    verdict: str  # win, loss, tie, noisy, quality_regression, acceptance_regression, incomparable
    reasons: list[str] = field(default_factory=list)

    def summary(self) -> dict[str, Any]:
        return {
            "verdict": self.verdict,
            "reasons": self.reasons,
            "levels": {
                str(v.concurrency): {"verdict": v.verdict, "delta": round(v.delta, 4),
                                     "ci": [round(v.ci[0], 4), round(v.ci[1], 4)],
                                     "base_mean": v.base.mean, "cand_mean": v.cand.mean}
                for v in self.levels
            },
        }


def _level_verdict(base: LevelStats, cand: LevelStats, objective: Objective) -> LevelVerdict:
    sign = 1.0 if objective.direction == "maximize" else -1.0
    scale = abs(base.mean) or 1.0
    diff = sign * (cand.mean - base.mean) / scale
    var_b = (base.std / scale) ** 2 / base.n
    var_c = (cand.std / scale) ** 2 / cand.n
    se = math.sqrt(var_b + var_c)
    if se == 0:
        ci = (diff, diff)
    else:
        # Welch-Satterthwaite degrees of freedom.
        terms = sum(v**2 / (n - 1) for v, n in ((var_b, base.n), (var_c, cand.n)) if n > 1)
        df = se**4 / terms if terms else math.inf
        half = t95(df) * se
        ci = (diff - half, diff + half)
    if not base.feasible and not cand.feasible:
        verdict = "infeasible"
    elif base.noisy or cand.noisy:  # an SLO flip on noisy data is noise too
        verdict = "noisy"
    elif base.feasible and not cand.feasible:
        verdict = "slo_miss"
    elif cand.feasible and not base.feasible:
        verdict = "slo_met"
    elif diff >= objective.min_effect and ci[0] > 0:
        verdict = "win"
    elif diff <= -objective.min_effect and ci[1] < 0:
        verdict = "loss"
    else:
        verdict = "tie"
    return LevelVerdict(base.concurrency, base, cand, diff, ci, verdict)


def eval_scores(run: Run) -> dict[str, dict[str, Any]]:
    """The eval results that have a score, by task."""
    return {rel[len("evals/"):-len(".json")]: data for rel, data in run.files.items()
            if rel.startswith("evals/") and "score" in data}


def quality_regressions(base: Run, cand: Run, objective: Objective) -> list[str]:
    """Tasks whose score dropped by more than the tolerance, with a one-sided 95% significance check.

    A task that the baseline scored and the candidate did not is a regression too.
    """
    out = []
    b_scores, c_scores = eval_scores(base), eval_scores(cand)
    for task, b in sorted(b_scores.items()):
        c = c_scores.get(task)
        if c is None:
            out.append(f"{task}: no candidate score")
            continue
        drop = b["score"] - c["score"]
        pooled = (b["correct"] + c["correct"]) / (b["n"] + c["n"])
        se = math.sqrt(pooled * (1 - pooled) * (1 / b["n"] + 1 / c["n"]))
        if drop > objective.quality_tolerance and drop > 1.645 * se:
            out.append(f"{task}: {c['score']:.3f} vs {b['score']:.3f}")
    return out


def acceptance_per_pos(run: Run) -> list[float]:
    """Speculative-decoding acceptance per draft position over all levels. Empty without speculative decoding."""
    drafts = sum(m.get("spec_decode_num_drafts", 0.0) for m in run.metrics.values())
    if not drafts:
        return []
    positions = sorted({int(k.rsplit("_", 1)[1]) for m in run.metrics.values() for k in m
                        if k.startswith("spec_decode_accepted_pos_")})
    return [sum(m.get(f"spec_decode_accepted_pos_{i}", 0.0) for m in run.metrics.values()) / drafts
            for i in positions]


def acceptance_regressions(base: Run, cand: Run, objective: Objective) -> list[str]:
    """Positions where the candidate's drafter is accepted less often than the baseline's.

    Only runs that both use speculative decoding are checked, so a worse drafter rolls back to the incumbent.
    """
    b, c = acceptance_per_pos(base), acceptance_per_pos(cand)
    if not b or not c:
        return []
    return [f"acceptance at position {i}: {c[i]:.3f} vs {b[i]:.3f}"
            for i in range(min(len(b), len(c))) if c[i] < b[i] - objective.acceptance_tolerance]


def _setup(run: Run) -> tuple[Any, Any]:
    config = run.manifest.get("config", {})
    return config.get("workload"), (config.get("hardware") or {}).get("name")


def compare(base: Run, cand: Run, objective: Objective) -> Comparison:
    """Compare the candidate with the baseline at each concurrency level that both ran.

    The overall verdict is `quality_regression` if an eval score dropped, else `acceptance_regression` if the
    speculative-decoding acceptance dropped at a draft position, else `loss` if any level loses or misses an SLO that the baseline met, else `noisy` if any level
    is noisy, else `win` if any level wins or newly meets the SLOs, else `tie`.
    """
    if _setup(base) != _setup(cand):
        return Comparison([], "incomparable", ["the runs used different workloads or hardware"])
    for run in (base, cand):
        if run.manifest.get("status") != "succeeded":
            return Comparison([], "incomparable", [f"{run.run_id} did not succeed"])
    sb, sc = run_stats(base, objective), run_stats(cand, objective)
    levels = [_level_verdict(sb[c], sc[c], objective) for c in sorted(set(sb) & set(sc))]
    if not levels:
        return Comparison([], "incomparable", ["no common concurrency levels"])
    verdicts = {v.verdict for v in levels}
    regressions = quality_regressions(base, cand, objective)
    if regressions:
        return Comparison(levels, "quality_regression", regressions)
    acceptance = acceptance_regressions(base, cand, objective)
    if acceptance:
        return Comparison(levels, "acceptance_regression", acceptance)
    if verdicts & {"loss", "slo_miss"}:
        overall = "loss"
    elif "noisy" in verdicts:
        overall = "noisy"
    elif verdicts & {"win", "slo_met"}:
        overall = "win"
    else:
        overall = "tie"
    return Comparison(levels, overall)


def record_outcome(store: Store, cand: Run, base: Run, result: Comparison, decided_by: str, **extra: Any) -> None:
    """Write `runs/<candidate>/outcome.json`: the verdict against the baseline. The manifest stays as the worker wrote it."""
    outcome = {"run_id": cand.run_id, "baseline_run_id": base.run_id, **result.summary(), "decided_by": decided_by,
               "decided_at": datetime.now(timezone.utc).isoformat(), **extra}
    store.write(f"runs/{cand.run_id}/outcome.json", json.dumps(outcome, indent=2).encode())
