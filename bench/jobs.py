"""Jobs: a resolved run config with the labels a run records, as the worker receives it."""

from __future__ import annotations

import subprocess
from datetime import datetime
from pathlib import Path
from typing import Any, Sequence

from bench import config as cfg


def _git() -> dict[str, Any]:
    def git(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True).stdout.strip()

    return {"commit": git("rev-parse", "HEAD"), "dirty": bool(git("status", "--porcelain"))}


def build_job(experiment: Path, sets: Sequence[str] = (), tags: Sequence[str] = (), parent: str | None = None,
              hypothesis: str | None = None, now: datetime | None = None) -> dict[str, Any]:
    config, exp, cli_overrides = cfg.resolve(Path(experiment), sets)
    return {
        "run_id": cfg.make_run_id(config, now),
        "spec_hash": config.spec_hash(),
        "experiment": str(experiment),
        "config": config.model_dump(),
        "overrides": {"experiment": exp.overrides, "cli": cli_overrides},
        "tags": [*exp.tags, *tags],
        "objective": exp.objective.model_dump(),
        "evals": exp.evals.model_dump(),
        "profile": exp.profile.model_dump() if exp.profile else None,
        "git": _git(),
        "parent_run_id": parent,
        "hypothesis": hypothesis,
    }


def build_pair(baseline: dict[str, Any], candidate: dict[str, Any]) -> dict[str, Any]:
    """Two jobs that run on one host in alternating rounds. Both arms run the candidate's number of trials.

    The lineage (parent and hypothesis) belongs to the candidate, so the baseline arm has none.
    """
    for key in ("image", "hardware"):
        if baseline["config"][key] != candidate["config"][key]:
            raise ValueError(f"a pair must use the same {key} for both arms")
    baseline = {**baseline, "config": {**baseline["config"], "trials": candidate["config"]["trials"]},
                "parent_run_id": None, "hypothesis": None}
    pair_id = candidate["run_id"].rsplit("-", 1)[0] + "-pair"
    runs = [{**job, "run_id": f"{job['run_id']}-{arm}", "pair_id": pair_id, "arm": arm}
            for job, arm in ((baseline, "base"), (candidate, "cand"))]
    return {"pair_id": pair_id, "rounds": candidate["config"]["trials"], "runs": runs}


def runs(job: dict[str, Any]) -> list[dict[str, Any]]:
    """The run jobs of a job: itself, or the two arms of a pair."""
    return job["runs"] if "runs" in job else [job]
