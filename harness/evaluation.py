"""Builds the jobs of an evaluation, runs them, and reads the raw result."""

import hashlib
import json
from pathlib import Path

from harness.adapter import TARGETS, starting_code
from harness.compare import Limits
from harness.store import open_store
from harness.verdict import Rule


def code_hash(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(folder)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


def base_job(target: str, gpu: str) -> dict:
    """The originals belong to one target, one GPU type and one version of the starting code."""
    return {"target": target, "gpu": gpu, "hidden_cases": f"targets/{target}/kinds/hidden.json",
            "originals": f"originals/{target}/{gpu}/{code_hash(starting_code(target))}"}


def originals_job(target: str, gpu: str, out: str, **fields) -> dict:
    return base_job(target, gpu) | {"mode": "originals", "arms": {"original": str(starting_code(target))},
                                    "out": out} | fields


def evaluation_job(target: str, gpu: str, out: str, best: Path, candidate: Path, **fields) -> dict:
    arms = {"best": str(best), "candidate": str(candidate)}
    return base_job(target, gpu) | {"mode": "evaluate", "arms": arms, "out": out} | fields


def read_result(store_uri: str, out: str) -> dict:
    return json.loads(open_store(store_uri).get(f"{out}/result.json"))


def rule(target: str) -> Rule:
    """The verdict rule of a target: the defaults, with the values in the target's rule.json in their place."""
    path = TARGETS / target / "rule.json"
    return Rule(**json.loads(path.read_text())) if path.exists() else Rule()


def limits(target: str, gpu: str) -> Limits:
    """The allowed difference of a target on a GPU type. Calibration writes the file, and it is in git."""
    path = TARGETS / target / "limits.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    if gpu not in known:
        raise SystemExit(f"No allowed difference is set for {target} on {gpu}. Run `harness calibrate --write` first.")
    return Limits(**known[gpu])
