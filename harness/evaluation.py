"""Builds the jobs of an evaluation, runs them, and reads the raw result."""

import hashlib
import json
from pathlib import Path

from harness.adapter import TARGETS, starting_code
from harness.compare import Limits
from harness.store import open_store


def code_hash(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(folder)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


def base_job(target: str, gpu: str, option: str = "") -> dict:
    """The originals belong to one target, one GPU type, one version of the starting code and one set of the
    target's options (``harness.adapter.option_text``; none for the default run)."""
    originals = f"originals/{target}/{gpu}/{code_hash(starting_code(target))}" + (f"/{option}" if option else "")
    return {"target": target, "gpu": gpu, "hidden_cases": f"targets/{target}/kinds/hidden.json",
            "originals": originals} | ({"option": option} if option else {})


def originals_job(target: str, gpu: str, out: str, option: str = "", **fields) -> dict:
    return base_job(target, gpu, option) | {"mode": "originals", "arms": {"original": str(starting_code(target))},
                                            "out": out} | fields


def evaluation_job(target: str, gpu: str, out: str, best: Path, candidate: Path, option: str = "",
                   **fields) -> dict:
    arms = {"best": str(best), "candidate": str(candidate)}
    return base_job(target, gpu, option) | {"mode": "evaluate", "arms": arms, "out": out} | fields


def read_result(store_uri: str, out: str) -> dict:
    return json.loads(open_store(store_uri).get(f"{out}/result.json"))


def limits_key(gpu: str, option: str = "") -> str:
    """The key of ``limits.json``: the GPU type, and the options of the run after a space when it has any."""
    return f"{gpu} {option}" if option else gpu


def limits(target: str, gpu: str, option: str = "") -> Limits:
    """The allowed difference of a target on a GPU type with a set of options, with its step limits if it has them.
    Calibration writes the file, and it is in git."""
    path = TARGETS / target / "limits.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    key = limits_key(gpu, option)
    if key not in known:
        raise SystemExit(f"No allowed difference is set for {target} on {key}. Run `harness calibrate --write` first.")
    return Limits.of(known[key])
