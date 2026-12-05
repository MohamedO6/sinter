"""Builds the jobs of an evaluation, runs them, and reads the raw result."""

import hashlib
import json
from pathlib import Path

from harness.adapter import TARGETS, starting_code
from harness.compare import Limits
from harness.config import gpu_type
from harness.store import open_store
from harness.workload import DEFAULT, hidden_key, shares


def code_hash(folder: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(folder.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            digest.update(str(path.relative_to(folder)).encode() + b"\0" + path.read_bytes() + b"\0")
    return digest.hexdigest()[:12]


def base_job(target: str, gpu: str, option: str = "", workload: str = DEFAULT) -> dict:
    """The originals belong to one target, one GPU type (whatever the count of GPUs a run sees), one version of the
    starting code and one set of the target's options (``harness.adapter.option_text``; none for the default run). The cases are those of
    ``workload`` (``harness.workload``), and the originals of every workload share one prefix. The job holds the
    shares of the kinds when they differ; with none, each kind counts the same."""
    originals = f"originals/{target}/{gpu_type(gpu)[0]}/{code_hash(starting_code(target))}" + (f"/{option}" if option else "")
    weights = shares(target, workload)
    return {"target": target, "gpu": gpu, "hidden_cases": hidden_key(target, workload),
            "originals": originals} | ({"option": option} if option else {}) | (
        {"workload": workload} if workload != DEFAULT else {}) | (
        {"shares": weights} if len(set(weights.values())) > 1 else {})


def originals_job(target: str, gpu: str, out: str, option: str = "", workload: str = DEFAULT, **fields) -> dict:
    return base_job(target, gpu, option, workload) | {"mode": "originals", "out": out,
                                                      "arms": {"original": str(starting_code(target))}} | fields


def evaluation_job(target: str, gpu: str, out: str, best: Path, candidate: Path, option: str = "",
                   workload: str = DEFAULT, **fields) -> dict:
    arms = {"best": str(best), "candidate": str(candidate)}
    return base_job(target, gpu, option, workload) | {"mode": "evaluate", "arms": arms, "out": out} | fields


def read_result(store_uri: str, out: str) -> dict:
    return json.loads(open_store(store_uri).get(f"{out}/result.json"))


def limits_key(gpu: str, option: str = "", workload: str = DEFAULT) -> str:
    """The key of ``limits.json``: the GPU type without the count, then the options of the run and ``workload=<name>`` for a workload
    other than the default, each after a space."""
    return " ".join([gpu_type(gpu)[0]] + ([option] if option else []) + ([f"workload={workload}"] if workload != DEFAULT else []))


def limits(target: str, gpu: str, option: str = "", workload: str = DEFAULT) -> Limits:
    """The allowed difference of a target on a GPU type with a set of options, with its step limits if it has them.
    Calibration writes the file, and it is in git. A workload with no limits of its own has those of the default
    workload: the limits bound the difference of one output from its original, whatever the kind."""
    path = TARGETS / target / "limits.json"
    known = json.loads(path.read_text()) if path.exists() else {}
    key = next((key for key in (limits_key(gpu, option, workload), limits_key(gpu, option)) if key in known), None)
    if key is None:
        raise SystemExit(f"No allowed difference is set for {target} on {limits_key(gpu, option)}. Run "
                         "`sinter calibrate --write` first.")
    return Limits.of(known[key])
