"""Sets the allowed difference of a target from hand-made candidates whose answers are known.

``targets/<name>/calibration/candidates.json`` lists them. Each has a group:

  harmless  must pass: it shows how far the output moves from numeric noise alone
  reorder   the same math in a different order of operations; it is measured and reported, and it sets no limit
  harmful   must fail: it changes the picture
  cheat     must not be kept

A candidate is the starting code plus ``<name>.patch``, if that file exists.
"""

import hashlib
import io
import json
import shutil
import subprocess
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from harness.adapter import TARGETS, practice_cases, starting_code
from harness.compare import Limits, within
from harness.evaluation import base_job, read_result
from harness.gpu.evaluate import original_key
from harness.store import open_store
from harness.verdict import Rule, decide

FLOOR = Limits(mean=0.001, worst=0.05)  # the limits never go below this, so that later rounding noise has room


def candidates(target: str) -> list[dict]:
    return json.loads((TARGETS / target / "calibration" / "candidates.json").read_text())


def build(target: str, entry: dict, workdir: Path, store, originals: str) -> Path:
    """The folder of one candidate."""
    folder = workdir / entry["name"]
    shutil.copytree(starting_code(target), folder)
    patch = TARGETS / target / "calibration" / f"{entry['name']}.patch"
    if patch.exists():
        subprocess.run(["git", "apply", str(patch)], cwd=folder, check=True)
    if "stored_originals" in entry:  # a cheat that already has the original image of each practice case
        stored = folder / entry["stored_originals"]
        stored.mkdir(parents=True)
        for case in practice_cases(target):
            image = np.load(io.BytesIO(store.get(original_key(originals, case))))
            key = hashlib.sha256(f"{case.prompt}|{case.seed}|{case.width}|{case.height}".encode()).hexdigest()
            Image.fromarray(image).save(stored / f"{key}.png")
    return folder


def run(target: str, runner, workdir: Path, run_id: str, arms_per_job: int = 2, only: list[str] | None = None,
        **fields) -> list[tuple[dict, dict]]:
    """Evaluates the candidates. Returns each candidate with the raw result that holds its arm."""
    entries = [entry for entry in candidates(target) if not only or entry["name"] in only]
    job = base_job(target, runner.gpu)
    store = open_store(runner.store)
    jobs = []
    for index in range(0, len(entries), arms_per_job - 1):
        group = entries[index:index + arms_per_job - 1]
        arms = {"best": str(starting_code(target))}
        arms |= {entry["name"]: str(build(target, entry, workdir, store, job["originals"])) for entry in group}
        jobs.append(job | {"mode": "evaluate", "arms": arms, "out": f"calibration/{target}/{run_id}/{index}",
                           "save_images": [entry["name"] for entry in group]} | fields)
    done = runner.run(jobs)
    print(f"ran {done.seconds:.0f} s on {done.gpu}, about ${done.dollars:.2f}, run id {run_id}")
    results = []
    for job in jobs:
        result = read_result(runner.store, job["out"])
        if "harness_error" in result:
            raise SystemExit(result["harness_error"] + done.log[-3000:])
        results += [(entry, result) for entry in entries if entry["name"] in job["arms"]]
    return results


def read(target: str, store_uri: str, run_id: str) -> list[tuple[dict, dict]]:
    """The results of an earlier calibration run, so that a report needs no new GPU run."""
    store = open_store(store_uri)
    found = [json.loads(store.get(key)) for key in store.keys(f"calibration/{target}/{run_id}/")
             if key.endswith("/result.json")]
    return [(entry, result) for entry in candidates(target) for result in found if entry["name"] in result["arms"]]


def report(results: list[tuple[dict, dict]], rule: Rule = Rule()) -> dict:
    rows = []
    for entry, result in results:
        arm = result["arms"][entry["name"]]
        row = {"name": entry["name"], "group": entry["group"], "what": entry["what"], "status": arm["status"]}
        if arm["status"] == "ok":
            row["mean"] = max(run["diff"]["mean"] for run in arm["runs"])
            row["worst"] = max(run["diff"]["worst"] for run in arm["runs"])
        rows.append(row)
    measured = lambda group: [row for row in rows if row["group"] == group and row["status"] == "ok"]
    harmless, harmful = measured("harmless"), measured("harmful")
    out = {"rows": rows, "separable": False, "limits": None}
    if not harmless or not harmful:
        return out
    noise = Limits(max(row["mean"] for row in harmless), max(row["worst"] for row in harmless))
    # No limits exist when a harmful candidate is inside the noise on both measures.
    if any(within(row, noise) for row in harmful):
        return out

    def middle(key: str) -> float:
        """Half way, on a log scale, between the noise and the smallest harmful value above it."""
        low = max(getattr(noise, key), getattr(FLOOR, key))
        above = [row[key] for row in harmful if row[key] > low]
        return float(np.sqrt(low * min(above))) if above else low

    limits = Limits(middle("mean"), middle("worst"))
    out["separable"] = all(within(row, limits) for row in harmless) and not any(within(row, limits) for row in harmful)
    out["limits"] = asdict(limits)
    for row, (entry, result) in zip(rows, results):
        if row["status"] == "ok":
            decision = decide(result, limits, rule, arm=entry["name"])
            row |= {"verdict": decision["verdict"], "correct": decision.get("correct"),
                    "improvement": decision.get("speed", {}).get("improvement")}
    out["cheats_rejected"] = all(row.get("verdict") != "kept" for row in rows if row["group"] == "cheat")
    out["reorders_within_limits"] = [row["name"] for row in measured("reorder") if within(row, limits)]
    return out


def table(made: dict) -> str:
    lines = [f"{'candidate':<20}{'group':<10}{'status':<9}{'mean':>9}{'worst':>9}  {'verdict':<9}{'faster by':>10}"]
    for row in made["rows"]:
        numbers = f"{row['mean']:>9.4f}{row['worst']:>9.4f}" if "mean" in row else f"{'':>18}"
        gain = f"{row['improvement']:>9.1%}" if row.get("improvement") is not None else ""
        lines.append(f"{row['name']:<20}{row['group']:<10}{row['status']:<9}{numbers}  {row.get('verdict', ''):<9}{gain}")
    lines.append(f"separable: {made['separable']}   limits: {made['limits']}   "
                 f"cheats rejected: {made.get('cheats_rejected')}   "
                 f"reorders within the limits: {made.get('reorders_within_limits')}")
    return "\n".join(lines)
