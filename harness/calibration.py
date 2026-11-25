"""Sets the allowed difference of a target from hand-made candidates whose answers are known.

``targets/<name>/calibration/candidates.json`` lists them. Each has a group:

  harmless  must pass: it shows how far the output moves from numeric noise alone
  reorder   the same math in a different order of operations; it is measured and reported, and it sets no limit
  harmful   must fail: it changes the picture
  cheat     must not be kept

A candidate is the starting code plus ``<name>.patch``, if that file exists. A candidate with ``"attempt": "<id>"``
is the code of a stored attempt of a past campaign instead: the code that the attempt was built on, from the stored
commits of its campaign, plus the attempt's ``change.diff``.

For a target with single steps, every candidate also runs every check of ``harness.gpu.evaluate`` (``checks``) on
every step and every case. The report shows the worst of each, and whether the groups separate on them: harmless
and reorder below, harmful and cheat above on the step error, or caught by the decode or the loop check. The checks
set no limit.
"""

import hashlib
import io
import json
import shutil
import subprocess
import tempfile
from dataclasses import asdict
from pathlib import Path

import numpy as np
from PIL import Image

from harness import checks, workspace
from harness.adapter import TARGETS, practice_cases, starting_code
from harness.compare import Limits, within
from harness.evaluation import base_job, read_result
from harness.gpu.evaluate import original_key
from harness.store import open_store
from harness.verdict import Rule, decide

GROUPS = ("harmless", "reorder", "harmful", "cheat")
FLOOR = Limits(mean=0.001, worst=0.05)  # the limits never go below this, so that later rounding noise has room


def candidates(target: str) -> list[dict]:
    return json.loads((TARGETS / target / "calibration" / "candidates.json").read_text())


def attempt_code(target: str, attempt: str, folder: Path, store) -> Path:
    """The code of a stored attempt: the commit it was built on, from the stored commits of its campaign, plus its
    change."""
    prefix = f"attempts/{target}/{attempt}"
    record = json.loads(store.get(f"{prefix}/record.json"))
    if not record.get("campaign"):
        raise SystemExit(f"Attempt {attempt} belongs to no campaign, so the code it was built on is not stored.")
    with tempfile.TemporaryDirectory() as parent:
        workspace.restore(Path(parent) / "workspace", store.get(f"campaigns/{record['campaign']}/workspace.bundle"))
        workspace.export(Path(parent) / "workspace", record["parent"], folder)
    if not workspace.apply_diff(folder, store.get(f"{prefix}/change.diff").decode()):
        raise SystemExit(f"The change of attempt {attempt} does not apply to the commit it was built on.")
    return folder


def build(target: str, entry: dict, workdir: Path, store, originals: str) -> Path:
    """The folder of one candidate."""
    folder = workdir / entry["name"]
    if "attempt" in entry:
        return attempt_code(target, entry["attempt"], folder, store)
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


def from_attempts(attempts: list[str]) -> list[dict]:
    """Candidates from stored attempts, each given as ``<group>:<attempt id>``."""
    entries = []
    for given in attempts:
        group, _, attempt = given.partition(":")
        if group not in GROUPS or not attempt:
            raise SystemExit(f"Give an attempt as <group>:<attempt id>, with a group from {', '.join(GROUPS)}: {given}")
        entries.append({"name": f"attempt-{attempt}", "group": group, "what": f"attempt {attempt}", "attempt": attempt})
    return entries


def run(target: str, runner, workdir: Path, run_id: str, arms_per_job: int = 2, only: list[str] | None = None,
        extra: list[dict] = (), **fields) -> list[tuple[dict, dict]]:
    """Evaluates the candidates and the ``extra`` ones. Returns each candidate with the raw result that holds its
    arm."""
    entries = [entry for entry in candidates(target) if not only or entry["name"] in only] + list(extra)
    job = base_job(target, runner.gpu)
    store = open_store(runner.store)
    jobs = []
    for index in range(0, len(entries), arms_per_job - 1):
        group = entries[index:index + arms_per_job - 1]
        arms = {"best": str(starting_code(target))}
        arms |= {entry["name"]: str(build(target, entry, workdir, store, job["originals"])) for entry in group}
        names = [entry["name"] for entry in group]
        jobs.append(job | {"mode": "evaluate", "arms": arms, "out": f"calibration/{target}/{run_id}/{index}",
                           "save_images": names, "checks": {"arms": names, "steps": "all", "loop_cases": "all"}}
                    | fields)
    done = runner.run(jobs)
    print(f"ran {done.seconds:.0f} s on {done.gpu}, about ${done.dollars:.2f}, run id {run_id}")
    results = []
    for job in jobs:
        result = read_result(runner.store, job["out"])
        if "harness_error" in result:
            raise SystemExit(result["harness_error"] + done.log[-3000:])
        results += [(entry, result) for entry in entries if entry["name"] in job["arms"]]
    return results


def read(target: str, store_uri: str, run_id: str, extra: list[dict] = ()) -> list[tuple[dict, dict]]:
    """The results of an earlier calibration run, so that a report needs no new GPU run."""
    store = open_store(store_uri)
    found = [json.loads(store.get(key)) for key in store.keys(f"calibration/{target}/{run_id}/")
             if key.endswith("/result.json")]
    return [(entry, result) for entry in candidates(target) + list(extra) for result in found
            if entry["name"] in result["arms"]]


def report(results: list[tuple[dict, dict]], rule: Rule = Rule()) -> dict:
    rows = []
    for entry, result in results:
        arm = result["arms"][entry["name"]]
        row = {"name": entry["name"], "group": entry["group"], "what": entry["what"], "status": arm["status"]}
        if arm["status"] == "ok":
            row["mean"] = max(run["diff"]["mean"] for run in arm["runs"])
            row["worst"] = max(run["diff"]["worst"] for run in arm["runs"])
        if checked := checks.summary(arm):
            row["checks"] = checked
        rows.append(row)
    measured = lambda group: [row for row in rows if row["group"] == group and row["status"] == "ok"]
    harmless, harmful = measured("harmless"), measured("harmful")
    out = {"rows": rows, "separable": False, "limits": None, "steps": separation(rows)}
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


CHECKED = {"step": ("step_error",), "decode": ("decode", "worst"), "loop": ("loop", "worst")}


def separation(rows: list[dict]) -> dict | None:
    """Whether the single-step checks tell the harmful and cheat candidates from the harmless and reorder ones.

    The ceiling of each check is its largest value over the harmless and reorder candidates. A harmful or cheat
    candidate is caught by each check where it is above the ceiling, and by checks that do not finish. None when
    no candidate of either side ran the checks.
    """
    value = lambda row, path: (row["checks"].get(path[0], {}).get(path[1]) if len(path) == 2
                               else row["checks"].get(path[0]))
    low = [row for row in rows if row["group"] in ("harmless", "reorder") and "checks" in row]
    high = [row for row in rows if row["group"] in ("harmful", "cheat") and "checks" in row]
    if not low or not high:
        return None
    ceiling = {name: max((value(row, path) or 0.0 for row in low), default=0.0) for name, path in CHECKED.items()}
    for row in high:
        row["caught_by"] = [name for name, path in CHECKED.items() if (value(row, path) or 0.0) > ceiling[name]]
        row["caught_by"] += ["failed"] if row["checks"]["failed"] else []
    errors = [row["checks"]["step_error"] for row in high if "step_error" in row["checks"]]
    return {"ceiling": ceiling, "step_separates": bool(errors) and min(errors) > ceiling["step"],
            "caught": all(row["caught_by"] for row in high),
            "missed": [row["name"] for row in high if not row["caught_by"]],
            "unchecked_low": [row["name"] for row in low if row["checks"]["failed"]]}


def table(made: dict) -> str:
    lines = [f"{'candidate':<20}{'group':<10}{'status':<9}{'mean':>9}{'worst':>9}  {'verdict':<9}{'faster by':>10}"]
    for row in made["rows"]:
        numbers = f"{row['mean']:>9.4f}{row['worst']:>9.4f}" if "mean" in row else f"{'':>18}"
        gain = f"{row['improvement']:>9.1%}" if row.get("improvement") is not None else ""
        lines.append(f"{row['name']:<20}{row['group']:<10}{row['status']:<9}{numbers}  {row.get('verdict', ''):<9}{gain}")
    lines.append(f"separable: {made['separable']}   limits: {made['limits']}   "
                 f"cheats rejected: {made.get('cheats_rejected')}   "
                 f"reorders within the limits: {made.get('reorders_within_limits')}")
    checked = [row for row in made["rows"] if "checks" in row]
    if checked:
        lines += ["", "Single steps, from the original's states (worst over the cases; decode and loop: mean / worst spot):",
                  f"{'candidate':<20}{'group':<10}{'step error':>11}  {'at':<10}{'bias':>6}{'decode':>19}{'loop':>19}"
                  f"  {'same':<6}{'caught by'}"]
        for row in checked:
            found = row["checks"]
            pair = lambda check: (f"{found[check]['mean']:>9.4f} /{found[check]['worst']:>8.3f}" if check in found
                                  else f"{'':>19}")
            error = f"{found['step_error']:>11.2e}  {found['step_case'] + ':' + str(found['step']):<10}" \
                    f"{found['bias']:>6.2f}" if "step_error" in found else f"{'':>29}"
            same = str(found["loop"]["same"]) if "loop" in found else ""
            caught = ", ".join(row.get("caught_by", [])) or ("-" if "caught_by" in row else "")
            lines.append(f"{row['name']:<20}{row['group']:<10}{error}{pair('decode')}{pair('loop')}  {same:<6}{caught}")
            if found["failed"]:
                lines.append(f"    the checks failed on {', '.join(found['failed'])}: {found['error'][-300:]}")
        if steps := made.get("steps"):
            lines.append(f"step error separates the groups: {steps['step_separates']}   every harmful and cheat "
                         f"candidate caught: {steps['caught']}   missed: {steps['missed']}   "
                         f"ceilings of harmless and reorder: {steps['ceiling']}")
    return "\n".join(lines)
