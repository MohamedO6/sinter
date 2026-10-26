"""`bench promote <search_id>`: write a search's incumbent to the config files and open a PR with the evidence.

Reviewers read the design and the evidence table, not raw logs. The rejected points go into the lessons skill as dead
ends, in the same PR.
"""

from __future__ import annotations

import io
import json
import subprocess
from pathlib import Path
from typing import Any

from ruamel.yaml import YAML

from bench import analysis
from bench import config as cfg

LESSONS = Path(".agents/skills/serving-tuning-lessons/SKILL.md")
DEAD_ENDS = "## Dead ends\n"


def load_search(store: analysis.Store, search_id: str) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    prefix = f"searches/{search_id}/"
    return json.loads(store.read(prefix + "summary.json")), json.loads(store.read(prefix + "ledger.json"))


def _yaml() -> YAML:
    y = YAML()
    y.preserve_quotes = True
    y.width = 120
    return y


def _edit(path: Path, change: Any) -> None:
    y = _yaml()
    data = y.load(path.read_text())
    change(data)
    out = io.StringIO()
    y.dump(data, out)
    path.write_text(out.getvalue())


def apply_point(root: Path, experiment: str, point: dict[str, Any]) -> tuple[list[Path], list[str]]:
    """Write `vllm_args.*` keys to the model file and `experiment.*` keys to the experiment file.

    Returns the changed files and the keys it could not write, which the PR lists for a human.
    """
    exp_path = root / "configs" / "experiments" / f"{experiment}.yaml"
    model = cfg.Experiment(**_yaml().load(exp_path.read_text())).model
    vllm_args = {k.split(".", 1)[1]: v for k, v in point.items() if k.startswith("vllm_args.")}
    exp_fields = {k.split(".", 1)[1]: v for k, v in point.items() if k.startswith("experiment.")}
    manual = sorted(k for k in point if not k.startswith(("vllm_args.", "experiment.")) or k.count(".") > 1)
    vllm_args = {k: v for k, v in vllm_args.items() if "." not in k}
    exp_fields = {k: v for k, v in exp_fields.items() if "." not in k}
    changed: list[Path] = []
    if exp_fields:
        _edit(exp_path, lambda d: d.update(exp_fields))
        changed.append(exp_path)
        model = exp_fields.get("model", model)
    if vllm_args:
        model_path = root / "configs" / "models" / f"{model}.yaml"
        _edit(model_path, lambda d: d.setdefault("vllm_args", {}).update(vllm_args))
        changed.append(model_path)
    return changed, manual


REJECTED = {"loss", "quality_regression", "acceptance_regression"}
REPEATABLE_FAILURES = {"oom", "startup_failure"}


def dead_ends(search_id: str, ledger: list[dict[str, Any]]) -> list[str]:
    """Measured rejections only: a loss or regression, a win that did not hold on the holdouts, or a repeatable
    failure. Noisy, tied, and transiently failed candidates are not dead ends; they may be worth another try."""
    lines = []
    for e in ledger:
        if e["accepted"]:
            continue
        kind = (e.get("failure") or {}).get("kind")
        if e["verdict"] == "win":
            why = "won, then " + ", ".join(f"{h['verdict']} on {h['workload']}" for h in e.get("holdouts", []))
        elif e["verdict"] in REJECTED:
            why = e["verdict"]
        elif kind in REPEATABLE_FAILURES:
            why = f"failed ({kind})"
        else:
            continue
        lines.append(f"- `{json.dumps(e['point'], sort_keys=True)}` from `{json.dumps(e['incumbent'], sort_keys=True)}`: "
                     f"{why}. Search `{search_id}`, run `{e['cand_run_id']}`.")
    return lines


def experiment_hashes(root: Path) -> dict[str, str]:
    """The spec_hash of each experiment as the config files stand."""
    out = {}
    for path in sorted((root / "configs" / "experiments").glob("*.yaml")):
        try:
            out[path.stem] = cfg.resolve(path)[0].spec_hash()
        except Exception as e:
            out[path.stem] = f"error: {e}"
    return out


def add_dead_ends(root: Path, lines: list[str]) -> Path | None:
    path = root / LESSONS
    if not lines or not path.exists():
        return None
    text = path.read_text()
    head, sep, tail = text.partition(DEAD_ENDS)
    if not sep:
        return None
    tail = "\n".join(line for line in tail.splitlines() if not line.startswith("- None recorded yet"))
    path.write_text(head + sep + "\n" + "\n".join(lines) + "\n" + tail.lstrip("\n"))
    return path


def _eval_cell(store: analysis.Store, run_id: str | None) -> str:
    if not run_id:
        return ""
    run = analysis.load_run(store, run_id)
    return ", ".join(f"{t} {s['score']:.3f}" for t, s in sorted(analysis.eval_scores(run).items()))


def evidence(store: analysis.Store, summary: dict[str, Any], ledger: list[dict[str, Any]]) -> str:
    """The PR body: the incumbent, one table row per accepted change, and the rejected count."""
    lines = [
        f"Promotes the incumbent of search `{summary['search_id']}` "
        f"(experiment `{summary['search']['experiment']}`, proposer `{summary['search']['proposer']}`).",
        "",
        f"- Incumbent: `{json.dumps(summary['incumbent'], sort_keys=True)}`",
        f"- Goodput relative to the experiment: {summary['incumbent_score']:.3f}x",
        f"- Candidates: {summary['candidates']}, accepted: {summary['accepted']}, GPU-hours: {summary['gpu_hours']:.2f}",
        "",
        "## Accepted changes",
        "",
        "| # | Change | Hypothesis | Per-level delta [95% CI] | Holdouts | Evals | Runs (base / cand) |",
        "|---|---|---|---|---|---|---|",
    ]
    for e in (e for e in ledger if e["accepted"]):
        change = {k: v for k, v in e["point"].items() if e["incumbent"].get(k) != v}
        outcome = json.loads(store.read(f"runs/{e['cand_run_id']}/outcome.json"))
        levels = "<br>".join(f"c{c}: {v['delta']:+.1%} [{v['ci'][0]:+.1%}, {v['ci'][1]:+.1%}] {v['verdict']}"
                             for c, v in outcome["levels"].items())
        holdouts = "<br>".join(f"{h['workload']}: {h['verdict']}" for h in e.get("holdouts", []))
        lines.append(f"| {e['i']} | `{json.dumps(change, sort_keys=True)}` | {e.get('hypothesis') or ''} | {levels} | "
                     f"{holdouts} | {_eval_cell(store, e['cand_run_id'])} | `{e['base_run_id']}` / `{e['cand_run_id']}` |")
    rejected = [e for e in ledger if not e["accepted"]]
    lines += ["", f"{len(rejected)} rejected candidates are added to the dead ends of the lessons skill.", "",
              "Check the evidence with `bench compare <base> <cand>` for any row."]
    return "\n".join(lines)


def promote(store: analysis.Store, search_id: str, root: Path, dry_run: bool) -> dict[str, Any]:
    summary, ledger = load_search(store, search_id)
    if not summary["incumbent"]:
        return {"promoted": False, "reason": "the search accepted no change"}
    body = evidence(store, summary, ledger)
    if dry_run:
        return {"promoted": False, "dry_run": True, "body": body}

    def git(*args: str) -> str:
        return subprocess.run(["git", *args], cwd=root, check=True, capture_output=True, text=True).stdout.strip()

    if git("status", "--porcelain"):
        raise RuntimeError("the working tree is not clean")
    branch = f"promote/{search_id}"
    start = git("rev-parse", "--abbrev-ref", "HEAD")
    git("fetch", "origin", "main")
    git("switch", "-c", branch, "origin/main")
    experiment = summary["search"]["experiment"]
    before = experiment_hashes(root)
    changed, manual = apply_point(root, experiment, summary["incumbent"])
    after = experiment_hashes(root)
    tested = json.loads(store.read(f"runs/{summary['incumbent_run_id']}/manifest.json"))["spec_hash"]
    if not manual and after.get(experiment) != tested:
        # For example an experiment `overrides` value shadows the promoted model value. Undo the branch.
        git("reset", "--hard")
        git("switch", start)
        git("branch", "-D", branch)
        raise RuntimeError(f"after the edit, {experiment} resolves to spec_hash {after.get(experiment)}, not the tested "
                           f"{tested}; write the change by hand")
    lessons = add_dead_ends(root, dead_ends(search_id, ledger))
    if manual:
        body += "\n\nWrite these keys by hand; `bench promote` does not edit them: " + ", ".join(f"`{k}`" for k in manual)
    others = sorted(k for k in after if k != experiment and after[k] != before.get(k))
    if others:
        body += "\n\nThis also changes the spec_hash of: " + ", ".join(f"`{k}`" for k in others)
    git("add", *(str(p.relative_to(root)) for p in [*changed, *([lessons] if lessons else [])]))
    git("commit", "-m", f"promote search {search_id}")
    git("push", "-u", "origin", branch)
    url = subprocess.run(["gh", "pr", "create", "--title", f"Promote search {search_id}", "--body", body,
                          "--head", branch], cwd=root, check=True, capture_output=True, text=True).stdout.strip()
    return {"promoted": True, "branch": branch, "pr": url}
