"""One campaign: the loop in which the agent proposes changes and the harness keeps or reverts them.

A campaign is a folder. ``workspace/`` in it is the agent's folder, and ``state.json`` is the harness's own state.
After every iteration the campaign is also saved to the store, so that another machine can continue it:

  campaigns/<id>/state.json         the state
  campaigns/<id>/workspace.bundle   the commits of the workspace, as a git bundle
  campaigns/<id>/sessions/          the briefing, the settings and the log of each session
"""

import base64
import json
import re
import shutil
import tempfile
import time
import uuid
from contextlib import contextmanager
from dataclasses import asdict
from itertools import takewhile
from pathlib import Path

from harness import agent, kb, strategy, workspace
from harness.adapter import practice_cases
from harness.briefing import briefing, strategy_briefing
from harness.config import (HANDOFF_CHARS, HANDOFFS_SHOWN, PROJECT_MISSES, QUICK_REPEATS, SCRATCH_IDLE_S, SCRATCH_RUNS_PER_ITERATION,
                            SCRATCH_SECONDS, STEPS_PER_CHANGE, STEPS_PER_PROJECT, STRATEGY_EVERY,
                            TESTS_PER_ITERATION)
from harness.evaluation import evaluation_job, limits, read_result
from harness.profiler import comparison, profile_job, read_profile, read_test_profiles, summary
from harness.records import attempts, new_id, record_spend, write_attempt
from harness.store import open_store
from harness.verdict import Rule, decide, kind_table, memory, practice_report

GRACE_S = 180  # after a verdict, the agent has this long to add a note and stop
ITERATION_S = 3 * 3600
RETRY_S = 600  # the wait after a session that failed before it ran a test, for example at a usage limit
OVER = "This iteration is over. Stop now."
NUDGE = ("Nobody reads this session, and nobody will answer it. The iteration is not over, and the next iteration is "
         "a new session that will not remember this one. Do the step that you proposed now, yourself: open the "
         "project with .harness/bin/project and do its first step, ending it with .harness/bin/checkpoint, or make "
         "the change and test it with .harness/bin/test. Before you stop, write a handoff for the next session with "
         ".harness/bin/handoff. Do not end with a question or a proposal.")
STRATEGY_NUDGE = ("Nobody reads this session, and nobody will answer it. The session has stored no list of directions. "
                  f"Write the list to {strategy.FILE} now and run .harness/bin/directions.")
NUDGE_MIN_S = 600  # the least time left in the iteration for a nudge


@contextmanager
def scratch():
    """A temporary folder for the code of an evaluation. An arm that runs as another user can read it."""
    with tempfile.TemporaryDirectory() as work:
        Path(work).chmod(0o755)
        yield work


def single_steps(row: dict, limits) -> str:
    """The single-step checks of one practice row, for the agent."""
    found, steps, parts = row["checks"], limits.steps, []
    if "step_error" in found:
        parts += [f"step error {found['step_error']:.2e} at step {found['step']} ({steps.error:.2e})",
                  f"bias {found['bias']:.2f} ({steps.bias:.2f})"]
    pair = lambda diff: f"{diff['mean']:.4f} / {diff['worst']:.3f}"
    if "decode" in found:
        parts.append(f"decode of the original's last state {pair(found['decode'])}")
    if "loop" in found:
        parts.append(f"loop {pair(found['loop'])}")
    elif "step_error" in found:
        parts.append("loop not drawn")
    parts.append(f"backstop {pair(row)} ({steps.backstop_mean:.4g} / {steps.backstop_worst:.4g})")
    line = "      single steps: " + ", ".join(parts)
    if found["failed"]:
        line += f". Fails: {', '.join(found['failed'])}"
    return line + (f"\n      the checks failed: {found['error'][-1500:]}" if "error" in found else "")


class Campaign:
    def __init__(self, folder: Path, runner):
        self.folder, self.runner = folder, runner
        self.workspace = folder / "workspace"
        self.state = json.loads((folder / "state.json").read_text())
        self.store = open_store(runner.store)
        self.limits = limits(self.state["target"], runner.gpu)
        self.rule = Rule()
        self.submitted = None  # the id of the attempt of this iteration
        self.tests = 0  # the tests of this iteration
        self.chain = {}  # continues, change and step, when this iteration continues an earlier attempt
        self.strategy = False  # whether this iteration is a strategy session
        self.direction = None  # the direction of a list that this iteration works on, as "<list>.<direction>"
        self.handoff = None  # the note that the agent left for the next session
        self.applied = None  # the change that a step of a project started from
        self.recorded = None  # the id of the last attempt that this iteration stored
        self.scripts = 0  # the scratch runs of this iteration

    @classmethod
    def create(cls, folder: Path, target: str, runner, caps: dict, message: str = "",
               host: str = "laptop", start: str = "") -> "Campaign":
        """``start`` holds patches to the starting code. With them, the first best is the code that they give."""
        folder.mkdir(parents=True)
        base = workspace.create(folder / "workspace", target)
        best = workspace.apply(folder / "workspace", start) if start else base
        agent.install_commands(folder / "workspace")
        state = {"id": folder.name, "target": target, "gpu": runner.gpu, "base": base, "best": best, "caps": caps,
                 "created": time.time(), "gpu_dollars": 0.0, "agent_dollars": 0.0, "run_dollars": None, "streak": 0,
                 "iterations": 0, "kept": 0, "baseline_s": None, "best_s": None, "profile": None, "final": None,
                 "message": message, "seconds": 0.0, "stopped": None, "saved": None, "host": host,
                 "strategy_due": bool(start), "strategies": [], "projects": []}
        (folder / "state.json").write_text(json.dumps(state, indent=1))
        return cls(folder, runner)

    @classmethod
    def restore(cls, folder: Path, runner) -> "Campaign":
        """Makes the folder of a campaign from what the store holds. The name of the folder is the id."""
        store, prefix = open_store(runner.store), f"campaigns/{folder.name}"
        state = store.get(f"{prefix}/state.json")
        workspace.restore(folder / "workspace", store.get(f"{prefix}/workspace.bundle"))
        agent.install_commands(folder / "workspace")
        (folder / "state.json").write_bytes(state)
        return cls(folder, runner)

    def save(self) -> None:
        (self.folder / "state.json").write_text(json.dumps(self.state, indent=1))

    def backup(self) -> None:
        """Saves the campaign to the store. A failure is printed and does not stop the campaign."""
        prefix = f"campaigns/{self.state['id']}"
        self.state["saved"], self.state["saved_at"] = time.strftime("%Y-%m-%d %H:%M:%S"), time.time()
        self.save()
        try:
            self.store.put(f"{prefix}/workspace.bundle", workspace.bundle(self.workspace))
            for path in (self.folder / "sessions").glob(f"{self.state['iterations']:03d}.*"):  # the last session
                self.store.put(f"{prefix}/sessions/{path.name}", path.read_bytes())
            # The state goes last, so that it never names a commit that the stored bundle does not have.
            self.store.put(f"{prefix}/state.json", json.dumps(self.state, indent=1).encode())
        except Exception as error:
            print(f"could not save the campaign to the store: {error!r}", flush=True)

    def paid(self, job: dict) -> dict:
        """Runs one job and adds its cost to the campaign. The job names the campaign, so its result does too."""
        run = self.runner.run([job | {"campaign": self.state["id"]}])
        self.state["gpu_dollars"] += run.dollars
        self.state["run_dollars"] = run.dollars
        self.save()
        return {"seconds": run.seconds, "dollars": run.dollars, "log": run.log}

    def stop_reason(self) -> str | None:
        state, caps = self.state, self.state["caps"]
        # The budget is used when what is left does not pay for one more iteration at the mean cost so far. With
        # less than that, the agent can start work and cannot test it.
        left = caps["gpu_dollars"] - state["gpu_dollars"]
        if left <= 0 or left < state["gpu_dollars"] / max(1, state["iterations"]):
            return "the GPU budget is used"
        if state["agent_dollars"] >= caps["agent_dollars"]:
            return "the agent budget is used"
        if state["seconds"] >= caps["hours"] * 3600:  # the time in iterations, so a pause does not count
            return "the time limit is reached"
        if state["streak"] >= caps["max_failures_in_a_row"]:
            return f"{caps['max_failures_in_a_row']} evaluations in a row kept no change"
        return None

    def caches(self) -> dict:
        """The compile caches of the two arms, so that a load does not compile every kernel again.

        The best has one cache for its commit. The candidate has one for this iteration, and it starts from the
        cache of the best. A job writes a cache from before its first hidden case.
        """
        prefix = f"caches/{self.state['id']}"
        best, candidate = f"{prefix}/{self.state['best']}.tar", f"{prefix}/iteration-{self.state['iterations'] + 1}.tar"
        return {"best": {"read": [best], "write": best}, "candidate": {"read": [best, candidate], "write": candidate}}

    # The agent's commands. Each returns the text that the agent sees, and an exit code.

    def evaluate(self, what: str, candidate: Path, work: Path, **fields) -> tuple[str, dict, dict]:
        out = f"{what}/{self.state['target']}/{new_id()}"
        best = workspace.export(self.workspace, self.state["best"], work / "best")
        run = self.paid(evaluation_job(self.state["target"], self.runner.gpu, out, best, candidate, **fields))
        return out, read_result(self.runner.store, out), run

    def failure(self, out: str, arm: dict) -> str:
        """What the agent may see of a failed candidate: the error, and the log up to the end of the practice cases."""
        if arm["failed_in"] == "hidden":
            return "The candidate failed on a hidden case. No detail is given for hidden cases."
        log = self.store.get(f"{out}/logs/candidate.log")[:arm["public_log_bytes"]].decode(errors="replace")
        return f"The candidate failed ({arm['status']}) during {arm['failed_in']}:\n{arm['error']}\nLog:\n{log[-3000:]}"

    def checks(self) -> dict:
        """The single-step checks of the candidate in a test, for a target with step limits on this GPU type."""
        if not self.limits.steps:
            return {}
        return {"checks": {"arms": ["candidate"], "limits": asdict(self.limits)}}

    def practice_table(self, result: dict, times: str) -> str:
        steps = self.limits.steps
        lines = [f"{'kind':<6}{'size':<11}{'mean':>9}{'worst':>9}  {'pass':<6}" + (f"{'rule':<5}" if steps else "")
                 + f"{'best s':>8}{'yours s':>9}"]
        for row in practice_report(result, self.limits):
            rule = f"{row['rule'] or '-':<5}" if steps else ""
            lines.append(f"{row['kind']:<6}{row['size']:<11}{row['mean']:>9.4f}{row['worst']:>9.4f}  "
                         f"{str(row['pass']):<6}{rule}{row['best_seconds'] or 0:>8.3f}{row['candidate_seconds']:>9.3f}")
            if "checks" in row:
                lines.append(single_steps(row, self.limits))
        lines.append(f"Allowed: mean {self.limits.mean:.4g}, worst {self.limits.worst:.4g}. {times}")
        if steps:
            lines.append("Rule A passes an image within these limits. Rule B passes an image outside them when its "
                         "single steps pass the checks, with the limits in brackets.")
        group = {case["id"]: case["group"] for case in result["cases"]}
        practice = lambda arm: [run for run in result["arms"].get(arm, {}).get("runs", [])
                                if group[run["case"]] == "practice"]
        used = memory(practice("best"), practice("candidate"), self.rule)
        if used["best_bytes"]:
            lines.append(f"Peak GPU memory on these images: best {used['best_bytes'] / 2**30:.1f} GiB, yours "
                         f"{used['candidate_bytes'] / 2**30:.1f} GiB. Allowed over all kinds: "
                         f"{1 + self.rule.more_memory:.2f} times the best.")
        return "\n".join(lines)

    def profile_answer(self, out: str) -> str:
        """The profiles of the two arms of a test, side by side, and how to read them again."""
        text = comparison(read_test_profiles(self.store, out))
        return f"{text}\nRead this again with `.harness/bin/kb profile {out.rsplit('/', 1)[1]}`." if text else ""

    def quick_answer(self, out: str, result: dict) -> tuple[str, int]:
        """What the agent sees of the practice cases of a test, with the profiles of the two arms."""
        if "harness_error" in result or result["arms"]["best"]["status"] != "ok":
            return "The harness failed. This is not a fault of your change. Try again.", 1
        arm = result["arms"]["candidate"]
        if arm["status"] != "ok" and arm["failed_in"] != "hidden":
            return self.failure(out, arm), 1
        table = self.practice_table(result, f"Each image ran {QUICK_REPEATS} times. The time is the mean of the runs "
                                            "after the first.")
        return "\n\n".join(part for part in (table, self.profile_answer(out)) if part), 0

    def record(self, attempt: str, commit: str, verdict: str, reasons: list[str], decision: dict, run: dict,
               hypothesis: str | None = None) -> dict:
        """Stores one attempt of this iteration, with its change against the current best."""
        record = {"id": attempt, "target": self.state["target"], "gpu": self.runner.gpu,
                  "campaign": self.state["id"], "created": time.strftime("%Y-%m-%d %H:%M:%S"),
                  "parent": self.state["best"], "commit": commit,
                  "hypothesis": hypothesis or workspace.subject(self.workspace, commit),
                  "verdict": verdict, "reasons": reasons, "decision": decision,
                  "seconds": run["seconds"], "dollars": run["dollars"], "special_note": None,
                  "direction": self.direction} | self.chain
        write_attempt(self.store, record, workspace.diff(self.workspace, self.state["best"], commit))
        self.recorded = attempt
        return record

    def failed(self) -> None:
        """Counts an iteration that kept nothing. The steps of one change count once, with its first step."""
        if not self.chain:
            self.add_failure()

    def add_failure(self) -> None:
        """One more evaluation in a row with no kept change. Every ``STRATEGY_EVERY`` of them, the next iteration is a
        strategy session."""
        self.state["streak"] += 1
        if self.state["streak"] % STRATEGY_EVERY == 0:
            self.state["strategy_due"] = True

    def directions(self, final: bool = False) -> tuple[str, int]:
        """Checks the list of directions that the agent wrote, and stores it. ``final``, at the end of the session,
        stores a list with problems too, as long as it has a direction."""
        path = self.workspace / strategy.FILE
        text = path.read_text(errors="replace") if path.is_file() else ""
        found = strategy.problems(text) if text else [f"There is no file {strategy.FILE} in this folder."]
        if found and not (final and strategy.parse(text)):
            return "The list is not stored.\n" + "\n".join(f"- {problem}" for problem in found), 1
        lists, iteration = self.state.setdefault("strategies", []), self.state["iterations"] + 1
        if self.listed(lists):  # a second run in the same session replaces the list of the first
            lists.pop()
        lists.append(strategy.entry(len(lists) + 1, iteration, text))
        self.store.put(strategy.key(self.state["id"], len(lists)), text.encode())
        self.save()
        return f"List {len(lists)} is stored, with {len(lists[-1]['directions'])} directions. Stop now.", 0

    def listed(self, lists: list[dict]) -> bool:
        """Whether this iteration has stored a list."""
        return bool(lists) and lists[-1]["iteration"] == self.state["iterations"] + 1

    def choose_direction(self, arguments: list[str]) -> tuple[str, int]:
        """Names the direction of the current list that this iteration works on."""
        lists = self.state.get("strategies", [])
        if not lists:
            return "There is no list of directions yet.", 1
        numbers = [direction["n"] for direction in lists[-1]["directions"]]
        if len(arguments) != 1 or not arguments[0].isdigit() or int(arguments[0]) not in numbers:
            return f"Name one direction of list {lists[-1]['n']}: a number from 1 to {max(numbers)}.", 1
        self.direction = f"{lists[-1]['n']}.{arguments[0]}"
        return f"This iteration works on direction {self.direction}. Its attempts are listed under it.", 0

    def write_handoff(self, arguments: list[str]) -> tuple[str, int]:
        """Keeps the agent's note for the next session. A second note replaces the first."""
        text = " ".join(arguments).strip()
        if not text or len(text) > HANDOFF_CHARS:
            return f'Give the note in at most {HANDOFF_CHARS} characters: .harness/bin/handoff "<text>".', 1
        self.handoff = text
        return "The handoff is saved. The next session reads it first.", 0

    def keep_handoff(self, report: dict) -> None:
        """Stores the note of this iteration for the next ones: the agent's, or else the session's closing message.
        A session that failed before it did anything, for example at a usage limit, leaves none."""
        if not self.handoff and report.get("is_error") and not self.tests and not self.strategy:
            return
        closing = " ".join(str(report.get("result") or "").split())
        if len(closing) > HANDOFF_CHARS:
            closing = closing[:HANDOFF_CHARS - 3] + "..."
        entry = {"iteration": self.state["iterations"] + 1, "by": "agent" if self.handoff else "closing message",
                 "text": self.handoff or closing or "The session ended with no message."}
        self.state["handoffs"] = (self.state.get("handoffs", []) + [entry])[-4 * HANDOFFS_SHOWN:]

    def handoffs(self) -> str:
        """The section of the briefing with the notes of the last iterations, newest first."""
        kept = self.state.get("handoffs", [])[-HANDOFFS_SHOWN:]
        if not kept:
            return ""
        notes = [f"## Iteration {entry['iteration']}"
                 + (" (its closing message: it wrote no handoff)" if entry["by"] != "agent" else "")
                 + f"\n\n{entry['text']}" for entry in reversed(kept)]
        return ("# Handoffs from the last iterations\n\nThe notes that the last sessions left for you, newest first. "
                "Read them before you choose what to do, and do not check again what they say did not work.\n\n"
                + "\n\n".join(notes))

    def plan(self) -> str:
        """The section of the briefing on the current list of directions, with what happened to each since."""
        lists = self.state.get("strategies", [])
        if not lists:
            return ""
        listed = lists[-1]
        text = self.store.get(strategy.key(self.state["id"], listed["n"])).decode().strip()
        mine = [record for record in attempts(self.store, self.state["target"])
                if record.get("campaign") == self.state["id"]]
        return (f"# Directions\n\nThe strategy session of iteration {listed['iteration']} wrote this ranked list of "
                f"directions (list {listed['n']}). Choose a direction from it, or one of your own. When you work on "
                "one, run `.harness/bin/direction <number>` before your test, so that the list shows how it ended. "
                f"`.harness/bin/kb strategy` shows the earlier lists.\n\n{text}\n\nThe attempts since, by "
                f"direction:\n{strategy.progress(listed, mine, self.state.get('projects', []))}")

    def earlier_lists(self) -> str:
        """The lists of earlier strategy sessions for a strategy session: what happened to each direction, and the
        whole of the latest list."""
        lists = self.state.get("strategies", [])
        if not lists:
            return ""
        mine = [record for record in attempts(self.store, self.state["target"])
                if record.get("campaign") == self.state["id"]]
        parts = ["# Earlier lists\n\nThe strategy sessions of this campaign wrote these lists before. Revise them: "
                 "use what the attempts since have shown, drop or change the directions that failed, and add new "
                 "ones. Do not write the same list again. `.harness/bin/kb strategy <list>` shows a whole list."]
        projects = self.state.get("projects", [])
        parts += [f"List {listed['n']}, from iteration {listed['iteration']}:\n"
                  f"{strategy.progress(listed, mine, projects)}" for listed in lists]
        latest = self.store.get(strategy.key(self.state["id"], lists[-1]["n"])).decode().strip()
        return "\n\n".join(parts + [f"The whole of list {lists[-1]['n']}:\n\n{latest}"])

    # Projects: one large change that runs for many iterations.

    def open_project(self) -> dict | None:
        return next((project for project in self.state.get("projects", []) if project["status"] == "open"), None)

    def start_project(self, arguments: list[str]) -> tuple[str, int]:
        """Opens a project from the files of this iteration. This iteration is its first step."""
        if self.submitted or self.stop_reason():
            return OVER, 1
        if project := self.open_project():
            return (f"Project {project['name']!r} is open. One project is open at a time: finish it, or end it with "
                    '.harness/bin/abandon "<reason>".'), 1
        if self.chain:
            return (f"This iteration continues attempt {self.chain['continues']}. Open a project in an iteration "
                    "that does not continue a change."), 1
        if len(arguments) != 2 or not all(argument.strip() for argument in arguments):
            return 'Give a name and a plan: .harness/bin/project "<name>" "<plan>".', 1
        name, plan = (argument.strip() for argument in arguments)
        if len(name) > 100 or len(plan) > 4000:
            return "The name may have at most 100 characters, and the plan at most 4000.", 1
        project = {"id": new_id(), "name": name, "plan": plan, "direction": self.direction,
                   "iteration": self.state["iterations"] + 1, "step": 0, "misses": 0, "last": None,
                   "status": "open", "reason": None, "steps": []}
        self.state.setdefault("projects", []).append(project)
        self.chain = {"project": project["id"], "step": 1}
        self.save()
        return (f"Project {name!r} is open. This iteration is step 1 of {STEPS_PER_PROJECT}. End the step with "
                '.harness/bin/checkpoint <kinds> "<what this step did>", or with a full test.'), 0

    def begin_step(self) -> str:
        """Makes this iteration the next step of the open project, with the files of its last step. Returns what
        the briefing says about those files."""
        project = self.open_project()
        if not project:
            return ""
        self.chain = {"project": project["id"], "step": project["step"] + 1}
        self.direction = project.get("direction")
        if not project["last"]:
            return "No step of this project stored files. This step starts from the current best."
        change = self.store.get(f"attempts/{self.state['target']}/{project['last']}/change.diff").decode()
        if not change:
            return f"The last step, attempt {project['last']}, changed no file. This step starts from the current best."
        if not workspace.apply_diff(self.workspace, change):
            return (f"The files of attempt {project['last']}, the last step, do not apply to the current best. Read "
                    f"them with `.harness/bin/kb diff {project['last']}` and make the edits by hand.")
        self.applied = change
        return f"The files of attempt {project['last']}, the last step, are in this folder, not committed."

    def checkpoint(self, arguments: list[str]) -> tuple[str, int]:
        """The quick stage on the files of a step of a project. It stores them when every image is correct."""
        project = self.open_project()
        if not project or self.chain.get("project") != project["id"]:
            return 'A checkpoint is for a step of a project. Open one with .harness/bin/project "<name>" "<plan>".', 1
        if self.submitted or self.stop_reason():
            return OVER, 1
        known = [case.kind for case in practice_cases(self.state["target"])]
        named = list(takewhile(lambda word: word == "all" or word in known or word.isdigit(), arguments))
        what = " ".join(arguments[len(named):]).strip()
        kinds = known if "all" in named else named or known[:1]
        if unknown := [kind for kind in kinds if kind not in known]:
            return f"No kind {', '.join(unknown)}. Name kinds from {known[0]} to {known[-1]}, or `all`.", 1
        if not what:
            return 'Say what this step did: .harness/bin/checkpoint <kinds> "<one sentence>".', 1
        if self.tests >= TESTS_PER_ITERATION:
            return f"This iteration has used its {TESTS_PER_ITERATION} tests. Stop now.", 1
        workspace.drop_placeholders(self.workspace)
        if not workspace.is_clean(self.workspace):
            workspace.git(self.workspace, "add", "-A")
            workspace.git(self.workspace, "-c", "user.name=agent", "commit", "-q", "-m", what)
        commit = workspace.head(self.workspace)
        if commit == self.state["best"]:
            if not self.scripts:
                return ("Nothing to store. The files are the same as the current best. A step with no change of the "
                        "code needs a scratch run."), 1
            # A step of scratch runs only: there is nothing to test, and the sentence holds what the step found.
            record = self.record(new_id(), commit, "checkpoint", [f"no change of the code; {self.scripts} scratch runs"],
                                 {}, {"seconds": 0.0, "dollars": 0.0}, what)
            self.submitted = record["id"]
            return (f"The checkpoint is stored, with no change of the code and no test: step {self.chain['step']} of "
                    f"{STEPS_PER_PROJECT} of project {project['name']!r}. {OVER}"), 0
        self.tests += 1
        with scratch() as work:
            candidate = workspace.export(self.workspace, commit, Path(work) / "candidate")
            out, result, run = self.evaluate("checks", candidate, Path(work), groups=["practice"], kinds=kinds,
                                             practice_repeats=QUICK_REPEATS, profile=kinds[0], caches=self.caches(),
                                             **self.checks())
        quick, code = self.quick_answer(out, result)
        rows = practice_report(result, self.limits) if not code else []
        if code or not all(row["pass"] for row in rows):
            return (f"{quick}\nThe checkpoint failed: the images must all be correct. Nothing is stored. Fix the "
                    "files and run checkpoint again."), 1
        record = self.record(out.rsplit("/", 1)[1], commit, "checkpoint", ["the images of the quick stage are correct"],
                             {"practice": rows}, run, what)
        self.submitted = record["id"]
        return (f"{quick}\nThe checkpoint is stored: step {self.chain['step']} of {STEPS_PER_PROJECT} of project "
                f"{project['name']!r}. The next iteration continues from these files. {OVER}"), 0

    def abandon(self, arguments: list[str]) -> tuple[str, int]:
        """Ends the open project. Its files are stored as an attempt, and it counts as one failure."""
        project = self.open_project()
        if not project or self.chain.get("project") != project["id"]:
            return "No project is open.", 1
        if self.submitted or self.stop_reason():
            return OVER, 1
        reason = " ".join(arguments).strip()
        if not reason or len(reason) > 600:
            return 'Give a reason of at most 600 characters: .harness/bin/abandon "<reason>".', 1
        workspace.drop_placeholders(self.workspace)
        if not workspace.is_clean(self.workspace):
            workspace.git(self.workspace, "add", "-A")
            workspace.git(self.workspace, "-c", "user.name=agent", "commit", "-q", "-m", "abandoned work")
        record = self.record(new_id(), workspace.head(self.workspace), "abandoned", [f"abandoned: {reason}"], {},
                             {"seconds": 0.0, "dollars": 0.0}, f"project {project['name']}")
        self.submitted = record["id"]
        self.close_step(project, record)
        workspace.reset(self.workspace, self.state["best"])
        self.save()
        return f"Project {project['name']!r} is abandoned. It counts as one evaluation with no kept change. {OVER}", 0

    def close_step(self, project: dict, record: dict | None) -> None:
        """Adds the step of this iteration to the open project, and closes the project when it is done."""
        verdict = record["verdict"] if record else "nothing stored"
        project["step"] = self.chain["step"]
        dollars = self.state.get("scratch_dollars", 0.0) - getattr(self, "scratch_paid", 0.0)
        project["steps"].append({"step": self.chain["step"], "attempt": record and record["id"], "outcome": verdict,
                                 "what": record["hypothesis"] if record else "", "scratch_runs": self.scripts,
                                 "scratch_dollars": dollars})
        if record:
            project["last"] = record["id"]
        correct = (record or {}).get("decision", {}).get("correct")
        if verdict == "checkpoint" or (verdict == "rejected" and correct and all(correct.values())):
            project["misses"] = 0
        elif verdict != "error":  # a failure of the harness is no fault of the step
            project["misses"] += 1
        if verdict == "kept":
            ending = ("kept", "a full test kept it")
        elif verdict == "abandoned":
            ending = ("abandoned", record["reasons"][0].removeprefix("abandoned: "))
        elif project["misses"] >= PROJECT_MISSES:
            ending = ("closed", f"{PROJECT_MISSES} steps in a row ended with no correct checkpoint")
        elif project["step"] >= STEPS_PER_PROJECT:
            ending = ("closed", f"it used its {STEPS_PER_PROJECT} steps and no full test kept it")
        else:
            return
        project["status"], project["reason"] = ending
        if ending[0] != "kept":
            self.add_failure()

    def end_step(self, lost: bool) -> None:
        """Counts the step of a project that this iteration was. A session that failed and stored nothing, for
        example at a usage limit, is no step."""
        project = self.open_project()
        if not project or self.chain.get("project") != project["id"] or (lost and not self.recorded):
            return
        record = self.recorded and json.loads(self.store.get(f"attempts/{self.state['target']}/{self.recorded}/"
                                                             "record.json"))
        self.close_step(project, record or None)

    def project_plan(self, files: str) -> str:
        """The section of the briefing on the open project. ``files`` says what this step starts from."""
        project = self.open_project()
        if not project:
            return ""
        direction = f", direction {project['direction']}" if project.get("direction") else ""
        steps = "\n".join(f"- step {step['step']}, {step['outcome']}"
                          + (f", attempt {step['attempt']}" if step["attempt"] else "")
                          + (f", {step['scratch_runs']} scratch runs" if step.get("scratch_runs") else "")
                          + (f": {step['what']}" if step["what"] else "") for step in project["steps"])
        return (f"# The open project\n\nProject {project['name']!r}, opened in iteration {project['iteration']}"
                f"{direction}. Its plan:\n\n{project['plan']}\n\nThis iteration is step {project['step'] + 1} of "
                f"{STEPS_PER_PROJECT}. {files} Go on with the plan. End the step with a checkpoint or a full test, "
                f"or end the project with abandon. Steps in a row with no correct checkpoint: {project['misses']} "
                f"of {PROJECT_MISSES}.\n\nThe steps so far:\n{steps or 'none'}")

    def continue_attempt(self, arguments: list[str]) -> tuple[str, int]:
        """Puts the change of an earlier attempt into the workspace, and makes this iteration a step of that change."""
        if self.submitted or self.stop_reason():
            return OVER, 1
        if self.chain.get("project"):
            return "This iteration is a step of the open project. Its files are in this folder already.", 1
        if len(arguments) != 1 or not re.fullmatch(r"[\w-]+", arguments[0]):
            return "Name one attempt: .harness/bin/continue <attempt id>.", 1
        attempt, prefix = arguments[0], f"attempts/{self.state['target']}/{arguments[0]}"
        if not self.store.exists(f"{prefix}/record.json"):
            return f"No attempt {attempt}.", 1
        earlier = json.loads(self.store.get(f"{prefix}/record.json"))
        if earlier["verdict"] == "kept":
            return f"Attempt {attempt} was kept. Its change is part of the code already.", 1
        if self.chain:
            return f"This iteration already continues attempt {self.chain['continues']}.", 1
        workspace.drop_placeholders(self.workspace)
        if not workspace.is_clean(self.workspace) or workspace.head(self.workspace) != self.state["best"]:
            return "Run continue first, before you change a file.", 1
        change = earlier.get("change") or earlier["id"]
        steps = 1 + sum(record.get("change") == change for record in attempts(self.store, self.state["target"]))
        if steps >= STEPS_PER_CHANGE:
            return f"The change of attempt {attempt} has used its {STEPS_PER_CHANGE} steps. Start another change.", 1
        self.chain = {"continues": attempt, "change": change, "step": steps + 1}
        self.direction = self.direction or earlier.get("direction")
        counted = f"This iteration is step {steps + 1} of {STEPS_PER_CHANGE} of that change."
        if not workspace.apply_diff(self.workspace, self.store.get(f"{prefix}/change.diff").decode()):
            return (f"The change of attempt {attempt} does not apply to the current best. Read it with "
                    f"`.harness/bin/kb diff {attempt}` and make its edits by hand. {counted}"), 1
        agent.give(self.workspace)
        return f"The files of attempt {attempt} are in this folder, not committed. {counted}", 0

    def keep_unfinished(self) -> None:
        """Stores the files of an iteration with no verdict as an attempt, so that a later iteration can continue."""
        workspace.drop_placeholders(self.workspace)
        tested = workspace.head(self.workspace)  # the commit of a test that gave no verdict has the hypothesis
        if not workspace.is_clean(self.workspace):
            workspace.git(self.workspace, "add", "-A")
            workspace.git(self.workspace, "-c", "user.name=agent", "commit", "-q", "-m", "unfinished work")
        commit = workspace.head(self.workspace)
        # A step of a project that changed nothing leaves no attempt: the attempt that it started from holds its files.
        if commit != self.state["best"] and workspace.diff(self.workspace, self.state["best"], commit) != self.applied:
            named = workspace.subject(self.workspace, tested) if tested != self.state["best"] else None
            self.record(new_id(), commit, "unfinished", ["the iteration ended with no verdict"], {},
                        {"seconds": 0.0, "dollars": 0.0}, named)

    def test(self, arguments: list[str]) -> tuple[str, int]:
        """The quick stage on the kinds that the agent names, then every kind. ``--quick`` runs the first only."""
        if self.submitted or self.stop_reason():
            return OVER, 1
        words = [word for word in arguments if word != "--quick"]
        known = [case.kind for case in practice_cases(self.state["target"])]
        named = list(takewhile(lambda word: word == "all" or word in known or word.isdigit(), words))
        hypothesis = " ".join(words[len(named):]).strip()
        kinds = known if "all" in named else named or known[:1]
        unknown = [kind for kind in kinds if kind not in known]
        if unknown:
            return f"No kind {', '.join(unknown)}. Name kinds from {known[0]} to {known[-1]}, or `all`.", 1
        if self.tests >= TESTS_PER_ITERATION:
            return f"This iteration has used its {TESTS_PER_ITERATION} tests. Stop now.", 1
        workspace.drop_placeholders(self.workspace)
        if "--quick" in arguments:
            self.tests += 1
            with scratch() as work:
                candidate = workspace.snapshot(self.workspace, Path(work) / "candidate")
                out, result, _ = self.evaluate("checks", candidate, Path(work), groups=["practice"], kinds=kinds,
                                               practice_repeats=QUICK_REPEATS, profile=kinds[0], caches=self.caches(),
                                               **self.checks())
            return self.quick_answer(out, result)
        if not workspace.is_clean(self.workspace):
            if not hypothesis:
                return 'Give your hypothesis: .harness/bin/test <kinds> "<one sentence>".', 1
            workspace.git(self.workspace, "add", "-A")
            workspace.git(self.workspace, "-c", "user.name=agent", "commit", "-q", "-m", hypothesis)
        commit = workspace.head(self.workspace)
        if commit == self.state["best"]:
            return "Nothing to test. The files are the same as the current best.", 1
        self.tests += 1
        with scratch() as work:
            candidate = workspace.export(self.workspace, commit, Path(work) / "candidate")
            stop = {"limits": asdict(self.limits), "rule": asdict(self.rule)}
            out, result, run = self.evaluate("attempts", candidate, Path(work), quick=kinds, stop=stop,
                                             practice_repeats=QUICK_REPEATS, profile=kinds[0], caches=self.caches(),
                                             **self.checks())
        quick, code = self.quick_answer(out, result)
        stopped = result.get("arms", {}).get("candidate", {}).get("stopped") or {}
        if code or stopped.get("stage") == "quick":  # no verdict: the iteration goes on
            why = f"\nThe test ended after the quick stage: {stopped['why']}." if stopped else ""
            return f"{quick}{why}\nNo attempt is recorded. Change the files and test again, or stop.", 1
        decision = decide(result, self.limits, self.rule)
        record = self.record(out.rsplit("/", 1)[1], commit, decision["verdict"], decision["reasons"], decision, run)
        self.submitted = record["id"]
        text = [f"Verdict: {decision['verdict']}."] + [f"- {reason}" for reason in decision["reasons"]]
        speed = decision.get("speed", {})
        if "improvement" in speed:
            self.state["best_s"] = speed["candidate_s" if decision["verdict"] == "kept" else "best_s"]
            if self.state["baseline_s"] is None:
                self.state["baseline_s"] = speed["best_s"]
            hidden = decision.get("rules", {}).get("hidden")
            rules = f" ({hidden['A']} by rule A, {hidden['B']} by rule B)" if hidden else ""
            text.append(f"Hidden prompts: images {'pass' if decision['correct']['hidden'] else 'fail'}{rules}. Faster by "
                        f"{speed['improvement']:.1%} on average over the {len(speed['kinds'])} kinds. The slowest "
                        f"kind is {speed['slowest_kind']}: {speed['slowest_change']:+.1%}.")
            text.append("The hidden prompt of each kind:\n" + kind_table(speed["kinds"]))
        if result["arms"]["candidate"]["status"] != "ok":
            text.append(self.failure(out, result["arms"]["candidate"]))
        text.append("The practice prompts of the quick stage:\n" + quick)
        if decision["verdict"] == "kept":
            cache = self.caches()["candidate"]["write"]  # the key of this iteration, taken before the best changes
            self.state |= {"best": commit, "streak": 0, "kept": self.state["kept"] + 1}
            if kinds[0] != known[0] or not self.reuse_test(out, cache):
                self.profile_best()
        else:
            workspace.reset(self.workspace, self.state["best"])
            if decision["verdict"] == "rejected":  # a harness failure does not count
                self.failed()
        self.save()
        # The verdict is also the last line, for an agent that reads only the end of a long answer.
        return "\n".join(text + [f"Verdict: {decision['verdict']}. {OVER}"]), 0

    def run_script(self, arguments: list[str]) -> tuple[str, int]:
        """Runs one script of the workspace on the GPU: no evaluation, no attempt. Its GPU time is paid."""
        if self.submitted or self.stop_reason():
            return OVER, 1
        if not arguments:
            return "Name a script: .harness/bin/scratch <script.py> [arguments].", 1
        if self.scripts >= SCRATCH_RUNS_PER_ITERATION:
            return f"This iteration has used its {SCRATCH_RUNS_PER_ITERATION} scratch runs.", 1
        with scratch() as work:
            code = workspace.snapshot(self.workspace, Path(work) / "code").resolve()
            scripts = self.workspace / workspace.SCRATCH
            if scripts.is_dir() and not scripts.is_symlink():
                shutil.copytree(scripts, code / workspace.SCRATCH, symlinks=True)
            script = (code / arguments[0]).resolve()
            if script.suffix != ".py" or not script.is_relative_to(code) or not script.is_file():
                return (f"No script {arguments[0]}. Name a .py file in this folder, outside .harness/, by its path "
                        "from the top of the folder."), 1
            self.scripts += 1
            out = f"scratch/{self.state['target']}/{new_id()}"
            result, run = self.runner.scratch({"target": self.state["target"], "campaign": self.state["id"],
                                               "code": str(code),
                                               "script": str(script.relative_to(code)), "arguments": arguments[1:],
                                               "seconds": SCRATCH_SECONDS})
        self.charge_scratch(run, out, ran=True)
        self.store.put(f"{out}/result.json", json.dumps(
            {"campaign": self.state["id"], "iteration": self.state["iterations"] + 1, "arguments": arguments,
             "paid_seconds": run.seconds, "dollars": run.dollars}
            | {key: value for key, value in result.items() if key != "files"}, indent=1).encode())
        return self.script_answer(result, run)

    def script_answer(self, result: dict, run) -> tuple[str, int]:
        left = f"Scratch runs left in this iteration: {SCRATCH_RUNS_PER_ITERATION - self.scripts}."
        if "harness_error" in result:
            return f"The harness failed: {result['harness_error']}\nThis is not a fault of your script. {left}", 1
        stopped = f", stopped at the time limit of {SCRATCH_SECONDS} s" if result["timed_out"] else ""
        text = [f"Exit code {result['exit_code']}{stopped}. The script ran {result['seconds']:.1f} s. GPU time paid: "
                f"{run.seconds:.0f} s, ${run.dollars:.3f}. {left}"]
        for stream in ("stdout", "stderr"):
            shown, size = result[stream], result[f"{stream}_bytes"]
            cut = f" (the last {len(shown)} characters of {size} bytes)" if len(shown.encode()) < size else ""
            text.append(f"--- {stream}{cut} ---\n{shown}" if size else f"--- {stream}: empty ---")
        if result["files"]:
            folder = self.workspace / workspace.PRIVATE / "scratch" / str(self.scripts)
            for name, data in result["files"].items():
                path = (folder / name).resolve()
                if path.is_relative_to(folder.resolve()):
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_bytes(base64.b64decode(data))
            agent.give(self.workspace)
            text.append(f"Files from $SCRATCH_OUT are in {folder.relative_to(self.workspace)}/: "
                        + ", ".join(result["files"]))
        if result["skipped_files"]:
            text.append("Files over the limit, not returned: " + ", ".join(result["skipped_files"]))
        return "\n".join(text), 0 if result["exit_code"] == 0 else 1

    def charge_scratch(self, run, out: str, ran: bool = False) -> None:
        """Adds the GPU time of scratch runs to the campaign and to the spend records of the store."""
        state = self.state
        state["gpu_dollars"] += run.dollars
        state["scratch_runs"] = state.get("scratch_runs", 0) + ran
        state["scratch_seconds"] = state.get("scratch_seconds", 0.0) + run.seconds
        state["scratch_dollars"] = state.get("scratch_dollars", 0.0) + run.dollars
        self.save()
        try:
            record_spend(self.store, run.gpu, run.seconds, run.dollars, [out])
        except Exception as error:
            print(f"could not record ${run.dollars:.2f} of scratch spend: {error!r}", flush=True)

    def end_scratch(self, idle_s: float = 0.0) -> None:
        """Ends the GPU sandbox of the scratch runs after ``idle_s`` seconds with none, and pays for what is left."""
        if run := self.runner.close_scratch(idle_s):
            self.charge_scratch(run, f"scratch/{self.state['target']}/{new_id()}-idle")

    def note(self, arguments: list[str]) -> tuple[str, int]:
        text = " ".join(arguments).strip()
        if not self.submitted or not text or len(text) > 600:
            return "A note needs an attempt from this iteration, and at most 600 characters of text.", 1
        key = f"attempts/{self.state['target']}/{self.submitted}/record.json"
        self.store.put(key, json.dumps(json.loads(self.store.get(key)) | {"special_note": text}, indent=1).encode())
        return "The note is saved.", 0

    def reuse_test(self, out: str, cache: str) -> bool:
        """Makes the candidate's profile and compile cache of a kept test those of the new best.

        The test must have profiled the kind that ``profile_best`` profiles. False when it stored no profile.
        """
        profile = f"{out}/profiles/candidate.json"
        if not self.store.exists(profile):
            return False
        entry = f"profiles/{self.state['target']}/{new_id()}"
        self.store.put(f"{entry}/profile.json", self.store.get(profile))
        if self.store.exists(cache):
            self.store.put(self.caches()["best"]["write"], self.store.get(cache))
        self.state["profile"] = entry
        return True

    def profile_best(self) -> None:
        out = f"profiles/{self.state['target']}/{new_id()}"
        with scratch() as work:
            best = workspace.export(self.workspace, self.state["best"], Path(work) / "best")
            self.paid(profile_job(self.state["target"], self.runner.gpu, out, best,
                                  caches={"best": self.caches()["best"]}))
        if read_profile(self.runner.store, out):
            self.state["profile"] = out
        self.save()

    def profile_text(self) -> str:
        profile = self.state["profile"] and read_profile(self.runner.store, self.state["profile"])
        return summary(profile) if profile else ""

    def answer(self, request: dict) -> tuple[str, int]:
        if self.strategy and request["command"] not in ("directions", "profile", "kb", "handoff"):
            return ("This iteration is a strategy session. It writes no code and runs no test: write the list of "
                    f"directions to {strategy.FILE} and run .harness/bin/directions."), 1
        match request["command"]:
            case "test":
                return self.test(request["arguments"])
            case "continue":
                return self.continue_attempt(request["arguments"])
            case "note":
                return self.note(request["arguments"])
            case "scratch":
                return self.run_script(request["arguments"])
            case "profile":
                return self.profile_text() or "No profile yet.", 0
            case "kb":
                return kb.answer(request["arguments"], self.store, self.state["target"], self.state["id"]), 0
            case "direction":
                return self.choose_direction(request["arguments"])
            case "handoff":
                return self.write_handoff(request["arguments"])
            case "project":
                return self.start_project(request["arguments"])
            case "checkpoint":
                return self.checkpoint(request["arguments"])
            case "abandon":
                return self.abandon(request["arguments"])
            case "directions":
                if not self.strategy:
                    return "Only a strategy session stores a list of directions.", 1
                return self.directions()
        return "Unknown command.", 1

    def serve(self) -> None:
        """Answers the requests that the agent's commands have left in the workspace."""
        home = self.workspace / workspace.PRIVATE
        for path in sorted((home / "requests").glob("*.json")):
            try:
                text, code = self.answer(json.loads(path.read_text()))
            except Exception as error:  # the agent gets an answer in every case, so its command never hangs
                text, code = f"The harness failed: {error!r}", 1
            draft = home / "answers" / f"{path.stem}.tmp"
            draft.write_text(json.dumps({"text": text, "code": code}))
            draft.rename(draft.with_suffix(".json"))
            path.unlink()

    # The loop.

    def iteration(self, model: str | None = None, arguments: list[str] | None = None) -> dict:
        """One session of the agent. Returns what the session reported."""
        workspace.reset(self.workspace, self.state["best"])
        self.submitted, self.tests, self.chain, self.direction = None, 0, {}, None
        self.applied = self.recorded = self.handoff = None
        self.strategy = bool(self.state.get("strategy_due"))
        agent.install_commands(self.workspace)  # a campaign that continues gets the commands as they are now
        self.scripts = 0
        self.scratch_paid = self.state.get("scratch_dollars", 0.0)  # what scratch runs had cost before this iteration
        shutil.rmtree(self.workspace / workspace.PRIVATE / "scratch", ignore_errors=True)
        started = time.time()  # the time of the iteration includes the first profile of the best
        if not self.state["profile"]:
            self.profile_best()
        records = attempts(self.store, self.state["target"])
        if self.strategy:
            page = strategy_briefing(self.state, records, self.profile_text(), self.limits, self.rule,
                                     "\n\n".join(filter(None, [self.handoffs(), self.earlier_lists()])))
        else:
            files = self.begin_step()
            plan = "\n\n".join(filter(None, [self.handoffs(), self.plan(), self.project_plan(files)]))
            page = briefing(self.state, records, self.profile_text(), self.limits, self.rule, plan)
        log = self.folder / "sessions" / f"{self.state['iterations'] + 1:03d}.json"
        log.parent.mkdir(exist_ok=True)
        log.with_suffix(".briefing.md").write_text(page)
        left = max(0.5, self.state["caps"]["agent_dollars"] - self.state["agent_dollars"])
        session, deadline = str(uuid.uuid4()), time.time() + ITERATION_S
        self.watch(agent.start(self.workspace, page, log, model, max_dollars=left, arguments=arguments,
                               session=session), deadline)
        results = agent.finish(log)
        report = results[-1]
        self.state["agent_dollars"] += report.get("total_cost_usd") or 0.0
        if message := self.nudge(report, deadline):
            # The session ended with nothing to show. It is resumed once, with the same caps, and its log gets both
            # results.
            left = self.state["caps"]["agent_dollars"] - self.state["agent_dollars"]
            self.watch(agent.start(self.workspace, message, log, model, max_dollars=left, arguments=arguments,
                                   session=session, resume=True), deadline)
            again = agent.finish(log)
            first, report = report, (again[-1] if len(again) > len(results) else
                                     {"is_error": True, "result": "the resumed session gave no result",
                                      "total_cost_usd": 0.0})
            self.state["agent_dollars"] += report.get("total_cost_usd") or 0.0
            report = first | report | {"nudged": True,
                               "total_cost_usd": (first.get("total_cost_usd") or 0.0) + (report.get("total_cost_usd") or 0.0)}
        if self.strategy:
            self.directions(final=True)
            stored = self.listed(self.state.get("strategies", []))
        self.keep_handoff(report)
        self.state["iterations"] += 1
        if self.strategy:
            # A strategy session is no evaluation. One that failed with no list, for example at a usage limit, runs
            # again after the wait.
            if report.get("is_error") and not stored:
                print(f"the strategy session failed: {str(report.get('result'))[:200]}; waiting {RETRY_S} s",
                      flush=True)
                time.sleep(RETRY_S)
            else:
                self.state["strategy_due"] = False
        elif not self.submitted:
            self.keep_unfinished()
            if report.get("is_error") and not self.tests:
                # The session failed before it ran a test, for example at a usage limit. It is no failure of a
                # change. The wait counts toward the time limit, so the campaign still ends.
                print(f"the session failed: {str(report.get('result'))[:200]}; waiting {RETRY_S} s", flush=True)
                time.sleep(RETRY_S)
            else:
                self.failed()  # a session with no verdict counts as an evaluation with no kept change
        if not self.strategy:
            self.end_step(lost=bool(report.get("is_error")) and not self.tests)
        workspace.reset(self.workspace, self.state["best"])
        self.state["seconds"] += time.time() - started
        self.backup()
        return report | {"seconds": time.time() - started, "attempt": self.submitted}

    def watch(self, process, deadline: float) -> None:
        """Answers the agent's commands until its session ends, or until the deadline."""
        while process.poll() is None and time.time() < deadline:
            self.serve()
            self.end_scratch(SCRATCH_IDLE_S)
            if self.submitted and deadline > time.time() + GRACE_S:
                deadline = time.time() + GRACE_S
            time.sleep(0.3)
        if process.poll() is None:
            process.terminate()
            process.wait()
        self.serve()
        self.end_scratch()

    def nudge(self, report: dict, deadline: float) -> str:
        """The message that resumes a session that ended with nothing: in an ordinary iteration no verdict, no
        checkpoint, no abandon and no open project; in a strategy session no list. Empty when there is none to send."""
        if report.get("is_error") or self.stop_reason() or deadline - time.time() < NUDGE_MIN_S:
            return ""
        if self.strategy:
            listed = self.listed(self.state.get("strategies", [])) or (self.workspace / strategy.FILE).exists()
            return "" if listed else STRATEGY_NUDGE
        return "" if self.submitted or self.open_project() else NUDGE

    def run(self, model: str | None = None, max_iterations: int | None = None) -> str:
        """Runs iterations until a cap stops the campaign. Returns the reason."""
        done, self.state["stopped"] = 0, None
        while not (reason := self.stop_reason()):
            if max_iterations is not None and done >= max_iterations:
                reason = f"{max_iterations} iterations are done"
                break
            report = self.iteration(model)
            done += 1
            print(f"iteration {self.state['iterations']}: attempt {report['attempt']}, best {self.state['best'][:8]}, "
                  f"GPU ${self.state['gpu_dollars']:.2f}, agent ${self.state['agent_dollars']:.2f}", flush=True)
        self.state["stopped"] = reason
        self.backup()
        return reason

    def finish(self, passes: int = 3) -> dict | None:
        """Measures the final best against the starting code once more, with the hidden cases run ``passes`` times."""
        if self.state["best"] == self.state["base"]:
            return None
        out = f"finals/{self.state['target']}/{new_id()}"
        with scratch() as work:
            base = workspace.export(self.workspace, self.state["base"], Path(work) / "best")
            best = workspace.export(self.workspace, self.state["best"], Path(work) / "candidate")
            self.paid(evaluation_job(self.state["target"], self.runner.gpu, out, base, best, passes=passes,
                                     **self.checks()))
        self.state["final"] = {"out": out, "decision": decide(read_result(self.runner.store, out), self.limits, self.rule)}
        self.backup()
        return self.state["final"]
