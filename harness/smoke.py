"""One iteration of a campaign on the fake target with the real agent, to check that Claude Code can run the commands.

The tests use a scripted stand-in for the agent, so a change that stops Claude Code from running a shell command
passes them. This check uses no GPU and needs a Claude login. It passes when the session ended with no error and the
iteration has a recorded verdict.
"""

import json
import os
import tempfile
import time
from pathlib import Path

from harness import hosts
from harness.agent import outcome_of
from harness.campaign import Campaign
from harness.cases import Case, dumps
from harness.evaluation import originals_job
from harness.records import attempts, new_id
from harness.runners import LocalRunner
from harness.store import open_store

# The fake target has no secret, so its hidden cases can be here. A kind has the size of its practice case.
HIDDEN = [Case("hid1", "a tin robot", 11, "hidden", "1", {"width": 96, "height": 96}),
          Case("hid2", "a kite over the sea", 12, "hidden", "2", {"width": 128, "height": 64}),
          Case("hid3", "a brass key on a stone bridge, in the rain", 13, "hidden", "3", {"width": 64, "height": 128})]
CAPS = {"gpu_dollars": 1.0, "agent_dollars": 8.0, "hours": 1.0, "max_failures_in_a_row": 3}
MESSAGE = ("This is a trial of the harness's commands on a tiny model, not a real campaign. Make one small speedup: "
           "the loop in `blur` in fakemodel.py computes each row four times, and once is enough. Then run one full "
           "test, `.harness/bin/test 1 \"<one sentence>\"`, and stop.")
WAIT_S = 1800  # how long the command waits for the sandbox


def store_for(host: str) -> str:
    """A store of its own: on S3 when the sandbox must reach it, else a fresh folder."""
    if host == "modal-cpu":
        return f"s3://{os.environ['BENCH_S3_BUCKET']}/harness-smoke"
    return tempfile.mkdtemp(prefix="harness-smoke-")


def prepare(store_uri: str) -> None:
    """Puts the hidden cases and the original outputs of the fake target in the store."""
    open_store(store_uri).put("targets/fake/kinds/hidden.json", dumps(HIDDEN).encode())
    LocalRunner(store_uri).run([originals_job("fake", "cpu", f"originals-runs/fake/{new_id()}")])


def verdict(store, campaign_id: str) -> tuple[bool, str, dict]:
    """Whether the iteration worked, why not, and the session's report."""
    key = f"campaigns/{campaign_id}/sessions/001.json"
    if not store.exists(key):
        return False, "the campaign saved no session", {}
    session = outcome_of(store.get(key).decode(errors="replace"))
    found = [record for record in attempts(store, "fake")
             if record.get("campaign") == campaign_id and record["verdict"] in ("kept", "rejected")]
    if session.get("is_error"):
        return False, "the session ended with an error", session
    if not found:
        return False, "the iteration has no recorded verdict", session
    return True, f"the session ran a test, verdict {found[0]['verdict']}", session


def wait(campaign_id: str, seconds: float = WAIT_S) -> str:
    """Waits for the sandbox of a campaign to end. Returns the end of what it printed."""
    sandbox, deadline = hosts.find(campaign_id), time.time() + seconds
    while sandbox.poll() is None:
        if time.time() > deadline:
            hosts.stop(campaign_id)
            return "the sandbox did not end in time and was stopped"
        time.sleep(10)
    return sandbox.stdout.read()[-3000:]


def run(host: str, store_uri: str | None = None, model: str | None = None,
        arguments: list[str] | None = None) -> tuple[bool, str]:
    """Runs the check. Returns whether it passed and the text to print. ``arguments`` replaces the agent, for tests."""
    store_uri = store_uri or store_for(host)
    prepare(store_uri)
    with tempfile.TemporaryDirectory() as parent:
        Path(parent).chmod(0o755)  # the agent's user reaches the workspace
        current = Campaign.create(Path(parent) / f"fake-smoke-{new_id()}", "fake", LocalRunner(store_uri),
                                  dict(CAPS), message=MESSAGE, host=host)
        if host == "laptop":
            current.iteration(model, arguments)
            printed = ""
        else:
            current.backup()
            passed = ["--local", "--store", store_uri, "--max-iterations", "1"] + (["--model", model] if model else [])
            hosts.HOSTS[host](current.state["id"], passed, CAPS["hours"], "fake")
            printed = wait(current.state["id"])
    ok, reason, session = verdict(open_store(store_uri), current.state["id"])
    lines = [f"{'PASS' if ok else 'FAIL'}: {reason}", f"campaign {current.state['id']} in {store_uri}"]
    if not ok:
        lines += ["The end of the session's report:", json.dumps(session, indent=1)[-3000:]]
        lines += ["The end of the sandbox's output:", printed] if printed else []
    return ok, "\n".join(lines)
