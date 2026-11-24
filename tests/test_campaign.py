import json
import shutil
import sys

import pytest
from conftest import FAST, FEWER_STEPS, HIDDEN

from harness import workspace
from harness.adapter import starting_code
from harness.campaign import Campaign
from harness.cases import dumps
from harness.cli import main
from harness.evaluation import originals_job
from harness.export import code_patches, export_branch
from harness.records import attempts
from harness.runners import LocalRunner
from harness.store import LocalStore

CAPS = {"gpu_dollars": 10.0, "agent_dollars": 10.0, "hours": 1.0, "max_failures_in_a_row": 2}
AGENT = '''
import json, pathlib, subprocess
run = lambda *line: subprocess.run(line, capture_output=True, text=True).stdout
source = pathlib.Path("fakemodel.py")
source.write_text(source.read_text().replace({old!r}, {new!r}))
quick = run(".harness/bin/test", "--quick")
chosen = run(".harness/bin/test", "--quick", "2", "3")
unknown = run(".harness/bin/test", "9", "a hypothesis")
diff = run(".harness/bin/git", "diff", "--stat")
no_hypothesis = run(".harness/bin/test")
tested = run(".harness/bin/test", {kind!r}, {subject!r})
run(".harness/bin/note", "the row loop ran four times")
again = run(".harness/bin/test", "another hypothesis")
print(json.dumps({{"total_cost_usd": 0.25, "quick": quick, "chosen": chosen, "unknown": unknown,
                  "tested": tested, "again": again, "diff": diff, "no_hypothesis": no_hypothesis}}))
'''


@pytest.fixture
def campaign(tmp_path) -> Campaign:
    store = LocalStore(tmp_path / "store")
    store.put("targets/fake/kinds/hidden.json", dumps(HIDDEN).encode())
    runner = LocalRunner(str(store.root))
    runner.run([originals_job("fake", "cpu", "originals-run")])
    return Campaign.create(tmp_path / "fake-1", "fake", runner, dict(CAPS))


def session(campaign: Campaign, tmp_path, edit, subject: str, kind: str = "1") -> dict:
    script = tmp_path / "agent.py"
    script.write_text(AGENT.format(old=edit[0], new=edit[1], subject=subject, kind=kind))
    return campaign.iteration(arguments=[sys.executable, str(script)])


def test_a_good_change_is_kept_and_profiled(campaign, tmp_path):
    report = session(campaign, tmp_path, FAST, "compute each row once")
    state, (record,) = campaign.state, attempts(campaign.store, "fake")
    assert report["tested"].startswith("Verdict: kept.") and "on average over the 3 kinds" in report["tested"]
    assert report["tested"].strip().endswith("Verdict: kept. This iteration is over. Stop now.")
    assert "The practice prompts of the quick stage:" in report["tested"]
    assert "Each image ran 3 times" in report["tested"]
    assert "96x96" in report["quick"] and "128x64" not in report["quick"]  # no argument means the first kind
    assert "128x64" in report["chosen"] and "64x128" in report["chosen"] and "96x96" not in report["chosen"]
    assert "No kind 9" in report["unknown"] and campaign.tests == 3
    assert "This iteration is over" in report["again"]
    assert "fakemodel.py" in report["diff"] and "Give your hypothesis" in report["no_hypothesis"]
    assert state["best"] == workspace.head(campaign.workspace) != state["base"]
    assert state["streak"] == 0 and state["kept"] == 1 and state["agent_dollars"] == 0.25 and state["profile"]
    assert record["verdict"] == "kept" and record["hypothesis"] == "compute each row once"
    assert record["special_note"] == "the row loop ran four times" and record["parent"] == state["base"]
    assert "if True" in campaign.store.get(f"attempts/fake/{record['id']}/change.diff").decode()

    final = campaign.finish(passes=3)
    assert len(final["decision"]["speed"]["kinds"]) == 3 and final["decision"]["correct"]["hidden"]

    repo = tmp_path / "repo"
    shutil.copytree(starting_code("fake"), repo / "targets" / "fake" / "code")
    for line in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "start"]):
        workspace.git(repo, *line)
    assert export_branch(campaign.state, campaign.workspace, repo) == "campaign/fake-1"
    assert workspace.git(repo, "log", "--format=%s", "campaign/fake-1").splitlines() == ["compute each row once", "start"]
    assert "if True" in workspace.git(repo, "show", "campaign/fake-1:targets/fake/code/fakemodel.py")

    later = Campaign.create(tmp_path / "fake-2", "fake", campaign.runner, dict(CAPS),
                            start=code_patches("campaign/fake-1", "fake", repo))
    assert later.state["base"] != later.state["best"] == workspace.head(later.workspace)
    assert workspace.subject(later.workspace, later.state["best"]) == "compute each row once"
    assert "if True" in (later.workspace / "fakemodel.py").read_text() and later.state["kept"] == 0


def test_another_machine_continues_a_campaign_from_the_store(campaign, tmp_path, capsys, monkeypatch):
    session(campaign, tmp_path, FAST, "compute each row once")
    assert campaign.run(max_iterations=0) == "0 iterations are done"
    store = str(campaign.store.root)
    main(["status", "--campaign", "fake-1", "--local", "--store", store])
    out = capsys.readouterr().out
    assert "stopped: 0 iterations are done" in out and "attempts: 1 kept, 0 rejected" in out
    assert "1 iterations, 1 kept" in out and "compute each row once" in out
    assert len(campaign.store.keys("campaigns/fake-1/sessions/")) == 3

    monkeypatch.setattr("harness.cli.CAMPAIGNS", tmp_path / "elsewhere")
    main(["campaign", "--resume", "fake-1", "--local", "--store", store, "--max-iterations", "0"])
    other = Campaign(tmp_path / "elsewhere" / "fake-1", campaign.runner)
    assert other.state["best"] == campaign.state["best"] == workspace.head(other.workspace)
    assert workspace.is_clean(other.workspace) and (other.workspace / ".harness" / "bin" / "test").exists()
    other.iteration(arguments=[sys.executable, "-c", "print('{}')"])
    stored = json.loads(campaign.store.get("campaigns/fake-1/state.json"))
    assert stored["iterations"] == 2 and stored["streak"] == 1 and stored["kept"] == 1

    repo = tmp_path / "repo"
    shutil.copytree(starting_code("fake"), repo / "targets" / "fake" / "code")
    for line in (["init", "-q", "-b", "main"], ["add", "-A"], ["commit", "-q", "-m", "start"]):
        workspace.git(repo, *line)
    monkeypatch.setattr("harness.export.ROOT", repo)
    main(["export", "--campaign", "fake-1", "--local", "--store", store])
    assert "branch: campaign/fake-1" in capsys.readouterr().out
    assert "if True" in workspace.git(repo, "show", "campaign/fake-1:targets/fake/code/fakemodel.py")


def test_a_lossy_change_is_reverted(campaign, tmp_path):
    report = session(campaign, tmp_path, FEWER_STEPS, "seven steps are enough")
    assert "The test ended after the quick stage: an image differs from its original." in report["tested"]
    assert "No attempt is recorded" in report["tested"] and "hid1" not in json.dumps(report)
    assert campaign.state["best"] == campaign.state["base"] == workspace.head(campaign.workspace)
    assert campaign.state["streak"] == 1 and attempts(campaign.store, "fake") == []  # a session with no verdict


def test_a_change_that_passes_the_quick_stage_and_fails_later_is_rejected(campaign, tmp_path):
    # Faster, and wrong only on images that are 64 pixels wide. The quick stage runs kind 1, which is 96 wide.
    wrong_on_one_kind = (FAST[0], "        if x.shape[1] == 64:\n            x = x * 0\n" + FAST[1])
    report = session(campaign, tmp_path, wrong_on_one_kind, "compute each row once")
    (record,) = attempts(campaign.store, "fake")
    assert "Verdict: rejected." in report["tested"] and not any(case.id in json.dumps(report) for case in HIDDEN)
    assert record["verdict"] == "rejected"
    assert "an image of a hidden case differs from its original" in record["reasons"]
    assert campaign.state["streak"] == 1 and campaign.state["best"] == workspace.head(campaign.workspace)
    assert campaign.state["best"] == campaign.state["base"] == workspace.head(campaign.workspace)
    assert "STEPS = 8" in (campaign.workspace / "fakemodel.py").read_text()
    assert campaign.state["streak"] == 1 and campaign.finish() is None


def test_a_session_with_no_submit_counts_as_a_failure_in_a_row(campaign):
    campaign.iteration(arguments=[sys.executable, "-c", "print('{}')"])
    assert campaign.state["streak"] == 1 and attempts(campaign.store, "fake") == []
    campaign.state["streak"] = 2
    assert campaign.run() == "2 evaluations in a row kept no change"


def test_the_gpu_budget_stops_a_campaign(campaign):
    campaign.state["gpu_dollars"] = 10.0
    assert campaign.stop_reason() == "the GPU budget is used" and campaign.test([])[1] == 1


def test_an_iteration_has_a_limit_on_tests(campaign):
    campaign.tests = 4
    text, code = campaign.test(["--quick"])
    assert code == 1 and "used its 4 tests" in text
