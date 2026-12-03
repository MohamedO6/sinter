import json
import re

import pytest

from conftest import FAST, HIDDEN, edited

from harness import hosts
from harness.cases import dumps
from harness.cli import main
from harness.store import LocalStore


def test_originals_then_submit_on_this_machine_with_relative_paths(tmp_path, capsys, monkeypatch):
    edited(tmp_path, "fast", *FAST)
    monkeypatch.chdir(tmp_path)
    # The store holds no hidden cases: those of the fake target are in the repository.
    common = ["--target", "fake", "--local", "--store", "store"]
    main(["originals", *common])
    assert "6 originals" in capsys.readouterr().out
    main(["submit", *common, "--candidate", "fast"])
    out = capsys.readouterr().out
    assert '"correct": {' in out and '"hidden": true' in out
    assert "worst" in out and "128x64" in out  # the table of the kinds, for a person


def test_a_campaign_on_another_host_is_put_in_the_store_and_continued_from_it(tmp_path, capsys, monkeypatch):
    started = []
    monkeypatch.setitem(hosts.HOSTS, "modal-cpu", lambda *arguments: started.append(arguments) or "sb-1")
    monkeypatch.setattr("harness.cli.CAMPAIGNS", tmp_path / "campaigns")
    monkeypatch.setattr(hosts, "find", lambda campaign_id: None)
    common = ["--local", "--store", str(tmp_path / "store")]
    main(["campaign", "--host", "modal-cpu", "--target", "fake", *common, "--gpu-dollars", "1", "--agent-dollars", "2",
          "--hours", "3", "--max-failures-in-a-row", "4", "--max-iterations", "0", "--message", "Try it."])
    (campaign_id, passed, hours, target), = started
    assert campaign_id.startswith("fake-") and hours == 3 and target == "fake" and f"campaign {campaign_id} runs in the sandbox sb-1" in \
        capsys.readouterr().out
    assert passed == [*common, "--max-iterations", "0"] and not (tmp_path / "campaigns").exists()

    main(["campaign", "--resume", campaign_id, *passed])  # what the host runs
    main(["status", "--campaign", campaign_id, *common])
    out = capsys.readouterr().out
    assert "stopped: 0 iterations are done" in out and "caps: GPU $1.00, agent $2.00, 3 hours" in out
    state = json.loads(LocalStore(tmp_path / "store").get(f"campaigns/{campaign_id}/state.json"))
    assert state["host"] == "modal-cpu" and state["message"] == "Try it."


def test_calibrate_writes_the_step_limits_of_a_stored_run_and_keeps_the_pixel_limits(tmp_path, capsys, monkeypatch):
    store = LocalStore(tmp_path / "store")
    store.put("targets/fake/kinds/hidden.json", dumps(HIDDEN).encode())
    limits = tmp_path / "targets" / "fake" / "limits.json"
    limits.parent.mkdir(parents=True)
    limits.write_text(json.dumps({"cpu": {"mean": 0.01, "worst": 0.5}, "B200": {"mean": 1.0, "worst": 2.0}}))
    monkeypatch.setattr("harness.cli.TARGETS", tmp_path / "targets")
    common = ["--target", "fake", "--local", "--store", str(store.root)]
    main(["originals", *common])
    main(["calibrate", *common, "--arms-per-job", "9"])
    run_id = re.search(r"run id (\S+)", capsys.readouterr().out).group(1)
    main(["calibrate", *common, "--reuse", run_id, "--write-steps"])
    assert "rule B separable: True" in capsys.readouterr().out
    written = json.loads(limits.read_text())
    assert written["B200"] == {"mean": 1.0, "worst": 2.0} and written["cpu"]["mean"] == 0.01
    assert set(written["cpu"]["steps"]) == {"error", "bias", "backstop_mean", "backstop_worst"}
    main(["calibrate", *common, "--reuse", run_id, "--write"])
    assert json.loads(limits.read_text())["cpu"]["mean"] > 0.01  # the pixel limits of this run


def test_a_campaign_that_ends_removes_its_scratch_home(tmp_path, monkeypatch):
    dropped = []
    monkeypatch.setattr("harness.cli.CAMPAIGNS", tmp_path / "campaigns")
    monkeypatch.setattr("harness.runners.LocalRunner.drop_scratch", lambda self, campaign: dropped.append(campaign))
    main(["campaign", "--target", "fake", "--local", "--store", str(tmp_path / "store"), "--gpu-dollars", "0",
          "--agent-dollars", "1", "--hours", "1", "--max-failures-in-a-row", "1"])
    (campaign,) = dropped
    assert campaign.startswith("fake-") and (tmp_path / "campaigns" / campaign).is_dir()


def test_a_missing_store_and_an_unknown_target_are_named_in_one_line(monkeypatch, capsys):
    monkeypatch.setattr("harness.cli.load_env", lambda: None)
    for name in ("HARNESS_STORE", "BENCH_S3_BUCKET"):
        monkeypatch.delenv(name, raising=False)
    with pytest.raises(SystemExit, match="Pass --store <folder>.*HARNESS_STORE.*BENCH_S3_BUCKET"):
        main(["status", "--campaign", "x"])
    with pytest.raises(SystemExit):
        main(["originals", "--target", "nope", "--local"])
    assert "invalid choice: 'nope'" in capsys.readouterr().err
