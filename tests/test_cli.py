import json

from conftest import FAST, HIDDEN, edited

from harness import hosts
from harness.cases import dumps
from harness.cli import main
from harness.store import LocalStore


def test_originals_then_submit_on_this_machine(tmp_path, capsys):
    store = LocalStore(tmp_path / "store")
    store.put("targets/fake/kinds/hidden.json", dumps(HIDDEN).encode())
    common = ["--target", "fake", "--local", "--store", str(store.root)]
    main(["originals", *common])
    assert "6 originals" in capsys.readouterr().out
    main(["submit", *common, "--candidate", str(edited(tmp_path, "fast", *FAST))])
    out = capsys.readouterr().out
    assert '"correct": {' in out and '"hidden": true' in out
    assert "worst spot" in out and "128x64" in out  # the table of the kinds, for a person


def test_a_campaign_on_another_host_is_put_in_the_store_and_continued_from_it(tmp_path, capsys, monkeypatch):
    started = []
    monkeypatch.setitem(hosts.HOSTS, "modal-cpu", lambda *arguments: started.append(arguments) or "sb-1")
    monkeypatch.setattr("harness.cli.CAMPAIGNS", tmp_path / "campaigns")
    monkeypatch.setattr(hosts, "find", lambda campaign_id: None)
    common = ["--local", "--store", str(tmp_path / "store")]
    main(["campaign", "--host", "modal-cpu", "--target", "fake", *common, "--gpu-dollars", "1", "--agent-dollars", "2",
          "--hours", "3", "--max-failures-in-a-row", "4", "--max-iterations", "0", "--message", "Try it."])
    (campaign_id, passed, hours), = started
    assert campaign_id.startswith("fake-") and hours == 3 and f"campaign {campaign_id} runs in the sandbox sb-1" in \
        capsys.readouterr().out
    assert passed == [*common, "--max-iterations", "0"] and not (tmp_path / "campaigns").exists()

    main(["campaign", "--resume", campaign_id, *passed])  # what the host runs
    main(["status", "--campaign", campaign_id, *common])
    out = capsys.readouterr().out
    assert "stopped: 0 iterations are done" in out and "caps: GPU $1.00, agent $2.00, 3 hours" in out
    state = json.loads(LocalStore(tmp_path / "store").get(f"campaigns/{campaign_id}/state.json"))
    assert state["host"] == "modal-cpu" and state["message"] == "Try it."
