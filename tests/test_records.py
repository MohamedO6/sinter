from harness.records import attempts, record_spend, spend, write_attempt
from harness.store import LocalStore


def test_attempts_and_spend_are_read_back(tmp_path):
    store = LocalStore(tmp_path)
    write_attempt(store, {"id": "a1", "target": "fake", "verdict": "kept"}, "--- a\n+++ b\n")
    write_attempt(store, {"id": "a2", "target": "fake", "verdict": "rejected"}, "")
    store.put("attempts/fake/a2/result.json", b"{}")
    assert [record["verdict"] for record in attempts(store, "fake")] == ["kept", "rejected"]
    assert store.get("attempts/fake/a1/change.diff") == b"--- a\n+++ b\n"
    record_spend(store, "B200", 100.0, 0.17, ["attempts/fake/a1"])
    assert sum(entry["dollars"] for entry in spend(store)) == 0.17
    assert spend(store, since="9999") == []
