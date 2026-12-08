import json

import pytest

from harness.records import attempts, load_state, record_spend, spend, write_attempt
from harness.store import LocalStore


def test_attempts_and_spend_are_read_back(tmp_path):
    store = LocalStore(tmp_path)
    write_attempt(store, {"id": "a1", "target": "fake", "verdict": "kept"}, "--- a\n+++ b\n")
    write_attempt(store, {"id": "a2", "target": "fake", "verdict": "rejected"}, "")
    store.put("attempts/fake/a2/result.json", b"{}")
    assert [record["verdict"] for record in attempts(store, "fake")] == ["kept", "rejected"]
    assert store.get("attempts/fake/a1/change.diff") == b"--- a\n+++ b\n"
    record_spend(store, "B200", 100.0, 0.17, ["attempts/fake/a1"])
    record_spend(store, "B200", 1.0, 0.01, ["scratch/fake/s1"])  # in the same second
    assert sum(entry["dollars"] for entry in spend(store)) == pytest.approx(0.18)
    assert spend(store, since="9999") == []


def test_a_state_that_counts_iterations_reads_as_sessions():
    stored = {"iterations": 3, "strategies": [{"n": 1, "iteration": 1}], "handoffs": [{"iteration": 2, "text": "t"}],
              "projects": [{"id": "p", "iteration": 3}]}
    state = load_state(json.dumps(stored).encode())
    assert state == {"sessions": 3, "strategies": [{"n": 1, "session": 1}], "handoffs": [{"session": 2, "text": "t"}],
                     "projects": [{"id": "p", "session": 3}]}
    assert load_state(json.dumps(state)) == state
