import sys

from harness import smoke

KEEP = '''
import json, pathlib, subprocess
source = pathlib.Path("fakemodel.py")
source.write_text(source.read_text().replace({old!r}, {new!r}))
subprocess.run([".harness/bin/test", "1", "compute each row once"], capture_output=True)
print(json.dumps({{"is_error": False, "total_cost_usd": 0.0, "result": "done"}}))
'''


def test_a_session_that_records_a_verdict_passes(tmp_path):
    from conftest import FAST

    script = tmp_path / "agent.py"
    script.write_text(KEEP.format(old=FAST[0], new=FAST[1]))
    ok, text = smoke.run("laptop", str(tmp_path / "store"), arguments=[sys.executable, str(script)])
    assert ok and text.startswith("PASS: the session ran a test, verdict kept")


def test_a_session_with_an_error_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("harness.campaign.RETRY_S", 0)
    failed = [sys.executable, "-c", "print('{\"is_error\": true, \"result\": \"every command was denied\"}')"]
    ok, text = smoke.run("laptop", str(tmp_path / "store"), arguments=failed)
    assert not ok and text.startswith("FAIL: the session ended with an error") and "every command was denied" in text


def test_a_session_with_no_test_fails(tmp_path):
    ok, text = smoke.run("laptop", str(tmp_path / "store"), arguments=[sys.executable, "-c", "print('{}')"])
    assert not ok and text.startswith("FAIL: the iteration has no recorded verdict")


def test_the_store_of_a_sandbox_is_in_the_bucket_of_the_store(monkeypatch):
    monkeypatch.setenv("HARNESS_STORE", "s3://b/runs")
    assert smoke.store_for("modal-cpu") == "s3://b/harness-smoke"
