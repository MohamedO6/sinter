import argparse
import json
from pathlib import Path

from bench import cli, worker

EXPERIMENT = Path(__file__).parent / "fixtures" / "experiments" / "tiny.yaml"


def make_job(sets=(), tags=()) -> dict:
    args = argparse.Namespace(experiment=str(EXPERIMENT), set=list(sets), tag=list(tags))
    return {**cli.build_job(args), "bucket": "bucket"}


def test_run_writes_results_per_level_and_trial(fake_vllm):
    job = make_job()
    assert worker.run(job) == 0
    run = fake_vllm.run_dir(job["run_id"])
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["status"] == "succeeded"
    results = sorted(p.relative_to(run).as_posix() for p in (run / "results").rglob("*.json"))
    assert results == ["results/c1/run=0.json", "results/c1/run=1.json",
                       "results/c8/run=0.json", "results/c8/run=1.json"]
    result = json.loads((run / "results/c8/run=0.json").read_text())
    assert result["run_id"] == job["run_id"]
    assert result["max_concurrency"] == 8
    assert "FLASH_ATTN" in (run / "server.log").read_text()


def test_server_failure_is_recorded(fake_vllm):
    fake_vllm.mode("oom")
    job = make_job()
    assert worker.run(job) == 1
    manifest = json.loads((fake_vllm.run_dir(job["run_id"]) / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert "exited with 1 before it was ready" in manifest["error"]
