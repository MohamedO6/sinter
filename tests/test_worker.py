import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bench import jobs, worker

EXPERIMENT = Path(__file__).parent / "fixtures" / "experiments" / "tiny.yaml"


def make_job(sets=(), tags=()) -> dict:
    return {**jobs.build_job(EXPERIMENT, sets, tags), "bucket": "bucket"}


def test_run_writes_results_per_level_and_trial(fake_vllm):
    job = make_job()
    assert worker.run(job) == 0
    run = fake_vllm.run_dir(job["run_id"])
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["status"] == "succeeded"
    results = sorted(p.relative_to(run).as_posix() for p in (run / "results").rglob("run=*.json"))
    assert results == ["results/c1/run=0.json", "results/c1/run=1.json",
                       "results/c8/run=0.json", "results/c8/run=1.json"]
    result = json.loads((run / "results/c8/run=0.json").read_text())
    assert result["run_id"] == job["run_id"]
    assert result["max_concurrency"] == 8
    assert "FLASH_ATTN" in (run / "server.log").read_text()


def test_warmup_runs_at_each_level_with_its_own_seed(fake_vllm):
    job = make_job(["workload.warmup_prompts=3"])
    assert worker.run(job) == 0
    benches = [c for c in fake_vllm.calls() if c[:2] == ["bench", "serve"]]
    warmups = [c for c in benches if "--save-result" not in c]
    assert [c[c.index("--max-concurrency") + 1] for c in warmups] == ["1", "8"]
    assert all(c[c.index("--num-prompts") + 1] == "3" for c in warmups)
    seeds = [c[c.index("--seed") + 1] for c in benches]
    assert len(set(seeds)) == len(seeds) == 6


def test_server_failure_is_recorded(fake_vllm):
    fake_vllm.mode("oom")
    job = make_job()
    assert worker.run(job) == 1
    manifest = json.loads((fake_vllm.run_dir(job["run_id"]) / "manifest.json").read_text())
    assert manifest["status"] == "failed"
    assert "exited with 1 before it was ready" in manifest["error"]
    assert manifest["failure"]["kind"] == "oom"
    assert "CUDA out of memory" in manifest["failure"]["detail"]


def test_classify_failure():
    assert worker.classify_failure(worker.StartupTimeout("t"), "")["kind"] == "startup_timeout"
    assert worker.classify_failure(worker.StartupFailure("x"), "ValueError: bad flag")["kind"] == "startup_failure"
    assert worker.classify_failure(worker.BenchFailure("x"), "")["kind"] == "bench_failure"
    assert worker.classify_failure(worker.BenchFailure("x"), "ValueError: No available memory for the cache blocks")[
        "kind"] == "oom"
    assert worker.classify_failure(KeyError("k"), "")["kind"] == "unknown"


def test_manifest_has_gpu_fingerprint_and_clock_lock_result(fake_vllm):
    job = make_job()
    assert worker.run(job) == 0
    manifest = json.loads((fake_vllm.run_dir(job["run_id"]) / "manifest.json").read_text())
    gpu = manifest["env"]["gpus"][0]
    assert gpu["uuid"] == "GPU-abc"
    assert gpu["clocks.max.sm"] == "1980"
    assert manifest["env"]["hostname"]
    assert manifest["clocks"] == {"locked": False, "error": "Insufficient permissions"}


def test_runtime_truth_is_recorded(fake_vllm):
    job = make_job()
    assert worker.run(job) == 0
    run = fake_vllm.run_dir(job["run_id"])
    manifest = json.loads((run / "manifest.json").read_text())
    assert manifest["runtime"]["attention_backend"] == "FLASH_ATTN"
    assert manifest["runtime"]["cuda_graphs_captured"] is True
    metrics = json.loads((run / "results/c8/metrics.json").read_text())
    assert metrics["prefix_cache_queries"] == 100.0
    assert metrics["prefix_cache_hit_rate"] == 0.05


def make_pair(sets=("vllm_args.max_num_seqs=64",)) -> dict:
    now = datetime(2026, 10, 26, tzinfo=timezone.utc)
    base = jobs.build_job(EXPERIMENT, now=now)
    return {**jobs.build_pair(base, jobs.build_job(EXPERIMENT, sets, now=now)), "bucket": "bucket"}


def test_pair_alternates_arms_on_one_host(fake_vllm):
    pair = make_pair()
    base_id, cand_id = (j["run_id"] for j in pair["runs"])
    assert base_id.endswith("-base") and cand_id.endswith("-cand")
    assert worker.run(pair) == 0
    serves = [c for c in fake_vllm.calls() if c[0] == "serve"]
    order = ["--max-num-seqs" in c for c in serves]
    assert order == [False, True, True, False]  # rounds AB, BA
    for run_id in (base_id, cand_id):
        run = fake_vllm.run_dir(run_id)
        manifest = json.loads((run / "manifest.json").read_text())
        assert manifest["status"] == "succeeded" and manifest["pair_id"] == pair["pair_id"]
        assert sorted(p.name for p in (run / "results/c8").glob("run=*.json")) == ["run=0.json", "run=1.json"]
        metrics = json.loads((run / "results/c8/metrics.json").read_text())
        assert metrics["prefix_cache_queries"] == 200.0  # summed over both rounds


def test_pair_needs_same_image():
    pair = make_pair()
    base, cand = pair["runs"]
    cand["config"]["image"] = "other"
    with pytest.raises(ValueError, match="same image"):
        jobs.build_pair(base, cand)


def test_pair_stops_after_the_round_where_an_arm_fails(fake_vllm):
    fake_vllm.mode("oom:--max-num-seqs")
    pair = make_pair()
    assert worker.run(pair) == 1
    base, cand = (json.loads((fake_vllm.run_dir(j["run_id"]) / "manifest.json").read_text()) for j in pair["runs"])
    assert base["status"] == "succeeded"
    assert cand["status"] == "failed" and cand["failure"]["kind"] == "oom"
    assert len([c for c in fake_vllm.calls() if c[0] == "serve"]) == 2  # round 0 only
    results = fake_vllm.run_dir(pair["runs"][0]["run_id"]) / "results/c8"
    assert sorted(p.name for p in results.glob("run=*.json")) == ["run=0.json"]


def _alive(pid: int) -> bool:
    import os
    import time

    for _ in range(50):
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        time.sleep(0.05)
    return True


def test_startup_timeout_stops_the_server_and_its_children(tmp_path, monkeypatch):
    monkeypatch.setattr(worker, "SERVER_READY_TIMEOUT_S", 0.3)
    monkeypatch.setattr(worker, "POLL_INTERVAL_S", 0.05)
    pidfile = tmp_path / "child.pid"
    cmd = ["sh", "-c", f"sleep 30 & echo $! > {pidfile}; sleep 30"]
    server = worker.Server(cmd, open(tmp_path / "log", "w"))
    with pytest.raises(worker.StartupTimeout):
        server.__enter__()
    assert server.proc.poll() is not None
    assert not _alive(int(pidfile.read_text()))


def test_clock_lock_survives_unknown_clocks():
    result = worker.lock_clocks([{"clocks.max.sm": "[N/A]"}])
    assert result["locked"] is False and "[N/A]" in result["error"]


def test_upload_error_in_one_arm_still_writes_the_other(fake_vllm, monkeypatch):
    pair = make_pair()
    upload = worker.upload_dir

    def flaky(local, bucket, prefix):
        if prefix.endswith("-base/"):
            raise OSError("s3 down")
        upload(local, bucket, prefix)

    monkeypatch.setattr(worker, "upload_dir", flaky)
    assert worker.run(pair) == 1
    assert (fake_vllm.run_dir(pair["runs"][1]["run_id"]) / "manifest.json").exists()


def test_cost_uses_busy_time_and_price():
    assert worker.cost({"gpu_count": 8, "usd_per_gpu_hour": 2.0}, 1800) == {"busy_s": 1800, "gpu_hours": 4.0, "usd": 8.0}
    assert worker.cost({"gpu_count": 1}, 36)["usd"] is None


def test_manifest_records_cost(fake_vllm):
    job = make_job(["hardware.usd_per_gpu_hour=1.0"])
    assert worker.run(job) == 0
    cost = json.loads((fake_vllm.run_dir(job["run_id"]) / "manifest.json").read_text())["cost"]
    assert cost["busy_s"] > 0 and cost["usd"] is not None


def test_evals_run_once_per_arm_and_write_scores(fake_vllm):
    pair = make_pair()
    for job in pair["runs"]:
        job["evals"] = {**job["evals"], "tasks": ["gsm8k", "needle", "tools"], "limit": 10, "needle_items": 2,
                        "needle_tokens": 500}
    assert worker.run(pair) == 0
    run = fake_vllm.run_dir(pair["runs"][1]["run_id"])
    gsm8k = json.loads((run / "evals/gsm8k.json").read_text())
    assert gsm8k["n"] == 10 and gsm8k["correct"] == 1  # the fake always answers 18; problem 0 is 18
    assert json.loads((run / "evals/needle.json").read_text())["score"] == 1.0
    assert "skipped" in json.loads((run / "evals/tools.json").read_text())


def test_job_records_lineage():
    job = jobs.build_job(EXPERIMENT, parent="r0", hypothesis="h")
    assert (job["parent_run_id"], job["hypothesis"]) == ("r0", "h")


def test_custom_dataset_is_hashed_in_the_manifest(fake_vllm, tmp_path):
    trace = tmp_path / "trace.jsonl"
    trace.write_text('{"prompt": "hi", "output_tokens": 4}\n')
    job = make_job(["workload.dataset=custom", f"workload.dataset_path={trace}", "workload.output_len=-1"])
    assert worker.run(job) == 0
    manifest = json.loads((fake_vllm.run_dir(job["run_id"]) / "manifest.json").read_text())
    import hashlib

    assert manifest["dataset_sha256"] == hashlib.sha256(trace.read_bytes()).hexdigest()
    bench = next(c for c in fake_vllm.calls() if c[:2] == ["bench", "serve"])
    assert bench[bench.index("--dataset-path") + 1] == str(trace)


def test_profile_runs_after_the_trials_on_its_own_server(fake_vllm):
    job = make_job()
    job["profile"] = {"concurrency": 4, "num_prompts": 5}
    assert worker.run(job) == 0
    run = fake_vllm.run_dir(job["run_id"])
    assert (run / "profile/rank0.pt.trace.json.gz").exists()
    serves = [c for c in fake_vllm.calls() if c[0] == "serve"]
    assert len(serves) == 2 and "--profiler-config" in serves[1] and "--profiler-config" not in serves[0]
    profiled = [c for c in fake_vllm.calls() if "--profile" in c]
    assert len(profiled) == 1 and profiled[0][profiled[0].index("--max-concurrency") + 1] == "4"
    assert not any("--save-result" in c for c in profiled)


def test_hf_dataset_id_is_passed_through(fake_vllm):
    job = make_job(["workload.dataset=hf", "workload.dataset_path=likaixin/InstructCoder", "workload.input_len=null"])
    assert worker.run(job) == 0
    manifest = json.loads((fake_vllm.run_dir(job["run_id"]) / "manifest.json").read_text())
    assert "dataset_sha256" not in manifest
    bench = next(c for c in fake_vllm.calls() if c[:2] == ["bench", "serve"])
    assert bench[bench.index("--dataset-path") + 1] == "likaixin/InstructCoder"


def test_pair_lineage_belongs_to_the_candidate():
    base = jobs.build_job(EXPERIMENT, parent="r0", hypothesis="h")
    cand = jobs.build_job(EXPERIMENT, ["vllm_args.max_num_seqs=64"], parent="r0", hypothesis="h")
    b, c = jobs.build_pair(base, cand)["runs"]
    assert (b["parent_run_id"], b["hypothesis"]) == (None, None)
    assert (c["parent_run_id"], c["hypothesis"]) == ("r0", "h")
