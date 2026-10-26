import json

import pytest

from bench import analysis
from bench.config import Objective


def write_run(root, run_id, values, objective=None, extra=None, ttft=100.0):
    """values: {concurrency: [throughput per trial]}"""
    run = root / "runs" / run_id
    run.mkdir(parents=True)
    manifest = {"run_id": run_id, "status": "succeeded", "objective": objective or {}, **(extra or {})}
    (run / "manifest.json").write_text(json.dumps(manifest))
    for c, trials in values.items():
        for n, v in enumerate(trials):
            path = run / "results" / f"c{c}" / f"run={n}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"output_throughput": v, "p99_ttft_ms": ttft * c, "max_concurrency": c}))
    return analysis.LocalStore(root)


def test_level_stats_flags_noise_and_slo_misses(tmp_path):
    store = write_run(tmp_path, "r", {1: [100, 101, 99], 8: [700, 800, 900]})
    objective = Objective(slo={"p99_ttft_ms": 500})
    stats = analysis.run_stats(analysis.load_run(store, "r"), objective)
    assert stats[1].n == 3 and stats[1].mean == pytest.approx(100)
    assert not stats[1].noisy and stats[8].noisy
    assert stats[1].feasible and stats[8].slo_misses == ["p99_ttft_ms"]
    assert analysis.best_feasible(stats, objective).concurrency == 1


def test_load_run_requires_manifest(tmp_path):
    with pytest.raises(FileNotFoundError):
        analysis.load_run(analysis.LocalStore(tmp_path), "missing")


def test_report_prints_levels(tmp_path, capsys):
    import argparse

    from bench import cli

    write_run(tmp_path, "r", {1: [100, 101, 99], 8: [700, 800, 900]}, objective={"slo": {"p99_ttft_ms": 500}})
    assert cli.cmd_report(argparse.Namespace(run_id="r", local=str(tmp_path))) == 0
    out = capsys.readouterr().out
    assert "noisy slo:p99_ttft_ms" in out
    assert "best feasible: c1 100.00" in out
