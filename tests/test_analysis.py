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


SETUP = {"config": {"workload": {"name": "w"}, "hardware": {"name": "h"}}}


def compare(tmp_path, base, cand, objective=None, cand_ttft=100.0):
    write_run(tmp_path, "a", base, extra=SETUP)
    write_run(tmp_path, "b", cand, extra=SETUP, ttft=cand_ttft)
    store = analysis.LocalStore(tmp_path)
    return analysis.compare(analysis.load_run(store, "a"), analysis.load_run(store, "b"), objective or Objective())


def test_compare_win_tie_loss(tmp_path):
    result = compare(tmp_path, {1: [100, 101, 99], 8: [800, 801, 799], 32: [1000, 1001, 999]},
                     {1: [110, 111, 109], 8: [801, 802, 800], 32: [900, 901, 899]})
    assert [v.verdict for v in result.levels] == ["win", "tie", "loss"]
    assert result.verdict == "loss"
    assert result.levels[0].delta == pytest.approx(0.10)
    assert result.levels[0].ci[0] > 0


def test_compare_overall_win(tmp_path):
    assert compare(tmp_path, {1: [100, 101, 99]}, {1: [110, 111, 109]}).verdict == "win"


def test_noisy_level_gets_no_win(tmp_path):
    result = compare(tmp_path, {1: [100, 101, 99]}, {1: [150, 100, 120]})
    assert result.levels[0].verdict == "noisy"
    assert result.verdict == "noisy"


def test_one_trial_is_noisy(tmp_path):
    assert compare(tmp_path, {1: [100]}, {1: [120]}).verdict == "noisy"


def test_minimize_direction(tmp_path):
    objective = Objective(metric="output_throughput", direction="minimize")
    assert compare(tmp_path, {1: [100, 101, 99]}, {1: [90, 91, 89]}, objective).verdict == "win"


def test_slo_miss_is_a_loss(tmp_path):
    objective = Objective(slo={"p99_ttft_ms": 150})
    result = compare(tmp_path, {1: [100, 101, 99]}, {1: [200, 201, 199]}, objective, cand_ttft=300.0)
    assert result.levels[0].verdict == "slo_miss"
    assert result.verdict == "loss"


def test_different_workloads_are_incomparable(tmp_path):
    write_run(tmp_path, "a", {1: [1, 1]}, extra=SETUP)
    write_run(tmp_path, "b", {1: [1, 1]}, extra={"config": {"workload": {"name": "x"}, "hardware": {"name": "h"}}})
    store = analysis.LocalStore(tmp_path)
    result = analysis.compare(analysis.load_run(store, "a"), analysis.load_run(store, "b"), Objective())
    assert result.verdict == "incomparable"


def add_eval(root, run_id, task, correct, n=200):
    path = root / "runs" / run_id / "evals" / f"{task}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps({"task": task, "n": n, "correct": correct, "score": correct / n}))


def test_quality_regression_overrides_a_win(tmp_path):
    write_run(tmp_path, "a", {1: [100, 101, 99]}, extra=SETUP)
    write_run(tmp_path, "b", {1: [120, 121, 119]}, extra=SETUP)
    add_eval(tmp_path, "a", "gsm8k", 180)
    add_eval(tmp_path, "b", "gsm8k", 150)
    store = analysis.LocalStore(tmp_path)
    result = analysis.compare(analysis.load_run(store, "a"), analysis.load_run(store, "b"), Objective())
    assert result.verdict == "quality_regression"
    assert result.reasons == ["gsm8k: 0.750 vs 0.900"]


def test_small_eval_drop_is_not_a_regression(tmp_path):
    write_run(tmp_path, "a", {1: [100, 101, 99]}, extra=SETUP)
    write_run(tmp_path, "b", {1: [120, 121, 119]}, extra=SETUP)
    add_eval(tmp_path, "a", "gsm8k", 180)
    add_eval(tmp_path, "b", "gsm8k", 175)
    store = analysis.LocalStore(tmp_path)
    assert analysis.compare(analysis.load_run(store, "a"), analysis.load_run(store, "b"), Objective()).verdict == "win"


def add_spec_metrics(root, run_id, accepted, drafts=1000.0):
    path = root / "runs" / run_id / "results" / "c1" / "metrics.json"
    metrics = {"spec_decode_num_drafts": drafts, **{f"spec_decode_accepted_pos_{i}": a for i, a in enumerate(accepted)}}
    path.write_text(json.dumps(metrics))


def test_acceptance_regression_rolls_back_a_drafter(tmp_path):
    write_run(tmp_path, "a", {1: [100, 101, 99]}, extra=SETUP)
    write_run(tmp_path, "b", {1: [120, 121, 119]}, extra=SETUP)
    add_spec_metrics(tmp_path, "a", [800, 600, 400])
    add_spec_metrics(tmp_path, "b", [810, 550, 400])
    store = analysis.LocalStore(tmp_path)
    base, cand = analysis.load_run(store, "a"), analysis.load_run(store, "b")
    assert analysis.acceptance_per_pos(base) == [0.8, 0.6, 0.4]
    result = analysis.compare(base, cand, Objective())
    assert result.verdict == "acceptance_regression"
    assert result.reasons == ["acceptance at position 1: 0.550 vs 0.600"]


def test_compare_record_writes_outcome(tmp_path):
    import argparse

    from bench import cli

    write_run(tmp_path, "a", {1: [100, 101, 99]}, extra=SETUP)
    write_run(tmp_path, "b", {1: [110, 111, 109]}, extra={**SETUP, "parent_run_id": "a", "hypothesis": "more seqs"})
    args = argparse.Namespace(baseline="a", candidate="b", local=str(tmp_path), json=True, record=True)
    assert cli.cmd_compare(args) == 0
    outcome = json.loads((tmp_path / "runs/b/outcome.json").read_text())
    assert outcome["verdict"] == "win" and outcome["baseline_run_id"] == "a"
    assert outcome["levels"]["1"]["verdict"] == "win"


def test_slo_flip_on_noisy_data_is_noisy(tmp_path):
    objective = Objective(slo={"p99_ttft_ms": 150})
    result = compare(tmp_path, {1: [100, 101, 99]}, {1: [150, 100, 120]}, objective, cand_ttft=300.0)
    assert result.levels[0].verdict == "noisy"
