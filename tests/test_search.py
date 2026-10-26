import json
from pathlib import Path

import pytest

from bench import analysis, worker
from bench import config as cfg
from bench import search as srch

FIXTURES = Path(__file__).parent / "fixtures"
EXPERIMENT = FIXTURES / "experiments" / "tiny.yaml"


def searcher(fake_vllm, **changes) -> srch.Searcher:
    spec = cfg.load_search(FIXTURES / "searches" / "seqs.yaml").model_copy(update=changes)
    store = analysis.LocalStore(fake_vllm.s3 / "bucket")
    return srch.Searcher(spec, EXPERIMENT, store, lambda job: worker.run({**job, "bucket": "bucket"}), "s1")


@pytest.mark.parametrize("proposer", ["random", "tpe"])
def test_search_keeps_the_winners(fake_vllm, proposer):
    s = searcher(fake_vllm, proposer=proposer)
    summary = s.run()
    assert summary["done"] and summary["candidates"] == 3
    assert summary["incumbent"] == {"vllm_args.max_num_seqs": 128}
    assert summary["gpu_hours"] > 0
    ledger = json.loads((fake_vllm.s3 / "bucket/searches/s1/ledger.json").read_text())
    assert len({json.dumps(e["point"]) for e in ledger}) == 3
    accepted = [e for e in ledger if e["accepted"]]
    assert accepted and all(e["verdict"] == "win" for e in accepted)
    outcome = json.loads((fake_vllm.s3 / f"bucket/runs/{accepted[-1]['cand_run_id']}/outcome.json").read_text())
    assert outcome["search_id"] == "s1" and outcome["accepted"]
    manifest = json.loads((fake_vllm.s3 / f"bucket/runs/{accepted[-1]['cand_run_id']}/manifest.json").read_text())
    assert manifest["search_id"] == "s1" and "search" in manifest["tags"]


def test_failed_candidate_is_infeasible(fake_vllm):
    fake_vllm.mode("oom:--max-num-seqs")
    s = searcher(fake_vllm, max_candidates=1)
    s.run()
    (entry,) = s.ledger
    assert entry["verdict"] == "incomparable" and entry["failure"]["kind"] == "oom"
    assert not entry["accepted"] and s.incumbent == {}


def test_budget_stops_the_search(fake_vllm):
    s = searcher(fake_vllm, budget_gpu_hours=1e-9)
    assert s.run()["candidates"] == 1


def test_dry_run_prints_first_pair(capsys):
    import argparse

    from bench import cli

    assert cli.cmd_search(argparse.Namespace(search=str(FIXTURES / "searches" / "seqs.yaml"), dry_run=True)) == 0
    out = json.loads(capsys.readouterr().out)
    base, cand = out["first_pair"]["runs"]
    assert "--max-num-seqs" not in base["serve_cmd"] and "--max-num-seqs" in cand["serve_cmd"]


def test_win_must_hold_on_holdouts(fake_vllm, tmp_path):
    import shutil

    root = tmp_path / "configs"
    for kind in ("models", "hardware", "workloads", "experiments"):
        shutil.copytree(FIXTURES / kind, root / kind)
    (root / "workloads" / "long.yaml").write_text("input_len: 4096\noutput_len: 64\nnum_prompts: 8\nconcurrency: [2]\n")
    spec = cfg.load_search(FIXTURES / "searches" / "seqs.yaml").model_copy(
        update={"max_candidates": 1, "holdout_workloads": ["long"]})
    store = analysis.LocalStore(fake_vllm.s3 / "bucket")
    s = srch.Searcher(spec, root / "experiments" / "tiny.yaml", store,
                      lambda job: worker.run({**job, "bucket": "bucket"}), "s2")
    s.run()
    (entry,) = s.ledger
    assert entry["verdict"] == "win" and entry["accepted"]
    assert [h["workload"] for h in entry["holdouts"]] == ["confirm", "long"]
    long_run = json.loads((fake_vllm.s3 / f"bucket/runs/{entry['holdouts'][1]['cand_run_id']}/manifest.json").read_text())
    assert long_run["config"]["workload"]["name"] == "long"
    assert long_run["config"]["workload"]["seed"] == 1_000_000


def test_holdout_loss_rejects_the_win(fake_vllm, monkeypatch):
    s = searcher(fake_vllm, max_candidates=1)
    monkeypatch.setattr(s, "check_holdouts", lambda point, hypothesis: [{"workload": "confirm", "verdict": "loss"}])
    s.run()
    assert s.ledger[0]["verdict"] == "win" and not s.ledger[0]["accepted"] and s.incumbent == {}
