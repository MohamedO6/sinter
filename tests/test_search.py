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
    assert long_run["holdout"] == "long" and long_run["parent_run_id"] is None and long_run["hypothesis"] is None
    assert long_run["config"]["workload"]["name"] == "long"
    assert long_run["config"]["workload"]["seed"] == 1_000_000


def test_confirm_must_win_again(fake_vllm, monkeypatch):
    s = searcher(fake_vllm, max_candidates=1)
    monkeypatch.setattr(s, "check_holdouts", lambda point, hypothesis: [{"workload": "confirm", "verdict": "tie"}])
    s.run()
    assert not s.ledger[0]["accepted"] and s.incumbent == {}


def test_holdout_loss_rejects_the_win(fake_vllm, monkeypatch):
    s = searcher(fake_vllm, max_candidates=1)
    monkeypatch.setattr(s, "check_holdouts", lambda point, hypothesis: [{"workload": "confirm", "verdict": "loss"}])
    s.run()
    assert s.ledger[0]["verdict"] == "win" and not s.ledger[0]["accepted"] and s.incumbent == {}


class FakeClaude:
    """Returns the queued answers in order, like `client.beta.messages.create` would.

    A dict answer is sent as JSON, a string as is. `served` is the model that answers.
    """

    def __init__(self, answers, served="claude-opus-5-5"):
        self.answers = list(answers)
        self.served = served
        self.requests = []
        self.beta = self
        self.messages = self

    def create(self, **kwargs):
        from types import SimpleNamespace as NS

        self.requests.append(kwargs)
        answer = self.answers.pop(0)
        text = answer if isinstance(answer, str) else json.dumps(answer)
        return NS(stop_reason="end_turn", content=[NS(type="text", text=text)], model=self.served,
                  usage=NS(input_tokens=1000, output_tokens=100))


def test_llm_proposer_changes_one_key_and_retries_invalid_choices(tmp_path):
    lessons = tmp_path / "SKILL.md"
    lessons.write_text("Lesson: bigger batches help.")
    space = {"vllm_args.max_num_seqs": [64, 128], "vllm_args.enable_chunked_prefill": [True, False]}
    claude = FakeClaude([
        {"action": "change", "key": "vllm_args.nope", "value_index": 0, "hypothesis": "x"},
        {"action": "change", "key": "vllm_args.max_num_seqs", "value_index": 1, "hypothesis": "more batching"},
        {"action": "stop", "key": "", "value_index": 0, "hypothesis": ""},
    ])
    p = srch.LlmProposer(space, "claude-opus-5-5", claude, lessons)
    incumbent = {"vllm_args.enable_chunked_prefill": False}
    proposal = p.propose(incumbent, {})
    assert proposal.point == {"vllm_args.enable_chunked_prefill": False, "vllm_args.max_num_seqs": 128}
    assert proposal.hypothesis == "more batching"
    assert "not a key of the search space" in claude.requests[1]["messages"][0]["content"]
    assert "bigger batches help" in claude.requests[0]["system"]
    assert claude.requests[0]["output_config"]["format"]["type"] == "json_schema"
    p.observe(proposal, 1.05, "win")
    assert p.propose(incumbent, {}) is None
    assert '"verdict": "win"' in claude.requests[2]["messages"][0]["content"]
    assert p.usage["calls"] == 3 and p.usage["usd"] == pytest.approx(3 * (1000 * 4 + 100 * 20) / 1e6)


def test_search_with_llm_proposer_records_llm_cost(fake_vllm):
    claude = FakeClaude([{"action": "change", "key": "vllm_args.max_num_seqs", "value_index": 2, "hypothesis": "h"},
                         {"action": "stop", "key": "", "value_index": 0, "hypothesis": ""}])
    spec = cfg.load_search(FIXTURES / "searches" / "seqs.yaml").model_copy(update={"proposer": "llm"})
    proposer = srch.LlmProposer(spec.space, spec.llm_model, claude)
    store = analysis.LocalStore(fake_vllm.s3 / "bucket")
    s = srch.Searcher(spec, EXPERIMENT, store, lambda job: worker.run({**job, "bucket": "bucket"}), "s3", proposer)
    summary = s.run()
    assert summary["incumbent"] == {"vllm_args.max_num_seqs": 128}
    assert summary["llm"]["calls"] == 2
    manifest = json.loads((fake_vllm.s3 / f"bucket/runs/{s.ledger[0]['cand_run_id']}/manifest.json").read_text())
    assert manifest["hypothesis"] == "h"


def test_screen_runs_the_best_predicted_first(fake_vllm):
    import sys

    screen = cfg.Screen(command=[sys.executable, str(FIXTURES / "screen_by_seqs.py")], pool=3, keep=1)
    s = searcher(fake_vllm, screen=screen, max_candidates=1)
    s.run()
    assert s.ledger[0]["point"] == {"vllm_args.max_num_seqs": 128}
    summary = json.loads((fake_vllm.s3 / "bucket/searches/s1/summary.json").read_text())
    assert sorted(x["predicted"] for x in summary["screened"]) == [32, 64, 128]


def test_screen_is_not_for_the_llm_proposer():
    spec = cfg.load_search(FIXTURES / "searches" / "seqs.yaml")
    with pytest.raises(ValueError):
        cfg.check_search(spec.model_copy(update={"proposer": "llm", "screen": cfg.Screen(command=["x"])}))


def test_llm_proposer_retries_cut_off_json_and_prices_the_served_model(tmp_path):
    claude = FakeClaude(['{"action": "change", "key": "vllm_',
                         {"action": "change", "key": "vllm_args.max_num_seqs", "value_index": 0, "hypothesis": "h"}],
                        served="claude-sonnet-5-5")
    p = srch.LlmProposer({"vllm_args.max_num_seqs": [64]}, "claude-opus-5-5", claude, tmp_path / "none.md")
    assert p.propose({}, {}).point == {"vllm_args.max_num_seqs": 64}
    assert "not valid JSON" in claude.requests[1]["messages"][0]["content"]
    assert p.usage["usd"] == pytest.approx(2 * (1000 * 2 + 100 * 10) / 1e6)


def test_relative_score_when_only_the_candidate_meets_the_slo():
    def run(throughput, ttft):
        results = {c: [{"output_throughput": t, "p99_ttft_ms": ttft[c]}] * 2 for c, t in throughput.items()}
        return analysis.Run("r", {}, results)

    objective = cfg.Objective(slo={"p99_ttft_ms": 100})
    base = run({1: 100.0, 8: 500.0}, {1: 120, 8: 300})  # misses the SLO everywhere
    cand = run({1: 110.0, 8: 520.0}, {1: 90, 8: 300})  # meets it at c1
    assert srch.relative_score(base, cand, objective) == pytest.approx(1.1)
    assert srch.relative_score(cand, base, objective) is None
