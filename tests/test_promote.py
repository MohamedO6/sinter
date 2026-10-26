import shutil
from pathlib import Path

import pytest

from bench import analysis, promote, worker
from bench import config as cfg
from bench import search as srch

FIXTURES = Path(__file__).parent / "fixtures"


def make_repo(tmp_path) -> Path:
    root = tmp_path / "repo"
    for kind in ("models", "hardware", "workloads", "experiments"):
        shutil.copytree(FIXTURES / kind, root / "configs" / kind)
    (root / "configs/models/tiny.yaml").write_text(
        "hf_repo: example/tiny-model\nrevision: abc123\nvllm_args:\n  max_model_len: 4096  # keep this comment\n"
        "  kv_cache_dtype: fp8\n")
    lessons = root / promote.LESSONS
    lessons.parent.mkdir(parents=True)
    lessons.write_text("# Lessons\n\n## Dead ends\n\n- None recorded yet. Add each change that lost.\n")
    return root


def test_apply_point_keeps_comments_and_lists_manual_keys(tmp_path):
    root = make_repo(tmp_path)
    changed, manual = promote.apply_point(root, "tiny", {
        "vllm_args.max_num_seqs": 128, "vllm_args.speculative_config.method": "mtp", "workload.seed": 3})
    text = (root / "configs/models/tiny.yaml").read_text()
    assert "max_num_seqs: 128" in text and "# keep this comment" in text
    assert changed == [root / "configs/models/tiny.yaml"]
    assert manual == ["vllm_args.speculative_config.method", "workload.seed"]


def test_promote_dry_run_and_dead_ends(fake_vllm, tmp_path):
    spec = cfg.load_search(FIXTURES / "searches" / "seqs.yaml")
    store = analysis.LocalStore(fake_vllm.s3 / "bucket")
    s = srch.Searcher(spec, FIXTURES / "experiments" / "tiny.yaml", store,
                      lambda job: worker.run({**job, "bucket": "bucket"}), "s9")
    s.run()
    result = promote.promote(store, "s9", tmp_path, dry_run=True)
    body = result["body"]
    assert '`{"vllm_args.max_num_seqs": 128}`' in body
    assert "| Change |" in body and "confirm: " in body and "c8: +" in body


def entry(i, seqs, verdict, accepted=False, **extra):
    return {"i": i, "point": {"vllm_args.max_num_seqs": seqs}, "incumbent": {}, "verdict": verdict,
            "accepted": accepted, "cand_run_id": f"r{i}", **extra}


LEDGER = [
    entry(0, 64, "win", accepted=True),
    entry(1, 512, "incomparable", failure={"kind": "oom"}),
    entry(2, 32, "loss"),
    entry(3, 96, "win", holdouts=[{"workload": "confirm", "verdict": "tie"}]),
    entry(4, 48, "noisy"),
    entry(5, 40, "tie"),
    entry(6, 24, "incomparable", failure={"kind": "startup_timeout"}),
]


def test_dead_ends_are_measured_rejections_only(tmp_path):
    root = make_repo(tmp_path)
    lines = promote.dead_ends("s9", LEDGER)
    assert [line.split("`: ", 1)[1].split(". Search")[0] for line in lines] == [
        "failed (oom)", "loss", "won, then tie on confirm"]
    text = promote.add_dead_ends(root, lines).read_text()
    assert text == "# Lessons\n\n## Dead ends\n\n" + "\n".join(lines) + "\n"


def test_promote_commits_to_a_branch_from_main(fake_vllm, tmp_path, monkeypatch):
    import subprocess

    spec = cfg.load_search(FIXTURES / "searches" / "seqs.yaml").model_copy(update={"max_candidates": 1})
    store = analysis.LocalStore(fake_vllm.s3 / "bucket")
    srch.Searcher(spec, FIXTURES / "experiments" / "tiny.yaml", store,
                  lambda job: worker.run({**job, "bucket": "bucket"}), "s7").run()
    root = make_repo(tmp_path)
    remote = tmp_path / "remote.git"

    def run(*args, cwd=root):
        return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)

    run("git", "init", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    run("git", "init", "-b", "main")
    run("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "--allow-empty", "-m", "x")
    run("git", "add", "-A")
    run("git", "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-m", "configs")
    run("git", "remote", "add", "origin", str(remote))
    run("git", "push", "origin", "main")
    for var in ("GIT_AUTHOR", "GIT_COMMITTER"):
        monkeypatch.setenv(f"{var}_NAME", "t")
        monkeypatch.setenv(f"{var}_EMAIL", "t@t")
    real_run = subprocess.run
    gh_calls = []

    def fake_run(cmd, *a, **kw):
        if cmd[0] == "gh":
            gh_calls.append(cmd)
            return subprocess.CompletedProcess(cmd, 0, "https://github.com/x/y/pull/1\n", "")
        return real_run(cmd, *a, **kw)

    monkeypatch.setattr(promote.subprocess, "run", fake_run)
    result = promote.promote(store, "s7", root, dry_run=False)
    assert result == {"promoted": True, "branch": "promote/s7", "pr": "https://github.com/x/y/pull/1"}
    assert "max_num_seqs:" in run("git", "show", "promote/s7:configs/models/tiny.yaml").stdout
    assert run("git", "ls-remote", str(remote), "promote/s7").stdout
    assert gh_calls[0][:3] == ["gh", "pr", "create"]


def test_promote_refuses_when_overrides_shadow_the_change(fake_vllm, tmp_path, monkeypatch):
    import subprocess

    spec = cfg.load_search(FIXTURES / "searches" / "seqs.yaml").model_copy(update={"max_candidates": 1})
    store = analysis.LocalStore(fake_vllm.s3 / "bucket")
    srch.Searcher(spec, FIXTURES / "experiments" / "tiny.yaml", store,
                  lambda job: worker.run({**job, "bucket": "bucket"}), "s8").run()
    root = make_repo(tmp_path)
    exp = root / "configs/experiments/tiny.yaml"
    exp.write_text(exp.read_text().replace("    enforce_eager: true", "    enforce_eager: true\n    max_num_seqs: 8"))

    def run(*args, cwd=root):
        return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)

    for var in ("GIT_AUTHOR", "GIT_COMMITTER"):
        monkeypatch.setenv(f"{var}_NAME", "t")
        monkeypatch.setenv(f"{var}_EMAIL", "t@t")
    remote = tmp_path / "remote.git"
    run("git", "init", "--bare", "-b", "main", str(remote), cwd=tmp_path)
    run("git", "init", "-b", "main")
    run("git", "add", "-A")
    run("git", "commit", "-m", "configs")
    run("git", "remote", "add", "origin", str(remote))
    run("git", "push", "origin", "main")
    with pytest.raises(RuntimeError, match="resolves to spec_hash"):
        promote.promote(store, "s8", root, dry_run=False)
    assert run("git", "rev-parse", "--abbrev-ref", "HEAD").stdout.strip() == "main"
    assert not run("git", "status", "--porcelain").stdout
    assert not run("git", "branch", "--list", "promote/s8").stdout
