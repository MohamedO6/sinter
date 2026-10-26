import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import pytest

from bench import cli, overlays, worker
from bench import config as cfg

TESTS = Path(__file__).parent
EXPERIMENT = TESTS / "fixtures" / "experiments" / "tiny.yaml"
OVERLAY = 'experiment.overlays={"vllm/layers/norm.py": "fixtures/kernels/fast.py"}'


def test_resolve_hashes_sources_and_rejects_escaping_targets():
    (o,) = overlays.resolve(TESTS, {"vllm/layers/norm.py": "fixtures/kernels/fast.py"})
    assert o["target"] == "vllm/layers/norm.py" and o["content"] == "# fast kernel\n" and len(o["sha256"]) == 64
    for bad in ("/etc/passwd", "../x.py"):
        with pytest.raises(ValueError):
            overlays.resolve(TESTS, {bad: "fixtures/kernels/fast.py"})


def test_applied_restores_originals_and_removes_new_files(tmp_path):
    (tmp_path / "vllm").mkdir()
    (tmp_path / "vllm/a.py").write_text("original")
    files = [{"target": "vllm/a.py", "content": "new"}, {"target": "vllm/b/c.py", "content": "added"}]
    with overlays.applied(files, tmp_path):
        assert (tmp_path / "vllm/a.py").read_text() == "new"
        assert (tmp_path / "vllm/b/c.py").read_text() == "added"
    assert (tmp_path / "vllm/a.py").read_text() == "original"
    assert not (tmp_path / "vllm/b/c.py").exists()
    assert not list(tmp_path.rglob("*.bench-orig"))


def test_overlay_is_part_of_the_hash():
    plain, _, _ = cfg.resolve(EXPERIMENT)
    patched, _, _ = cfg.resolve(EXPERIMENT, [OVERLAY])
    assert patched.overlays[0]["source"] == "fixtures/kernels/fast.py"
    assert plain.spec_hash() != patched.spec_hash()


def test_pair_applies_overlays_to_the_candidate_only(fake_vllm, tmp_path, monkeypatch):
    root = tmp_path / "site-packages"
    (root / "vllm/layers").mkdir(parents=True)
    (root / "vllm/layers/norm.py").write_text("# stock kernel")
    monkeypatch.setattr(worker, "OVERLAY_ROOT", root)
    monkeypatch.setenv("FAKE_VLLM_SHOW_FILE", str(root / "vllm/layers/norm.py"))
    now = datetime(2026, 10, 26, tzinfo=timezone.utc)
    args = argparse.Namespace(experiment=str(EXPERIMENT), set=[OVERLAY], tag=[])
    base = cli.build_job(argparse.Namespace(**{**vars(args), "set": []}), now)
    pair = {**cli.build_pair(base, cli.build_job(args, now)), "bucket": "bucket"}
    assert worker.run(pair) == 0
    base_log, cand_log = ((fake_vllm.run_dir(j["run_id"]) / "server.log").read_text() for j in pair["runs"])
    assert "FILE # stock kernel COMPILE_CACHE_OFF=None" in base_log
    assert "FILE # fast kernel\n COMPILE_CACHE_OFF=1" in cand_log
    assert (root / "vllm/layers/norm.py").read_text() == "# stock kernel"
    manifest = json.loads((fake_vllm.run_dir(pair["runs"][1]["run_id"]) / "manifest.json").read_text())
    assert manifest["config"]["overlays"][0]["target"] == "vllm/layers/norm.py"
