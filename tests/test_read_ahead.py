from harness.gpu import evaluate
from harness.gpu.evaluate import read_ahead, read_part, read_weights, weight_files


def test_the_weight_files_are_those_that_the_runtime_names(tmp_path, monkeypatch):
    folder = tmp_path / "flux-3-image-klein"
    for name in ("ae.safetensors", "text_encoder/model.safetensors", "variants/fp8r/dit.safetensors",
                 "variants/nvfp4/dit.safetensors"):
        (folder / name).parent.mkdir(parents=True, exist_ok=True)
        (folder / name).write_bytes(b"w" * 10)
    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path))
    found = weight_files({"target": "flux3_klein"})
    assert [str(path.relative_to(folder)) for path in found] == \
        ["ae.safetensors", "text_encoder/model.safetensors", "variants/fp8r/dit.safetensors"]
    monkeypatch.delenv("WEIGHTS_DIR")
    assert weight_files({"target": "flux3_klein"}) == []


def test_a_target_with_no_runtime_has_no_weight_files(monkeypatch, tmp_path):
    monkeypatch.setenv("WEIGHTS_DIR", str(tmp_path))
    assert weight_files({"target": "fake"}) == []


def test_the_parts_of_a_file_read_it_whole_and_the_job_waits_for_them(tmp_path, monkeypatch):
    path = tmp_path / "w.bin"
    path.write_bytes(bytes(range(256)) * 40)
    assert [read_part(path, offset, 3000) for offset in (0, 3000, 6000, 9000)] == [3000, 3000, 3000, 1240]
    monkeypatch.setattr(evaluate, "weight_files", lambda job: [path])
    monkeypatch.setattr(evaluate, "PART", 3000)
    evaluate.AHEAD.append(read_ahead({}))
    read_weights()
    assert evaluate.AHEAD == [] and "read_ahead" in evaluate.SPENT

