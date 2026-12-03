"""The Qwen start code against transformers' Qwen3_5ForCausalLM, on a tiny random checkpoint with the released names.

Needs torch and safetensors, and transformers 5.25.0 to make the checkpoint and compare with it
(`pip install -e ".[torch]"`). Skipped without them.
"""

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
pytest.importorskip("transformers", minversion="5.25.0")
from safetensors.torch import save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "targets" / "qwen" / "code"))
from qwen import Config, Model  # noqa: E402
from qwen.weights import Checkpoint, expected  # noqa: E402

# 8 layers: 3 and 7 attend to all tokens, the others are linear attention
TINY = dict(vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=8, num_attention_heads=4,
            num_key_value_heads=2, head_dim=32, linear_conv_kernel_dim=4, linear_key_head_dim=16,
            linear_num_key_heads=2, linear_num_value_heads=4, linear_value_head_dim=16, full_attention_interval=4,
            rms_norm_eps=1e-6, hidden_act="silu", max_position_embeddings=4096, tie_word_embeddings=False,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.25,
                             "mrope_section": [2, 1, 1], "mrope_interleaved": True})


def reference(folder: Path):
    """transformers' Qwen3_5ForCausalLM with random weights, in bfloat16, and the same weights saved in `folder` under
    the released names (`model.language_model.`), with a vision and an MTP tensor that the loader must skip."""
    from transformers import Qwen3_5ForCausalLM, Qwen3_5TextConfig

    torch.manual_seed(0)
    model = Qwen3_5ForCausalLM(Qwen3_5TextConfig(**TINY)).eval()
    inv_freq = model.model.rotary_emb.inv_freq
    model.to(torch.bfloat16).model.rotary_emb.inv_freq = inv_freq  # float32, as from_pretrained keeps it
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name or "dt_bias" in name:
                p.copy_(0.2 * torch.randn(p.shape, generator=g))
            elif "A_log" in name:
                p.copy_(torch.rand(p.shape, generator=g) * 2 - 1)
            else:
                p.copy_(torch.randn(p.shape, generator=g) / p.shape[-1] ** 0.5)
    tensors = {("lm_head.weight" if name == "lm_head.weight" else "model.language_model." + name[len("model."):]):
               tensor.contiguous() for name, tensor in model.state_dict().items()}
    tensors["model.visual.blocks.0.attn.qkv.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    tensors["mtp.fc.weight"] = torch.zeros(4, 4, dtype=torch.bfloat16)
    folder.mkdir(parents=True, exist_ok=True)
    save_file(tensors, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(
        {"model_type": "qwen3_5", "architectures": ["Qwen3_5ForConditionalGeneration"],
         "text_config": {**TINY, "model_type": "qwen3_5_text", "dtype": "bfloat16",
                         "layer_types": model.config.layer_types}}))
    return model


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("qwen")
    return folder, reference(folder)


@pytest.fixture(scope="module")
def model(checkpoint):
    return Model.load(checkpoint[0], devices=["cpu"])


def prompts(batch: int, tokens: int, seed: int = 1) -> torch.Tensor:
    return torch.randint(0, TINY["vocab_size"], (batch, tokens), generator=torch.Generator().manual_seed(seed))


def test_the_loader_reads_the_language_model_and_skips_vision_and_mtp(checkpoint):
    config = Config.load(checkpoint[0])
    assert [config.layer_type(i) for i in range(8)] == checkpoint[1].config.layer_types
    names = {n: s for layer in [None, *range(8)] for n, s in expected(config, layer).items()}
    files = Checkpoint(checkpoint[0])
    assert set(files.files) - set(names) == {"model.visual.blocks.0.attn.qkv.weight", "mtp.fc.weight"}
    assert all(tuple(t.shape) == names[n] for n, t in files.read(names, "cpu").items())


def test_hidden_states_and_scores_match_transformers(model, checkpoint):
    ref = checkpoint[1]
    tokens = prompts(2, 150)  # three chunks of the delta rule, the last one partial
    layer_outputs = []
    hooks = [layer.register_forward_hook(lambda module, args, output: layer_outputs.append(output))
             for layer in ref.model.layers]
    with torch.no_grad():
        out = ref(tokens)
    for hook in hooks:
        hook.remove()
    h = model.embeddings[tokens]
    for index in range(8):
        h = model.run_layer(index, h)
        torch.testing.assert_close(h, layer_outputs[index], rtol=0, atol=0)
    scores = model.scores(model.forward(tokens, model.new_cache(2, 150)))
    torch.testing.assert_close(scores, out.logits.float(), rtol=0, atol=0)


def test_decode_with_the_cache_matches_transformers_and_a_full_pass(model, checkpoint):
    ref = checkpoint[1]
    tokens = prompts(2, 80, seed=2)
    cache = model.new_cache(2, 80)
    scores = [model.prefill(tokens[:, :70], cache)] + [model.decode(tokens[:, t], cache) for t in range(70, 80)]
    with torch.no_grad():
        theirs = ref(tokens[:, :70], use_cache=True)
        steps = [theirs.logits[:, -1]]
        for t in range(70, 80):
            theirs = ref(tokens[:, t:t + 1], cache=theirs.past_key_values, use_cache=True)
            steps.append(theirs.logits[:, -1])
    full = model.scores(model.forward(tokens, model.new_cache(2, 80)))
    for t, (ours, step) in enumerate(zip(scores, steps)):
        torch.testing.assert_close(ours, step.float(), rtol=0, atol=0)
        torch.testing.assert_close(ours, full[:, 69 + t], rtol=0.05, atol=0.05)


def test_a_prompt_in_two_parts_continues_the_state_of_the_first(model):
    tokens = prompts(1, 100, seed=4)
    cache = model.new_cache(1, 100)
    halves = torch.cat([model.forward(tokens[:, :37], cache), model.forward(tokens[:, 37:], cache)], 1)
    whole = model.forward(tokens, model.new_cache(1, 100))
    torch.testing.assert_close(halves, whole, rtol=0.05, atol=0.05)


def test_a_subset_of_layers_fed_the_recorded_hidden_states_matches_the_full_model(checkpoint, model):
    part = Model.load(checkpoint[0], layers=[2, 3, 4], devices=["cpu", "cpu"], embeddings=False, head=False)
    assert [layer.kind for layer in part.layers.values()] == ["linear_attention", "full_attention",
                                                              "linear_attention"]
    full = Model.load(checkpoint[0], layers=range(5), devices=["cpu"], head=False)
    tokens = prompts(2, 40, seed=3)
    h = model.embeddings[tokens]
    for index in range(2):
        h = model.run_layer(index, h)
    cache = part.new_cache(2, 40)
    out = part.forward(h[:, :32], cache)
    expected_out = full.forward(tokens, full.new_cache(2, 40))
    torch.testing.assert_close(out, expected_out[:, :32], rtol=0, atol=0)
    for t in range(32, 40):
        torch.testing.assert_close(part.decode(h[:, t], cache), expected_out[:, t], rtol=0.05, atol=0.05)


def test_the_gpu_check_runs_on_a_tiny_checkpoint_and_finds_our_layers_equal(checkpoint, capsys):
    import importlib.util

    path = Path(__file__).parents[1] / "targets" / "qwen" / "gpu_check.py"
    spec = importlib.util.spec_from_file_location("qwen_gpu_check", path)  # Ergo has a gpu_check too
    gpu_check = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gpu_check)
    gpu_check.main(checkpoint[0], "cpu", small=True)
    out = capsys.readouterr().out
    rows = [line.split() for line in out.splitlines() if "_attention" in line]
    assert len(rows) == 8 and all(float(row[-1]) == float(row[-2]) == 0 for row in rows), out
    assert "the same top token at 100.00% of prompt positions and 100.00% of decoded ones" in out
    assert "kind 2: batch 2, 70 + 3 tokens" in out


def test_the_layer_diagnosis_runs_on_a_tiny_checkpoint_and_finds_every_step_of_a_prefill_and_a_decode_equal(checkpoint, capsys):
    import importlib.util

    path = Path(__file__).parents[1] / "targets" / "qwen" / "diagnose_layer.py"
    spec = importlib.util.spec_from_file_location("qwen_diagnose_layer", path)
    diagnose = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(diagnose)
    diagnose.main(checkpoint[0], "cpu", small=True, index=0)
    out = capsys.readouterr().out
    rows = [line for line in out.splitlines() if line.endswith(("EQUAL", "differs"))]
    assert len(rows) == 78 and all(row.endswith("EQUAL") for row in rows), out
