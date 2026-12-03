"""The Ergo start code against transformers' ErgoForCausalLM, on a tiny random checkpoint in the released layout.

Needs torch and safetensors, and transformers 5.25.0 for the comparisons with it (`pip install -e ".[torch]"`).
Skipped without them.
"""

import json
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file  # noqa: E402

sys.path.insert(0, str(Path(__file__).parents[1] / "targets" / "ergo" / "code"))
from ergo import Config, Model  # noqa: E402
from ergo.model import place  # noqa: E402
from ergo.weights import Checkpoint, expected, unpack_mxfp4  # noqa: E402

# 4 layers: layer 0 dense, layer 3 global, a window of 4 tokens
TINY = dict(vocab_size=128, hidden_size=64, num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            head_dim=16, first_dense_intermediate_size=96, num_dense_blocks=1, moe_intermediate_size=64,
            intermediate_size=64, shared_intermediate_size=96, num_experts=8, num_experts_per_tok=3,
            moe_routed_scaling_factor=2.5, rms_norm_eps=1e-6, rope_theta=10000.0, local_attention_window=4,
            global_attention_every_n_layers=4, max_position_embeddings=4096, tie_word_embeddings=False)


def tiny_checkpoint(folder: Path) -> dict:
    """Random weights with the released names, dtypes and layout, the experts packed as MXFP4."""
    config = Config(**{k: v for k, v in TINY.items() if k in Config.__dataclass_fields__})
    g = torch.Generator().manual_seed(0)
    tensors = {}
    for layer in [None, *range(config.num_hidden_layers)]:
        for name, (shape, kind) in expected(config, layer).items():
            if kind == "uint8" and name.endswith("_scale"):
                tensors[name] = torch.randint(121, 126, shape, generator=g, dtype=torch.uint8)
            elif kind == "uint8":
                tensors[name] = torch.randint(0, 256, shape, generator=g, dtype=torch.uint8)
            elif "norm" in name:
                tensors[name] = 1 + 0.2 * torch.randn(shape, generator=g)
            elif "residual" in name or "router_bias" in name or "tok_embeddings" in name:
                tensors[name] = torch.randn(shape, generator=g)
            else:
                tensors[name] = (torch.randn(shape, generator=g) / shape[-1] ** 0.5).to(torch.bfloat16)
    folder.mkdir(parents=True, exist_ok=True)
    save_file(tensors, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(
        {**TINY, "model_type": "ergo", "architectures": ["ErgoForCausalLM"], "torch_dtype": "bfloat16",
         "quantization_config": {"quant_method": "mxfp4"}}))
    return tensors


def reference(tensors: dict, folder: Path):
    """transformers' ErgoForCausalLM on the same weights. transformers 5.25.0 cannot load the packed experts
    (its MXFP4 loader knows only GPT-OSS names), so they are unpacked with its own MXFP4 code into the BF16 layout."""
    pytest.importorskip("transformers", minversion="5.25.0")
    from transformers import ErgoForCausalLM
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    bf16 = {}
    for name, tensor in tensors.items():
        if name.endswith("_scale") and tensor.dtype == torch.uint8:
            continue
        if tensor.dtype == torch.uint8:
            scales = tensors[name + "_scale"]
            tensor = convert_moe_packed_tensors(tensor.view(*scales.shape, 16), scales)  # [experts, in, out]
        bf16[name] = tensor
    folder.mkdir(parents=True, exist_ok=True)
    save_file(bf16, folder / "model.safetensors")
    (folder / "config.json").write_text(json.dumps(
        {**TINY, "model_type": "ergo", "architectures": ["ErgoForCausalLM"], "torch_dtype": "bfloat16"}))
    return ErgoForCausalLM.from_pretrained(folder, dtype=torch.bfloat16).eval()


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ergo")
    return folder / "packed", tiny_checkpoint(folder / "packed")


@pytest.fixture(scope="module")
def model(checkpoint):
    return Model.load(checkpoint[0], devices=["cpu"])


@pytest.fixture(scope="module")
def ref(checkpoint):
    folder, tensors = checkpoint
    return reference(tensors, folder.parent / "bf16")


def prompts(batch: int, tokens: int, seed: int = 1) -> torch.Tensor:
    return torch.randint(0, TINY["vocab_size"], (batch, tokens), generator=torch.Generator().manual_seed(seed))


def test_unpacking_matches_transformers():
    pytest.importorskip("transformers", minversion="5.25.0")
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    g = torch.Generator().manual_seed(0)
    blocks = torch.randint(0, 256, (3, 8, 64), generator=g, dtype=torch.uint8)
    scales = torch.randint(110, 140, (3, 8, 4), generator=g, dtype=torch.uint8)
    theirs = convert_moe_packed_tensors(blocks.view(3, 8, 4, 16), scales)
    assert torch.equal(unpack_mxfp4(blocks, scales), theirs.transpose(1, 2))


def test_the_loader_reads_every_tensor_of_the_checkpoint(checkpoint):
    folder, _ = checkpoint
    config = Config.load(folder)
    names = {n: s for layer in [None, *range(4)] for n, (s, _) in expected(config, layer).items()}
    files = Checkpoint(folder)
    assert set(files.files) == set(names)
    assert all(tuple(t.shape) == names[n] for n, t in files.read(names, "cpu").items())


def test_layers_go_in_order_across_the_devices():
    devices = [f"cuda:{i}" for i in range(8)]
    placed = place(list(range(64)), devices)
    assert [placed[i].index for i in range(64)] == [i // 8 for i in range(64)]
    assert [d.index for d in place([2, 3, 4], ["cuda:0", "cuda:1"]).values()] == [0, 0, 1]


def test_hidden_states_and_scores_match_transformers_past_the_window(model, ref):
    tokens = prompts(2, 11)  # longer than the window of 4
    layer_outputs = []
    hooks = [layer.register_forward_hook(lambda module, args, output: layer_outputs.append(output))
             for layer in ref.model.layers]
    with torch.no_grad():
        out = ref(tokens)
    for hook in hooks:
        hook.remove()
    h = model.embeddings[tokens]
    for index in range(4):
        h = model.run_layer(index, h)
        torch.testing.assert_close(h, layer_outputs[index], rtol=0, atol=0)
    cache = model.new_cache(2, 11)
    torch.testing.assert_close(model.scores(model.forward(tokens, cache)), out.logits, rtol=0, atol=0)


def test_decode_with_the_cache_matches_a_full_pass(model):
    tokens = prompts(2, 12, seed=2)
    lengths = torch.tensor([5, 3])
    cache = model.new_cache(2, 16)
    padded = tokens[:, :5].clone()
    padded[1, 3:] = 0
    scores = [model.prefill(padded, cache, lengths)]
    for t in range(7):  # each row goes on with its own next tokens, past the window
        scores.append(model.decode(tokens[torch.arange(2), lengths + t], cache))
    for row in range(2):
        full = model.scores(model.forward(tokens[row:row + 1, :lengths[row] + 7], model.new_cache(1, 16)))[0]
        for t, step in enumerate(scores):
            torch.testing.assert_close(step[row], full[lengths[row] - 1 + t], rtol=1e-4, atol=1e-5)


def test_a_subset_of_layers_fed_the_recorded_hidden_states_matches_the_full_model(checkpoint, model):
    full = model
    part = Model.load(checkpoint[0], layers=[2, 3], devices=["cpu", "cpu"], embeddings=False, head=False)
    tokens = prompts(2, 9, seed=3)
    h = full.embeddings[tokens]
    for index in range(2):
        h = full.run_layer(index, h)
    cache = part.new_cache(2, 12)
    out = part.forward(h[:, :7], cache)
    expected_out = full.forward(tokens, full.new_cache(2, 9))
    torch.testing.assert_close(out, expected_out[:, :7], rtol=0, atol=0)
    for t in range(7, 9):
        torch.testing.assert_close(part.decode(h[:, t], cache), expected_out[:, t], rtol=1e-4, atol=1e-5)


def test_the_gpu_check_runs_on_a_tiny_checkpoint_and_finds_our_layers_equal(checkpoint, capsys):
    pytest.importorskip("transformers", minversion="5.25.0")
    sys.path.insert(0, str(Path(__file__).parents[1] / "targets" / "ergo"))
    import gpu_check

    gpu_check.main(checkpoint[0], "cpu", small=True)
    rows = [line.split() for line in capsys.readouterr().out.splitlines() if "each row alone, eager" in line]
    assert len(rows) == 4 and all(float(row[-2]) == 0 for row in rows)


def test_the_full_check_finds_the_starting_code_equal_to_itself(checkpoint, tmp_path, capsys):
    sys.path.insert(0, str(Path(__file__).parents[1] / "targets" / "ergo"))
    import full_check

    code = Path(full_check.__file__).parent / "code"
    cases = full_check.make_cases(["1", "2"], small=True)
    full_check.main(checkpoint[0], "cpu", None, ["1", "2"], ["2"], cases, {"start": code, "candidate": code},
                    tmp_path)
    out = capsys.readouterr().out
    compared, timing = (out.split("candidate timing")[i].splitlines() for i in (0, 1))
    compared = [line.split() for line in compared if line.startswith(("s1 ", "s2 "))]
    assert len(compared) == 2 and all(float(row[2]) == 0 and float(row[4]) == 0 for row in compared)
    assert all(row[5] == "100.00%" for row in compared)
    assert [line.split()[1] for line in timing if line.startswith("s")] == ["2"]
