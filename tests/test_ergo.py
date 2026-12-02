"""The Ergo start code against transformers, on a tiny random checkpoint in the released layout.

Needs torch and safetensors, and transformers 5.25.0 for the comparisons with it (`pip install -e ".[ergo]"`).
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
from ergo import Config  # noqa: E402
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


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    folder = tmp_path_factory.mktemp("ergo")
    return folder / "packed", tiny_checkpoint(folder / "packed")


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
