# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in this folder.
# Derived from transformers 5.25.0, models/qwen3_5/modeling_qwen3_5.py.
"""Reads the released weight files by their own tensor names. The language model's tensors are under
`model.language_model.`; the output head is `lm_head.weight`. The vision encoder (`model.visual.`) and the
multi-token prediction layer (`mtp.`) are never read. Every tensor keeps the dtype of its file (bfloat16)."""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from .config import Config

PREFIX = "model.language_model."


def expected(config: Config, layer: int | None) -> dict[str, tuple[int, ...]]:
    """The name and shape of each tensor that the loader reads: of one layer, or of the embeddings, final norm and
    output head when `layer` is None."""
    c = config
    h = c.hidden_size
    if layer is None:
        return {PREFIX + "embed_tokens.weight": (c.vocab_size, h), PREFIX + "norm.weight": (h,),
                "lm_head.weight": (c.vocab_size, h)}
    p = f"{PREFIX}layers.{layer}."
    names = {p + "input_layernorm.weight": (h,), p + "post_attention_layernorm.weight": (h,),
             p + "mlp.gate_proj.weight": (c.intermediate_size, h), p + "mlp.up_proj.weight": (c.intermediate_size, h),
             p + "mlp.down_proj.weight": (h, c.intermediate_size)}
    if c.layer_type(layer) == "full_attention":
        q, kv, d = c.num_attention_heads, c.num_key_value_heads, c.head_dim
        a = p + "self_attn."
        names.update({a + "q_proj.weight": (2 * q * d, h), a + "k_proj.weight": (kv * d, h),
                      a + "v_proj.weight": (kv * d, h), a + "o_proj.weight": (h, q * d),
                      a + "q_norm.weight": (d,), a + "k_norm.weight": (d,)})
        return names
    heads = c.linear_num_value_heads
    a = p + "linear_attn."
    names.update({a + "in_proj_qkv.weight": (c.conv_dim, h), a + "in_proj_z.weight": (c.value_dim, h),
                  a + "in_proj_a.weight": (heads, h), a + "in_proj_b.weight": (heads, h),
                  a + "conv1d.weight": (c.conv_dim, 1, c.linear_conv_kernel_dim),
                  a + "A_log": (heads,), a + "dt_bias": (heads,),
                  a + "norm.weight": (c.linear_value_head_dim,), a + "out_proj.weight": (h, c.value_dim)})
    return names


class Checkpoint:
    """The weight files of a folder: a `model.safetensors.index.json` with its files, or one `model.safetensors`."""

    def __init__(self, folder: Path | str):
        self.folder = Path(folder)
        index = self.folder / "model.safetensors.index.json"
        if index.exists():
            self.files = json.loads(index.read_text())["weight_map"]
        else:
            with safe_open(self.folder / "model.safetensors", "pt") as f:
                self.files = {name: "model.safetensors" for name in f.keys()}

    def read(self, names, device) -> dict[str, torch.Tensor]:
        """The named tensors on `device`, in the dtype of their file."""
        by_file: dict[str, list[str]] = {}
        for name in names:
            by_file.setdefault(self.files[name], []).append(name)
        tensors = {}
        for file, file_names in by_file.items():
            with safe_open(self.folder / file, "pt", device=str(device)) as f:
                for name in file_names:
                    tensors[name] = f.get_tensor(name)
        return tensors
