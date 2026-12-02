# Copyright 2026 Amazon and the HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in this folder.
# Derived from transformers 5.25.0: conversion_mapping.py ("ergo") and integrations/mxfp4.py.
"""Reads the released weight files by their own tensor names, and unpacks the MXFP4 expert weights.

The routed expert weights stay packed: `up_proj` [experts, intermediate, hidden / 2] and `down_proj`
[experts, hidden, intermediate / 2] hold two 4-bit values per byte, the even value in the low half. Their scales,
`up_proj_scale` and `down_proj_scale`, hold one power-of-two exponent (plus 127) per 32 values of a row.
"""

import json
from pathlib import Path

import torch
from safetensors import safe_open

from .config import Config

# The values of the 16 4-bit codes (FP4 E2M1)
FP4_VALUES = [+0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]

# Tensors that stay in float32 whatever the file holds. All others run in bfloat16, except the packed experts.
FLOAT32 = ("norm", "scale", "router_bias", "gate_kernel", "tok_embeddings")


def unpack_mxfp4(blocks: torch.Tensor, scales: torch.Tensor, dtype=torch.bfloat16) -> torch.Tensor:
    """The weights [..., rows, columns] of packed bytes [..., rows, columns / 2] and scales [..., rows, columns / 32],
    with the math of `_convert_moe_packed_tensors` in transformers' integrations/mxfp4.py, without its transpose."""
    *prefix, rows, packed = blocks.shape
    blocks = blocks.reshape(-1, 16)  # one row per group of 32 values
    exponents = scales.reshape(-1, 1).to(torch.int32) - 127
    lut = torch.tensor(FP4_VALUES, dtype=dtype, device=blocks.device)
    out = torch.empty(blocks.shape[0], 32, dtype=dtype, device=blocks.device)
    out[:, 0::2] = lut[(blocks & 0x0F).to(torch.int)]
    out[:, 1::2] = lut[(blocks >> 4).to(torch.int)]
    torch.mul(out, torch.pow(2.0, exponents), out=out)  # torch.ldexp, which fails on a GPU after the first in torch 2.11
    return out.view(*prefix, rows, packed * 2)


def expected(config: Config, layer: int | None) -> dict[str, tuple[tuple[int, ...], str]]:
    """The name, shape and dtype class ("float", "uint8") of each tensor that the loader reads: of one layer, or of
    the embeddings, final norm and output head when `layer` is None."""
    c = config
    if layer is None:
        return {"tok_embeddings.weight": ((c.vocab_size, c.hidden_size), "float"),
                "norm.weight": ((c.hidden_size,), "float"),
                "output.weight": ((c.vocab_size, c.hidden_size), "float")}
    h, d = c.hidden_size, c.head_dim
    p = f"layers.{layer}."
    names = {
        p + "attention.wqkv.weight": (((c.num_attention_heads + 2 * c.num_key_value_heads) * d, h), "float"),
        p + "attention.wo.weight": ((h, c.num_attention_heads * d), "float"),
        p + "attention.q_norm.weight": ((d,), "float"),
        p + "attention.k_norm.weight": ((d,), "float"),
    }
    for norm in ("attention_norm", "post_attention_norm", "ffn_norm", "post_ffn_norm"):
        names[p + norm + ".weight"] = ((h,), "float")
    names[p + "post_attention_residual.scale"] = ((h,), "float")
    names[p + "post_ffn_residual.scale"] = ((h,), "float")
    f = p + "feed_forward."
    if c.is_dense(layer):
        i = c.first_dense_intermediate_size
        names[f + "up.weight"] = ((i, h), "float")
        names[f + "down.weight"] = ((h, i), "float")
        return names
    e, i, s = c.num_experts, c.moe_intermediate_size, c.shared_intermediate_size
    names.update({
        f + "gate_kernel": ((h, e), "float"),
        f + "router_bias": ((e,), "float"),
        f + "up_proj": ((e, i, h // 2), "uint8"),
        f + "up_proj_scale": ((e, i, h // 32), "uint8"),
        f + "down_proj": ((e, h, i // 2), "uint8"),
        f + "down_proj_scale": ((e, h, i // 32), "uint8"),
        f + "expert_output_norm.scale": ((e, h), "float"),
        f + "shared_up_proj": ((h, s), "float"),
        f + "shared_down_proj": ((s, h), "float"),
        f + "shared_expert_output_norm.scale": ((h,), "float"),
    })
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
        """The named tensors on `device`, in the dtype that the forward pass uses (see FLOAT32)."""
        by_file: dict[str, list[str]] = {}
        for name in names:
            by_file.setdefault(self.files[name], []).append(name)
        tensors = {}
        for file, file_names in by_file.items():
            with safe_open(self.folder / file, "pt", device=str(device)) as f:
                for name in file_names:
                    tensors[name] = self._dtype(name, f.get_tensor(name))
        return tensors

    @staticmethod
    def _dtype(name: str, tensor: torch.Tensor) -> torch.Tensor:
        if tensor.dtype == torch.uint8:
            return tensor
        if any(part in name for part in FLOAT32):
            return tensor.float()
        return tensor.to(torch.bfloat16)
