# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in this folder.
# Derived from transformers 5.25.0, models/qwen3_5/configuration_qwen3_5.py.
"""The settings of the Qwen 3.8 language model that the forward pass needs, read from the `text_config` of the
checkpoint's config.json."""

import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    vocab_size: int = 248320
    hidden_size: int = 5120
    intermediate_size: int = 17408
    num_hidden_layers: int = 64
    num_attention_heads: int = 24
    num_key_value_heads: int = 4
    head_dim: int = 256
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 48
    linear_value_head_dim: int = 128
    full_attention_interval: int = 4
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    partial_rotary_factor: float = 0.25

    @classmethod
    def load(cls, path: Path | str) -> "Config":
        """Reads config.json, or the config.json in a folder: its `text_config` when it has one. Keys that the forward
        pass does not use are ignored."""
        path = Path(path)
        if path.is_dir():
            path = path / "config.json"
        data = json.loads(path.read_text())
        data = data.get("text_config", data)
        data = {**data, **data.get("rope_parameters", {})}
        config = cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})
        types = [config.layer_type(i) for i in range(config.num_hidden_layers)]
        if data.get("layer_types", types) != types:
            raise ValueError("layer_types is not every full_attention_interval-th layer full attention")
        return config

    def layer_type(self, layer: int) -> str:
        """A "full_attention" layer attends to all earlier tokens with gated softmax attention. The others are
        "linear_attention": a gated delta rule over a state of fixed size."""
        return "full_attention" if (layer + 1) % self.full_attention_interval == 0 else "linear_attention"

    @property
    def rotary_dim(self) -> int:
        """The rotary embeddings turn the first `rotary_dim` values of each head; the rest pass unchanged."""
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def conv_dim(self) -> int:
        """The channels of the convolution of a linear-attention layer: queries, keys and values."""
        return 2 * self.linear_num_key_heads * self.linear_key_head_dim + self.value_dim

    @property
    def value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim
