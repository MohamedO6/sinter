# Copyright 2026 Amazon and the HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in this folder.
# Derived from transformers 5.25.0, models/ergo/configuration_ergo.py.
"""The settings of Ergo that the forward pass needs, read from the checkpoint's config.json."""

import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Config:
    vocab_size: int = 262144
    hidden_size: int = 8192
    num_hidden_layers: int = 64
    num_attention_heads: int = 64
    num_key_value_heads: int = 8
    first_dense_intermediate_size: int = 32768
    num_dense_blocks: int = 1
    moe_intermediate_size: int = 4096
    shared_intermediate_size: int = 8192
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_routed_scaling_factor: float = 8**0.5
    rms_norm_eps: float = 1e-12
    rope_theta: float = 1_000_000.0
    local_attention_window: int = 512
    global_attention_every_n_layers: int = 4
    global_attention_scale: float | None = None

    @classmethod
    def load(cls, path: Path | str) -> "Config":
        """Reads config.json, or the config.json in a folder. Keys that the forward pass does not use are ignored."""
        path = Path(path)
        if path.is_dir():
            path = path / "config.json"
        data = json.loads(path.read_text())
        return cls(**{f.name: data[f.name] for f in fields(cls) if f.name in data})

    @property
    def head_dim(self) -> int:
        return self.hidden_size // self.num_attention_heads

    def is_global(self, layer: int) -> bool:
        """A global layer attends to the whole context with no position embedding. The others attend to the last
        `local_attention_window` tokens, with rotary embeddings."""
        return (layer + 1) % self.global_attention_every_n_layers == 0

    def is_dense(self, layer: int) -> bool:
        """The first `num_dense_blocks` layers have one MLP. The others have routed experts and a shared expert."""
        return layer < self.num_dense_blocks
