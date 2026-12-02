# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in this folder.
# Derived from transformers 5.25.0, models/qwen3_5/modeling_qwen3_5.py.
"""The Qwen 3.8 language model for serving: any list of layers on any list of devices, a batch of requests of equal
length, prefill and decode with a cache.

    model = Model.load(folder, layers=range(64), devices=["cuda:0"])
    cache = model.new_cache(batch=4, capacity=4096)
    scores = model.prefill(tokens, cache)            # tokens [4, prompt]
    scores = model.decode(scores.argmax(-1), cache)  # one more token of each request

A model without the embeddings takes hidden states [batch, tokens, hidden] in place of tokens, and a model without the
output head returns the hidden states that leave its last layer, in bfloat16, in place of scores.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config
from .layers import Layer, rms_norm
from .weights import PREFIX, Checkpoint, expected


def place(layers: Sequence[int], devices: Sequence) -> dict[int, torch.device]:
    """Consecutive layers in order across the devices, as even as the counts allow."""
    per, extra = divmod(len(layers), len(devices))
    placed, start = {}, 0
    for i, device in enumerate(devices):
        count = per + (i < extra)
        placed.update({layer: torch.device(device) for layer in layers[start:start + count]})
        start += count
    return placed


class Cache:
    """What each layer keeps of `batch` requests of up to `capacity` tokens each: the keys and values of the attention
    layers, and the convolution input of the last 4 tokens and the float32 state of the linear-attention layers.
    `length` is the number of tokens of each request that the cache holds."""

    def __init__(self, config: Config, layers: dict[int, Layer], batch: int, capacity: int):
        c = config
        self.keys, self.values, self.conv, self.state = {}, {}, {}, {}
        for i, layer in layers.items():
            if layer.kind == "full_attention":
                shape = (batch, c.num_key_value_heads, capacity, c.head_dim)
                self.keys[i] = torch.zeros(shape, dtype=layer.dtype, device=layer.device)
                self.values[i] = torch.zeros(shape, dtype=layer.dtype, device=layer.device)
            else:
                self.conv[i] = torch.zeros(batch, c.conv_dim, c.linear_conv_kernel_dim, dtype=layer.dtype,
                                           device=layer.device)
                self.state[i] = torch.zeros(batch, c.linear_num_value_heads, c.linear_key_head_dim,
                                            c.linear_value_head_dim, dtype=torch.float32, device=layer.device)
        self.length, self.capacity = 0, capacity

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor, step: "Step"):
        """Writes the keys and values [batch, heads, tokens, head_dim] of the step's tokens, and returns all keys and
        values up to the step's last position."""
        self.keys[layer][:, :, step.start:step.end] = k
        self.values[layer][:, :, step.start:step.end] = v
        return self.keys[layer][:, :, :step.end], self.values[layer][:, :, :step.end]


class Step:
    """The positions of the tokens of one forward pass, their rotary embeddings and attention mask, on one device."""

    def __init__(self, config: Config, start: int, tokens: int, device, dtype):
        self.start, self.end = start, start + tokens
        positions = torch.arange(start, self.end, device=device)
        # a prefill from the first token is causal, and one token sees the whole cache: no mask. Otherwise the tokens
        # see the cache and the tokens before them.
        self.mask = None if start == 0 or tokens == 1 else torch.arange(self.end, device=device) <= positions[:, None]
        r = config.rotary_dim
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, r, 2, dtype=torch.float) / r))
        freqs = positions[:, None].float() * inv_freq.to(device)
        angles = torch.cat([freqs, freqs], dim=-1)
        self.cos, self.sin = angles.cos().to(dtype), angles.sin().to(dtype)


class Model:
    def __init__(self, config: Config, layers: dict[int, Layer], embeddings=None, norm=None, head=None):
        self.config, self.layers = config, layers
        self.embeddings, self.norm, self.head = embeddings, norm, head

    @classmethod
    def load(cls, folder: Path | str, layers: Iterable[int] | None = None, devices: Sequence = ("cuda",),
             embeddings: bool = True, head: bool = True) -> "Model":
        """Loads the given layers (all by default) from a checkpoint folder, consecutive layers in order across
        `devices`. The embeddings go to the first device, and the final norm and output head to the last."""
        config = Config.load(folder)
        layers = sorted(range(config.num_hidden_layers) if layers is None else layers)
        checkpoint = Checkpoint(folder)
        loaded = {i: Layer(config, i, checkpoint.read(expected(config, i), device))
                  for i, device in place(layers, devices).items()}
        model = cls(config, loaded)
        if embeddings:
            name = PREFIX + "embed_tokens.weight"
            model.embeddings = checkpoint.read([name], devices[0])[name]
        if head:
            tensors = checkpoint.read([PREFIX + "norm.weight", "lm_head.weight"], devices[-1])
            model.norm, model.head = tensors[PREFIX + "norm.weight"], tensors["lm_head.weight"]
        return model

    def new_cache(self, batch: int, capacity: int) -> Cache:
        return Cache(self.config, self.layers, batch, capacity)

    @torch.no_grad()
    def forward(self, inputs: torch.Tensor, cache: Cache) -> torch.Tensor:
        """Runs the loaded layers over new tokens of each request: token ids [batch, tokens], or hidden states
        [batch, tokens, hidden] when the model has no embeddings. Returns the hidden states that leave the last
        layer, in the dtype of the weights."""
        tokens = inputs.shape[1]
        if cache.length + tokens > cache.capacity:
            raise ValueError(f"the cache holds {cache.capacity} tokens per request")
        if inputs.is_floating_point():
            h = inputs
        else:
            h = F.embedding(inputs.to(self.embeddings.device), self.embeddings)
        steps = {}
        for layer in self.layers.values():
            if layer.device not in steps:
                steps[layer.device] = Step(self.config, cache.length, tokens, layer.device, layer.dtype)
            h = layer(h.to(layer.device, layer.dtype), steps[layer.device], cache)
        cache.length += tokens
        return h

    def scores(self, hidden: torch.Tensor) -> torch.Tensor:
        """The scores (logits) over the vocabulary, in float32, of hidden states that left the last layer."""
        hidden = rms_norm(hidden.to(self.head.device, self.head.dtype), self.norm, self.config.rms_norm_eps)
        return F.linear(hidden, self.head).float()

    def prefill(self, inputs: torch.Tensor, cache: Cache) -> torch.Tensor:
        """Runs the prompts and returns the scores [batch, vocabulary] of the last token of each, or the hidden states
        [batch, tokens, hidden] when the model has no output head."""
        h = self.forward(inputs, cache)
        return h if self.head is None else self.scores(h[:, -1])

    def decode(self, inputs: torch.Tensor, cache: Cache) -> torch.Tensor:
        """Runs one more token of each request: token ids [batch], or hidden states [batch, hidden]. Returns its
        scores [batch, vocabulary], or the hidden states [batch, hidden] when the model has no output head."""
        h = self.forward(inputs[:, None], cache)[:, 0]
        return h if self.head is None else self.scores(h)

    def run_layer(self, index: int, hidden: torch.Tensor) -> torch.Tensor:
        """Runs one loaded layer alone over the hidden states [batch, tokens, hidden] of whole prompts."""
        layer = self.layers[index]
        cache = Cache(self.config, {index: layer}, hidden.shape[0], hidden.shape[1])
        step = Step(self.config, 0, hidden.shape[1], layer.device, layer.dtype)
        with torch.no_grad():
            return layer(hidden.to(layer.device, layer.dtype), step, cache)
