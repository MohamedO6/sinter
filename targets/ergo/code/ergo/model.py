# Copyright 2026 Amazon and the HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in this folder.
# Derived from transformers 5.25.0, models/ergo/modeling_ergo.py.
"""Ergo for serving: any list of layers on any list of devices, a batch of requests, prefill and decode with a cache
of keys and values.

    model = Model.load(folder, layers=range(64), devices=[f"cuda:{i}" for i in range(8)])
    cache = model.new_cache(batch=4, capacity=4096)
    scores = model.prefill(tokens, cache, lengths)   # tokens [4, longest prompt], right-padded
    scores = model.decode(scores.argmax(-1), cache)  # one more token of each request

A model without the embeddings takes hidden states [batch, tokens, hidden] in float32 in place of tokens, and a model
without the output head returns the hidden states that leave its last layer in place of scores.
"""

from collections.abc import Iterable, Sequence
from pathlib import Path

import torch
import torch.nn.functional as F

from .config import Config
from .layers import BRANCH, Layer, linear_fp32_out, rms_norm
from .weights import Checkpoint, expected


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
    """The keys and values of each layer of a model, for `batch` requests of up to `capacity` tokens each.
    `lengths[b]` is the number of tokens of request b that the cache holds."""

    def __init__(self, config: Config, layers: dict[int, Layer], batch: int, capacity: int):
        shape = (batch, config.num_key_value_heads, capacity, config.head_dim)
        self.keys = {i: torch.zeros(shape, dtype=BRANCH, device=layer.device) for i, layer in layers.items()}
        self.values = {i: torch.zeros(shape, dtype=BRANCH, device=layer.device) for i, layer in layers.items()}
        self.lengths = torch.zeros(batch, dtype=torch.long)
        self.capacity = capacity

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor, step: "Step"):
        """Writes the keys and values [batch, heads, tokens, head_dim] of the step's tokens at their positions, and
        returns all keys and values up to the step's last position."""
        rows = torch.arange(k.shape[0], device=k.device)[:, None]
        self.keys[layer][rows, :, step.positions] = k.transpose(1, 2)
        self.values[layer][rows, :, step.positions] = v.transpose(1, 2)
        return self.keys[layer][:, :, :step.end], self.values[layer][:, :, :step.end]


class Step:
    """The positions of the tokens of one forward pass, their rotary embeddings and attention masks, on one device."""

    def __init__(self, config: Config, starts: torch.Tensor, tokens: int, device):
        self.positions = (starts[:, None] + torch.arange(tokens)).to(device)  # [batch, tokens]
        self.end = int(starts.max()) + tokens
        keys = torch.arange(self.end, device=device)
        query = self.positions[:, None, :, None]  # [batch, 1, tokens, 1]
        self.global_mask = keys <= query
        self.local_mask = self.global_mask & (keys > query - config.local_attention_window)
        d = config.head_dim
        inv_freq = 1.0 / (config.rope_theta ** (torch.arange(0, d, 2, dtype=torch.float) / d))
        # float32 angles lose their phase at long positions, so they are computed in float64
        freqs = self.positions[..., None].double() * inv_freq.to(device=device, dtype=torch.double)
        angles = torch.repeat_interleave(freqs, 2, dim=-1)
        self.cos, self.sin = angles.cos().float(), angles.sin().float()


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
            model.embeddings = checkpoint.read(["tok_embeddings.weight"], devices[0])["tok_embeddings.weight"]
        if head:
            tensors = checkpoint.read(["norm.weight", "output.weight"], devices[-1])
            model.norm, model.head = tensors["norm.weight"], tensors["output.weight"]
        return model

    def new_cache(self, batch: int, capacity: int) -> Cache:
        return Cache(self.config, self.layers, batch, capacity)

    @torch.no_grad()
    def forward(self, inputs: torch.Tensor, cache: Cache, lengths: torch.Tensor | None = None,
                layers: Iterable[int] | None = None) -> torch.Tensor:
        """Runs the loaded layers, or the given ones of them, over new tokens of each request: token ids
        [batch, tokens], or hidden states [batch, tokens, hidden] when the model has no embeddings. Row b holds
        `lengths[b]` real tokens (all of them by default), followed by padding. Returns the hidden states that leave
        the last layer that runs, in float32."""
        batch, tokens = inputs.shape[:2]
        lengths = torch.full((batch,), tokens) if lengths is None else lengths.cpu()
        if int(cache.lengths.max()) + tokens > cache.capacity:
            raise ValueError(f"the cache holds {cache.capacity} tokens per request")
        h = F.embedding(inputs.to(self.embeddings.device), self.embeddings) if not inputs.is_floating_point() else inputs
        steps = {}
        chosen = self.layers if layers is None else {i: self.layers[i] for i in sorted(layers)}
        for index, layer in chosen.items():
            if layer.device not in steps:
                steps[layer.device] = Step(self.config, cache.lengths, tokens, layer.device)
            h = layer(h.to(layer.device), steps[layer.device], cache)
        cache.lengths += lengths
        return h

    def scores(self, hidden: torch.Tensor) -> torch.Tensor:
        """The scores (logits) over the vocabulary, in float32, of hidden states that left the last layer."""
        hidden = rms_norm(hidden.to(self.head.device), self.norm, self.config.rms_norm_eps)
        return linear_fp32_out(hidden.to(self.head.dtype), self.head)

    def prefill(self, inputs: torch.Tensor, cache: Cache, lengths: torch.Tensor | None = None,
                layers: Iterable[int] | None = None) -> torch.Tensor:
        """Runs the prompts and returns the scores [batch, vocabulary] of the last real token of each, or the hidden
        states [batch, tokens, hidden] when the model has no output head."""
        h = self.forward(inputs, cache, lengths, layers)
        if self.head is None:
            return h
        last = (torch.full((h.shape[0],), h.shape[1]) if lengths is None else lengths.cpu()) - 1
        return self.scores(h[torch.arange(h.shape[0]), last.to(h.device)])

    def decode(self, inputs: torch.Tensor, cache: Cache, layers: Iterable[int] | None = None) -> torch.Tensor:
        """Runs one more token of each request: token ids [batch], or hidden states [batch, hidden]. Returns its
        scores [batch, vocabulary], or the hidden states [batch, hidden] when the model has no output head."""
        h = self.forward(inputs[:, None], cache, layers=layers)[:, 0]
        return h if self.head is None else self.scores(h)

    def run_layer(self, index: int, hidden: torch.Tensor) -> torch.Tensor:
        """Runs one loaded layer alone over the hidden states [batch, tokens, hidden] of whole prompts."""
        layer = self.layers[index]
        cache = Cache(self.config, {index: layer}, hidden.shape[0], hidden.shape[1])
        with torch.no_grad():
            return layer(hidden.to(layer.device), Step(self.config, cache.lengths, hidden.shape[1], layer.device), cache)
