# Copyright 2025 The Qwen Team and The HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in this folder.
# Derived from transformers 5.25.0, models/qwen3_5/modeling_qwen3_5.py.
"""One decoder layer of the Qwen 3.8 language model, with the dtypes of the reference: the residual stream and the
branches are bfloat16 (the dtype of the weights); norms, the gated delta rule and its state are float32.

Every 4th layer (3, 7, ...) mixes tokens with gated softmax attention over all earlier tokens, with rotary embeddings
on the first quarter of each head. The others use a gated delta rule (Gated DeltaNet): a causal convolution over the
last 4 tokens, then a state of fixed size per head that each token decays and updates. On a GPU these run the kernels
that transformers takes from the Hub by default (kernels.py); elsewhere its PyTorch code, which only tests use."""

import torch
import torch.nn.functional as F

from .config import Config

CHUNK = 64  # tokens per chunk of the gated delta rule in a prefill


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """In float32, with the zero-centered weight (1 + weight), then rounded to the dtype of `x`."""
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    return (h * (1.0 + weight.float())).to(x.dtype)


def gated_rms_norm(x: torch.Tensor, gate: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """The norm of the output of the gated delta rule, times silu(gate)."""
    dtype = x.dtype
    h = x.float()
    h = h * torch.rsqrt(h.pow(2).mean(-1, keepdim=True) + eps)
    h = weight * h.to(dtype)
    return (h * F.silu(gate.float())).to(dtype)


def l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates the pairs of values (i, i + half)."""
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat((-x2, x1), dim=-1)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [batch, heads, tokens, head_dim]; cos and sin [tokens, rotary_dim] in the dtype of x. The values past
    `rotary_dim` pass unchanged."""
    r = cos.shape[-1]
    turned, rest = x[..., :r], x[..., r:]
    return torch.cat([turned * cos + rotate_half(turned) * sin, rest], dim=-1)


def chunk_gated_delta_rule(q, k, v, g, beta, state):
    """The gated delta rule over many tokens, a chunk of CHUNK tokens at a time. q, k [batch, tokens, heads, dk];
    v [batch, tokens, heads, dv]; g (the log of the decay) and beta [batch, tokens, heads]; state [batch, heads, dk, dv]
    in float32. q and k have as many heads as v. Returns the output [batch, tokens, heads, dv] in float32 and the
    state after the last token."""
    b, t, heads, dk = k.shape
    q, k, v, beta, g = (x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
                        for x in (q, k, v, beta, g))
    q, k = l2norm(q), l2norm(k)
    q = q * dk**-0.5
    pad = (CHUNK - t % CHUNK) % CHUNK
    q, k, v = (F.pad(x, (0, 0, 0, pad)) for x in (q, k, v))
    beta, g = (F.pad(x, (0, pad)) for x in (beta, g))
    chunks = (t + pad) // CHUNK
    v_beta, k_beta = v * beta.unsqueeze(-1), k * beta.unsqueeze(-1)
    q, k, k_beta, v_beta = (x.reshape(b, heads, chunks, CHUNK, x.shape[-1]) for x in (q, k, k_beta, v_beta))
    g = g.reshape(b, heads, chunks, CHUNK)
    upper = torch.ones(CHUNK, CHUNK, dtype=torch.bool, device=q.device).triu(1)
    cum = g.cumsum(dim=3)
    pairwise = (cum.unsqueeze(4) - cum.unsqueeze(3)).masked_fill(upper, float("-inf")).exp()
    system = (k_beta @ k.transpose(-1, -2)) * pairwise
    intra = (q @ k.transpose(-1, -2)) * pairwise
    new_values = torch.linalg.solve_triangular(system, v_beta, upper=False, unitriangular=True)
    k_cum = torch.linalg.solve_triangular(system, k_beta * cum.exp().unsqueeze(-1), upper=False, unitriangular=True)
    state = state.to(new_values)
    out = torch.zeros_like(new_values)
    q = q * cum.exp().unsqueeze(-1)
    k = k * (cum[..., -1:] - cum).exp().unsqueeze(-1)
    chunk_decay = cum[..., -1].exp()[..., None, None]
    for i in range(chunks):
        v_new = new_values[:, :, i] - k_cum[:, :, i] @ state
        out[:, :, i] = q[:, :, i] @ state + intra[:, :, i] @ v_new
        state = state * chunk_decay[:, :, i] + k[:, :, i].transpose(-1, -2) @ v_new
    out = out.reshape(b, heads, -1, v.shape[-1])[:, :, :t]
    return out.transpose(1, 2), state


def recurrent_gated_delta_rule(q, k, v, g, beta, state):
    """The gated delta rule one token at a time, with the arguments and results of chunk_gated_delta_rule."""
    t, dk = k.shape[1], k.shape[-1]
    q, k, v, beta, g = (x.transpose(1, 2).to(torch.float32, memory_format=torch.contiguous_format)
                        for x in (q, k, v, beta, g))
    q, k = l2norm(q), l2norm(k)
    q = q / dk**0.5
    state = state.to(v)
    out = torch.zeros_like(v)
    for i in range(t):
        state = state * g[:, :, i].exp()[..., None, None]
        remembered = (state * k[:, :, i].unsqueeze(-1)).sum(dim=-2)
        delta = (v[:, :, i] - remembered) * beta[:, :, i].unsqueeze(-1)
        state = state + k[:, :, i].unsqueeze(-1) * delta.unsqueeze(-2)
        out[:, :, i] = (state * q[:, :, i].unsqueeze(-1)).sum(dim=-2)
    return out.transpose(1, 2), state


class Layer:
    """Layer `index` of the checkpoint, from its tensors by their checkpoint names (see weights.expected)."""

    def __init__(self, config: Config, index: int, tensors: dict[str, torch.Tensor]):
        self.config, self.index = config, index
        self.kind = config.layer_type(index)
        t = {name.split(f"layers.{index}.", 1)[1]: tensor for name, tensor in tensors.items()}
        self.input_norm, self.post_norm = t["input_layernorm.weight"], t["post_attention_layernorm.weight"]
        self.gate, self.up, self.down = t["mlp.gate_proj.weight"], t["mlp.up_proj.weight"], t["mlp.down_proj.weight"]
        self.device, self.dtype = self.down.device, self.down.dtype
        if self.kind == "full_attention":
            names = ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm")
            a = {name: t[f"self_attn.{name}.weight"] for name in names}
            self.q_proj, self.k_proj, self.v_proj, self.o_proj = a["q_proj"], a["k_proj"], a["v_proj"], a["o_proj"]
            self.q_norm, self.k_norm = a["q_norm"], a["k_norm"]
            return
        a = "linear_attn."
        self.in_proj_qkv, self.in_proj_z = t[a + "in_proj_qkv.weight"], t[a + "in_proj_z.weight"]
        self.in_proj_a, self.in_proj_b = t[a + "in_proj_a.weight"], t[a + "in_proj_b.weight"]
        self.conv = t[a + "conv1d.weight"]  # [channels, 1, kernel]
        self.A_log, self.dt_bias = t[a + "A_log"], t[a + "dt_bias"]
        self.norm, self.out_proj = t[a + "norm.weight"], t[a + "out_proj.weight"]

    def __call__(self, h: torch.Tensor, step, cache) -> torch.Tensor:
        """h [batch, tokens, hidden] in the dtype of the weights. `step` holds the positions, rotary embeddings and
        mask of the tokens (see model.Step), and `cache` the state of this layer."""
        eps = self.config.rms_norm_eps
        x = rms_norm(h, self.input_norm, eps)
        x = self.attention(x, step, cache) if self.kind == "full_attention" else self.linear_attention(x, step, cache)
        h = h + x
        x = rms_norm(h, self.post_norm, eps)
        return h + F.linear(F.silu(F.linear(x, self.gate)) * F.linear(x, self.up), self.down)

    def attention(self, x: torch.Tensor, step, cache) -> torch.Tensor:
        c = self.config
        b, t, _ = x.shape
        d = c.head_dim
        q, gate = F.linear(x, self.q_proj).view(b, t, -1, 2 * d).chunk(2, dim=-1)
        gate = gate.reshape(b, t, -1)
        q = rms_norm(q, self.q_norm, c.rms_norm_eps).transpose(1, 2)
        k = rms_norm(F.linear(x, self.k_proj).view(b, t, -1, d), self.k_norm, c.rms_norm_eps).transpose(1, 2)
        v = F.linear(x, self.v_proj).view(b, t, -1, d).transpose(1, 2)
        q, k = apply_rope(q, step.cos, step.sin), apply_rope(k, step.cos, step.sin)
        k, v = cache.update(self.index, k, v, step)
        # as transformers calls SDPA on a GPU: with no mask, each key-value head serves 6 query heads in the kernel
        # (enable_gqa); with a mask, the key-value heads are repeated, which every backend takes
        if step.mask is None:
            out = F.scaled_dot_product_attention(q, k, v, is_causal=t > 1, scale=d**-0.5, enable_gqa=True)
        else:
            groups = q.shape[1] // k.shape[1]
            k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=step.mask, scale=d**-0.5)
        out = out.transpose(1, 2).reshape(b, t, -1) * torch.sigmoid(gate)
        return F.linear(out, self.o_proj)

    def linear_attention(self, x: torch.Tensor, step, cache) -> torch.Tensor:
        """With the GPU kernels of transformers on a GPU (see kernels.py), and with its PyTorch code elsewhere, which
        only the tests on the CPU use."""
        c = self.config
        b, t, _ = x.shape
        heads, dv = c.linear_num_value_heads, c.linear_value_head_dim
        mixed = F.linear(x, self.in_proj_qkv).transpose(1, 2)  # [batch, channels, tokens], channels contiguous
        z = F.linear(x, self.in_proj_z).view(b, t, heads, dv)
        beta = F.linear(x, self.in_proj_b).sigmoid()
        a = F.linear(x, self.in_proj_a)
        g = -self.A_log.float().exp() * F.softplus(a.float() + self.dt_bias)
        run = self.linear_attention_gpu if x.is_cuda else self.linear_attention_cpu
        out = run(mixed, beta, g, z, step, cache)
        return F.linear(out.reshape(b, t, -1), self.out_proj)

    def linear_attention_gpu(self, mixed, beta, g, z, step, cache) -> torch.Tensor:
        from . import kernels

        c = self.config
        b, _, t = mixed.shape
        conv_state, kernel, weight = cache.conv[self.index], self.conv.shape[-1], self.conv.squeeze(1)
        # the causal convolution over the last 4 tokens, as transformers calls it: one kernel for the token of a
        # decode step, which shifts the cached tokens; another over the cached tokens and the new ones otherwise
        if step.start > 0 and t == 1:
            mixed = kernels.causal_conv1d_step(mixed, conv_state, weight)
        else:
            if step.start > 0:
                mixed = torch.cat([conv_state, mixed], dim=-1)
            elif t < kernel:
                mixed = F.pad(mixed, (kernel - t, 0))
            conv_state.copy_(mixed[..., -kernel:])
            mixed = kernels.causal_conv1d(mixed, weight)[..., -t:]
        key_dim = c.linear_num_key_heads * c.linear_key_head_dim
        q, k, v = mixed.transpose(1, 2).split([key_dim, key_dim, c.value_dim], dim=-1)
        q, k = (y.reshape(b, t, -1, c.linear_key_head_dim) for y in (q, k))
        v = v.reshape(b, t, -1, c.linear_value_head_dim)
        # one token at a time in a decode step, in chunks in a prefill; no state before the first token
        rule = kernels.fused_recurrent_gated_delta_rule if t == 1 and step.start > 0 else kernels.chunk_gated_delta_rule
        state = cache.state[self.index] if step.start > 0 else None
        out, cache.state[self.index] = rule(q, k, v, g=g, beta=beta, initial_state=state, output_final_state=True,
                                            use_qk_l2norm_in_kernel=True, cu_seqlens=None)
        dv = c.linear_value_head_dim
        return kernels.rms_norm_gated(out.reshape(-1, dv), z.reshape(-1, dv), self.norm, None, "silu", residual=None,
                                      eps=c.rms_norm_eps, prenorm=False, residual_in_fp32=False)

    def linear_attention_cpu(self, mixed, beta, g, z, step, cache) -> torch.Tensor:
        c = self.config
        b, _, t = mixed.shape
        heads, dk, dv = c.linear_num_value_heads, c.linear_key_head_dim, c.linear_value_head_dim
        # the causal convolution over the last 4 tokens, the earlier ones from the cache, with the calls of
        # transformers: a padded convolution in a prefill, an unpadded one over the cache and the token in a decode step
        conv_state, kernel, channels = cache.conv[self.index], self.conv.shape[-1], mixed.shape[1]
        if step.start > 0:
            mixed = torch.cat([conv_state, mixed], dim=-1)
        conv_state.copy_(F.pad(mixed, (max(0, kernel - mixed.shape[-1]), 0))[..., -kernel:])
        if step.start > 0 and t == 1:
            mixed = F.conv1d(mixed, self.conv, groups=channels)[..., -1:]
        else:
            mixed = F.conv1d(mixed, self.conv, padding=kernel - 1, groups=channels)[..., :mixed.shape[-1]][..., -t:]
        mixed = F.silu(mixed).transpose(1, 2)

        key_dim = c.linear_num_key_heads * dk
        q, k, v = mixed.split([key_dim, key_dim, c.value_dim], dim=-1)
        repeat = heads // c.linear_num_key_heads
        q = q.reshape(b, t, -1, dk).repeat_interleave(repeat, dim=2)
        k = k.reshape(b, t, -1, dk).repeat_interleave(repeat, dim=2)
        v = v.reshape(b, t, heads, dv)
        # one token at a time in a decode step, in chunks in a prefill, as transformers does
        rule = recurrent_gated_delta_rule if t == 1 and step.start > 0 else chunk_gated_delta_rule
        out, cache.state[self.index] = rule(q, k, v, g, beta, cache.state[self.index])
        return gated_rms_norm(out.to(mixed.dtype), z, self.norm, c.rms_norm_eps)
