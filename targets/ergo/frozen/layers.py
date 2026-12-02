# Copyright 2026 Amazon and the HuggingFace Inc. team. All rights reserved.
# Licensed under the Apache License, Version 2.0. See LICENSE in this folder.
# Derived from transformers 5.25.0, models/ergo/modeling_ergo.py.
"""One decoder layer of Ergo, with the dtypes of the reference: the residual stream is float32, the branches run in
bfloat16, and norms, residual gates, router scores and output scores are computed in float32."""

import torch
import torch.nn.functional as F

from .config import Config
from .weights import unpack_mxfp4

BRANCH = torch.bfloat16


def rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    """In float32, with the weight, then rounded to the dtype of `x`."""
    return F.rms_norm(x.float(), weight.shape, weight.float(), eps).to(x.dtype)


def relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.square(F.relu(x))


def residual_gate(branch: torch.Tensor, residual: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Adds a branch to the residual stream with a learned weight per hidden dimension."""
    gate = weight.sigmoid()
    keep = torch.sqrt(1.0 + gate) * torch.exp(-0.5 * F.softplus(weight))
    return gate * branch + keep * residual


def linear_fp32_out(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """x @ weight.T with both rounded to the dtype of `x` and the sums in float32 (router and output scores)."""
    weight = weight.to(x.dtype)
    if x.is_cuda and x.dtype in (torch.float16, torch.bfloat16) and not torch.is_grad_enabled():
        out = torch.mm(x.reshape(-1, weight.shape[1]), weight.T, out_dtype=torch.float32)
        return out.reshape(*x.shape[:-1], weight.shape[0])
    return F.linear(x.float(), weight.float())


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates the pairs of neighbouring values (0, 1), (2, 3), ..."""
    return torch.stack([-x[..., 1::2], x[..., 0::2]], dim=-1).flatten(-2)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    """x [batch, heads, tokens, head_dim]; cos and sin [batch, tokens, head_dim] in float32."""
    xf = x.float()
    return (xf * cos[:, None] + rotate_half(xf) * sin[:, None]).to(x.dtype)


class Layer:
    """Layer `index` of the checkpoint, from its tensors by their checkpoint names (see weights.expected)."""

    def __init__(self, config: Config, index: int, tensors: dict[str, torch.Tensor]):
        self.config, self.index = config, index
        self.is_global, self.is_dense = config.is_global(index), config.is_dense(index)
        t = {name.removeprefix(f"layers.{index}."): tensor for name, tensor in tensors.items()}
        self.device = t["attention.wqkv.weight"].device
        self.wqkv, self.wo = t["attention.wqkv.weight"], t["attention.wo.weight"]
        self.q_norm, self.k_norm = t["attention.q_norm.weight"], t["attention.k_norm.weight"]
        self.attention_norm, self.post_attention_norm = t["attention_norm.weight"], t["post_attention_norm.weight"]
        self.ffn_norm, self.post_ffn_norm = t["ffn_norm.weight"], t["post_ffn_norm.weight"]
        self.attention_gate, self.ffn_gate = t["post_attention_residual.scale"], t["post_ffn_residual.scale"]
        self.qk_scale = None
        if self.is_global and config.global_attention_scale is not None:
            self.qk_scale = torch.tensor(config.global_attention_scale**0.5, device=self.device).to(BRANCH)
        f = "feed_forward."
        if self.is_dense:
            self.up, self.down = t[f + "up.weight"], t[f + "down.weight"]
            return
        self.router = t[f + "gate_kernel"].t().contiguous()  # [experts, hidden]
        self.router_bias = t[f + "router_bias"]
        self.up_blocks, self.up_scales = t[f + "up_proj"], t[f + "up_proj_scale"]
        self.down_blocks, self.down_scales = t[f + "down_proj"], t[f + "down_proj_scale"]
        self.expert_norm = t[f + "expert_output_norm.scale"]
        # stored as [in, out]; kept as [out, in] like the weight of a linear layer
        self.shared_up = t[f + "shared_up_proj"].t().contiguous()
        self.shared_down = t[f + "shared_down_proj"].t().contiguous()
        self.shared_norm = t[f + "shared_expert_output_norm.scale"]

    def __call__(self, h: torch.Tensor, step, cache) -> torch.Tensor:
        """h [batch, tokens, hidden] in float32. `step` holds the positions and masks of the tokens (see model.Step),
        and `cache` the keys and values of this layer."""
        eps = self.config.rms_norm_eps
        x = rms_norm(h, self.attention_norm, eps).to(BRANCH)
        x = self.attention(x, step, cache)
        h = residual_gate(rms_norm(x.float(), self.post_attention_norm, eps), h, self.attention_gate)
        x = rms_norm(h, self.ffn_norm, eps).to(BRANCH)
        x = self.dense(x) if self.is_dense else self.moe(x)
        return residual_gate(rms_norm(x.float(), self.post_ffn_norm, eps), h, self.ffn_gate)

    def attention(self, x: torch.Tensor, step, cache) -> torch.Tensor:
        c = self.config
        b, t, _ = x.shape
        qkv = F.linear(x, self.wqkv).view(b, t, -1, c.head_dim)
        q, k, v = qkv.split((c.num_attention_heads, c.num_key_value_heads, c.num_key_value_heads), dim=-2)
        q = rms_norm(q, self.q_norm, c.rms_norm_eps).transpose(1, 2)
        k = rms_norm(k, self.k_norm, c.rms_norm_eps).transpose(1, 2)
        v = v.transpose(1, 2)
        if not self.is_global:
            q, k = apply_rope(q, step.cos, step.sin), apply_rope(k, step.cos, step.sin)
        if self.qk_scale is not None:
            q, k = q * self.qk_scale, k * self.qk_scale
        k, v = cache.update(self.index, k, v, step)
        mask = step.global_mask if self.is_global else step.local_mask
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, scale=c.head_dim**-0.5, enable_gqa=True)
        return F.linear(out.transpose(1, 2).reshape(b, t, -1), self.wo)

    def dense(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(relu2(F.linear(x, self.up)), self.down)

    def moe(self, x: torch.Tensor) -> torch.Tensor:
        """Sigmoid top-k routing over the routed experts, plus the shared expert. Each used expert's weights are
        unpacked from MXFP4 when it runs."""
        c = self.config
        k, hidden = c.num_experts_per_tok, c.hidden_size
        flat = x.reshape(-1, hidden)
        scores = linear_fp32_out(flat, self.router).sigmoid()
        experts = (scores + self.router_bias).topk(k, sorted=False).indices
        weights = scores.gather(1, experts)
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20) * c.moe_routed_scaling_factor
        weights = weights.to(flat.dtype).float()

        routes = experts.reshape(-1)  # one route per (token, choice), token-major
        out = torch.zeros(routes.shape[0], hidden, dtype=flat.dtype, device=flat.device)
        for expert in routes.unique().tolist():
            rows = (routes == expert).nonzero().squeeze(-1)
            up = unpack_mxfp4(self.up_blocks[expert], self.up_scales[expert], flat.dtype)
            down = unpack_mxfp4(self.down_blocks[expert], self.down_scales[expert], flat.dtype)
            out[rows] = F.linear(relu2(F.linear(flat[rows // k], up)), down)
        out = F.rms_norm(out.float(), (hidden,), eps=c.rms_norm_eps) * self.expert_norm[routes]
        out = out.to(flat.dtype).view(-1, k, hidden)
        routed = (out * weights.unsqueeze(-1)).sum(1).to(flat.dtype)

        shared = F.linear(relu2(F.linear(x, self.shared_up)), self.shared_down)
        return routed.view_as(x) + rms_norm(shared, self.shared_norm, c.rms_norm_eps)
