"""The GPU kernels of the gated delta rule layers, the ones transformers 5.25.0 takes from the Hub on a GPU when
`from_pretrained` kernelizes the model (its default when the `kernels` package is installed).

- FLA's Triton kernels: the chunked and the one-token gated delta rule, and the gated RMS norm. A copy of their
  source is in fla/ (see fla/README.md).
- mamba-ssm's CUDA causal convolution, from the compiled library of kernels-community/mamba-ssm that the image
  holds at LIBRARY (see runtime.json). The two functions below are its Python wrappers, `causal_conv1d_fn` and
  `causal_conv1d_update` of mamba-ssm (Copyright (c) 2024, Tri Dao; Apache License 2.0), for the calls the
  layers make: no bias, SiLU after the convolution.

Triton compiles each kernel at its first call in a process, and picks the fastest of its configurations for each
shape key then; both are kept in ~/.triton.
"""

from pathlib import Path

import torch

from .fla import (
    chunk_gated_delta_rule,
    fused_recurrent_gated_delta_rule,
    rms_norm_gated,
)

LIBRARY = Path("/opt/mamba-ssm/_mamba_ssm_cuda_3069a41.abi3.so")
_ops = None


def ops():
    global _ops
    if _ops is None:
        namespace = torch.ops._mamba_ssm_cuda_3069a41
        if not hasattr(namespace, "causal_conv1d_fwd"):  # a process that also runs transformers has it already
            torch.ops.load_library(str(LIBRARY))
        _ops = namespace
    return _ops


def causal_conv1d(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """silu of the causal convolution of x [batch, channels, tokens] (channels or tokens contiguous) with weight
    [channels, kernel], with zeros before the first token. The output has the layout of x."""
    if x.stride(2) != 1 and x.stride(1) != 1:
        x = x.contiguous()
    out = torch.empty_like(x)
    ops().causal_conv1d_fwd(x, weight, None, None, None, out, final_states_out=None, silu_activation=True)
    return out


def causal_conv1d_step(x: torch.Tensor, state: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """silu of the causal convolution of the tokens x [batch, channels, tokens] after the last tokens in `state`
    [batch, channels, kernel], which it shifts in place to end with x."""
    out = torch.empty_like(x)
    ops().causal_conv1d_update(x, state, weight, None, out, silu_activation=True, cache_seqlens=None,
                               conv_state_indices=None)
    return out


__all__ = ["causal_conv1d", "causal_conv1d_step", "chunk_gated_delta_rule", "fused_recurrent_gated_delta_rule",
           "rms_norm_gated"]
