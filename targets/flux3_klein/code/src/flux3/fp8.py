"""Rowwise FP8 linears: E4M3 weights with a per-row fp32 scale, activations quantized per row."""

import math

import torch
import torch.cuda.jiterator
import torch.nn.functional as F
from torch import Tensor, nn

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
SCALE_SUFFIX = ".weight_scale"
GEMM_ALIGNMENT = 256  # N and K of the GEMM padded to this
ROW_ALIGNMENT = 128  # activation rows padded to this


def _ceil(value: int, alignment: int) -> int:
    return (value + alignment - 1) // alignment * alignment


# The division and the clamp of quantize_rows in one kernel; both inputs must be fp32.
_DIV_CLAMP = """template <typename T> T div_clamp(T x, T s) {
    T q = x / s;
    return q < T(-448.0) ? T(-448.0) : (q > T(448.0) ? T(448.0) : q);
}"""
_div_clamp = torch.cuda.jiterator._create_jit_fn(_DIV_CLAMP)


# The same after rounding x to bf16 as an fp32-to-bf16 cast does (nearest even), so an fp32 input needs no cast passes.
_ROUND_DIV_CLAMP = """template <typename T> T round_div_clamp(T x, T s) {
    unsigned int u = __float_as_uint(x);
    u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
    T q = (x != x ? x : T(__uint_as_float(u))) / s;
    return q < T(-448.0) ? T(-448.0) : (q > T(448.0) ? T(448.0) : q);
}"""
_round_div_clamp = torch.cuda.jiterator._create_jit_fn(_ROUND_DIV_CLAMP)


def quantize_rows(value: Tensor, round_bf16: bool = False) -> tuple[Tensor, Tensor]:
    """round_bf16: value is fp32 and is quantized as its bf16 cast would be."""
    rows = value.reshape(-1, value.shape[-1]).float()
    if rows.is_cuda and rows.numel() > 0:
        peak = torch.linalg.vector_norm(rows, ord=float("inf"), dim=1)  # abs and amax in one pass
        if round_bf16:  # the cast is monotonic and symmetric: the peak of the cast rows is the cast of the peak
            peak = peak.to(torch.bfloat16).float()
        scale = (peak / FP8_MAX).clamp(min=1e-12)
        quantized = (_round_div_clamp if round_bf16 else _div_clamp)(rows, scale[:, None]).to(FP8)
    else:
        if round_bf16:
            rows = rows.to(torch.bfloat16).float()
        scale = (rows.abs().amax(dim=1) / FP8_MAX).clamp(min=1e-12)
        quantized = (rows / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return quantized.reshape_as(value), scale


class FP8Linear(nn.Module):
    def __init__(self, in_features: int, out_features: int, device=None):
        super().__init__()
        self.in_features, self.out_features = in_features, out_features
        self.register_buffer("weight", torch.empty(out_features, in_features, dtype=FP8, device=device))
        self.register_buffer("weight_scale", torch.empty(out_features, dtype=torch.float32, device=device))

    def quantize_input(self, x: Tensor) -> tuple[Tensor, Tensor]:
        """Padded, row-quantized activations and their (M, 1) scales; the same for every linear of this in_features."""
        rows = math.prod(x.shape[:-1])
        fp32 = x.dtype == torch.float32  # quantized from fp32 with the bf16 rounding inside the kernel
        flat = (x if fp32 else x.to(torch.bfloat16)).reshape(rows, self.in_features)
        k, m = _ceil(self.in_features, GEMM_ALIGNMENT), _ceil(rows, ROW_ALIGNMENT)
        if (m, k) != (rows, self.in_features):
            flat = F.pad(flat, (0, k - self.in_features, 0, m - rows))
        q, q_scale = quantize_rows(flat.contiguous(), fp32)
        return q, q_scale[:, None].contiguous()

    def forward(self, x: Tensor, quantized: tuple[Tensor, Tensor] | None = None) -> Tensor:
        """quantized: quantize_input(x) of a linear with the same in_features, to share it between linears."""
        leading = tuple(x.shape[:-1])
        rows = math.prod(leading)
        if rows == 0:
            return x.new_zeros(*leading, self.out_features, dtype=torch.bfloat16)
        n, k = _ceil(self.out_features, GEMM_ALIGNMENT), _ceil(self.in_features, GEMM_ALIGNMENT)
        weight, scale = self.weight, self.weight_scale
        if (n, k) != (self.out_features, self.in_features):
            weight = F.pad(weight.view(torch.uint8), (0, k - self.in_features, 0, n - self.out_features)).view(FP8)
            scale = F.pad(scale, (0, n - self.out_features), value=1.0)
        q, q_scale = quantized if quantized is not None else self.quantize_input(x)
        out = torch._scaled_mm(q, weight.T, q_scale, scale[None, :].contiguous(),
                               out_dtype=torch.bfloat16, use_fast_accum=True)
        return out[:rows, : self.out_features].reshape(*leading, self.out_features)
