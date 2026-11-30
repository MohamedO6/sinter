"""Rowwise FP8 linears: E4M3 weights with a per-row fp32 scale, activations quantized per row."""

import math

import torch
import torch.cuda.jiterator
import torch.nn.functional as F
from torch import Tensor, nn

try:
    import triton
    import triton.language as tl
except Exception:  # no Triton: quantize_rows keeps its two-pass path
    triton = None

FP8 = torch.float8_e4m3fn
FP8_MAX = 448.0
SCALE_SUFFIX = ".weight_scale"
GEMM_ALIGNMENT = 256  # N and K of the GEMM padded to this
ROW_ALIGNMENT = 128  # activation rows padded to this
HEADS_WARPS = 4  # the warps of a row of the Triton head quantizer (under CUDA_ROWS rows)
CUDA_ROWS = 1024  # from this many rows the CUDA kernels of quant_cuda replace the Triton quantizers (slower below)

try:
    from . import quant_cuda as _quant_cuda
    _cuda = _quant_cuda.get() if triton is not None and torch.cuda.is_available() else None
except Exception:  # no compiler: the Triton kernels
    _cuda = None
_cuda_ok: dict[str, bool] = {}  # kernel -> it gave the bits of the Triton kernel, on its first input and on probe rows


def _cuda_ready(name: str, rows: int, *tensors: Tensor) -> bool:
    """Whether the CUDA kernel `name` runs for this many rows: its first call, outside a graph capture, compares it
    with the Triton kernel. The tensors are read with 16-byte loads."""
    known = _cuda_ok.get(name)
    return (_cuda is not None and rows >= CUDA_ROWS and known is not False
            and (known is True or not torch.cuda.is_current_stream_capturing())
            and all(t.data_ptr() % 16 == 0 for t in tensors))


def _cuda_same(name: str, pairs: list) -> bool:
    """Records whether the CUDA kernel `name` gave the bytes and scales of the Triton kernel in every (got, want)."""
    differ = sum(int((a.contiguous().view(torch.uint8) != b.contiguous().view(torch.uint8)).sum())
                 for got, want in pairs for a, b in zip(got, want))
    _cuda_ok[name] = differ == 0
    if differ:
        print(f"CUDA {name} quantizer disabled: {differ} bytes differ from the Triton kernel", flush=True)
    return differ == 0


def _probe_rows(m: int, k: int, device) -> Tensor:
    """bf16 rows that span the magnitudes of the E4M3 range, with zero rows and sparse rows."""
    generator = torch.Generator(device=device).manual_seed(k)
    rand = lambda *shape: torch.rand(*shape, device=device, generator=generator)
    probe = torch.randn(m, k, device=device, generator=generator)
    probe = probe * torch.pow(10.0, 8.0 * rand(m, 1) - 4.0) * torch.pow(2.0, -24.0 * rand(m, k) * (rand(m, k) < 0.5))
    probe[5::64] = 0.0
    probe[9::64, ::3] = 0.0
    return probe.to(torch.bfloat16).contiguous()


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


# round_div_clamp and the fp32-to-E4M3 cast (c10 fp8e4m3fn_from_fp32_value: nearest even, NaN above 480) for four
# adjacent elements in one kernel: the inputs are the fp32 bits as int32 (the scale too), the int32 result holds the
# four E4M3 bytes in memory order. The quotient is then never written out in fp32.
_QUANTIZE4 = """template <typename T> T quantize4(T a, T b, T c, T d, T s) {
    unsigned int in[4] = {(unsigned int)a, (unsigned int)b, (unsigned int)c, (unsigned int)d};
    float scale = __uint_as_float((unsigned int)s);
    unsigned int out = 0u;
    for (int i = 0; i < 4; ++i) {
        unsigned int u = in[i];
        float x = __uint_as_float(u);
        u = (u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u;
        float q = (x != x ? x : __uint_as_float(u)) / scale;
        q = q < -448.0f ? -448.0f : (q > 448.0f ? 448.0f : q);
        unsigned int f = __float_as_uint(q);
        unsigned int sign = f & 0x80000000u;
        f ^= sign;
        unsigned int e;
        if (f >= (1087u << 20)) {
            e = 0x7Fu;
        } else if (f < (121u << 23)) {
            e = (__float_as_uint(__fadd_rn(__uint_as_float(f), 16384.0f)) - (141u << 23)) & 0xFFu;
        } else {
            unsigned int odd = (f >> 20) & 1u;
            f += 0xC4000000u + 0x7FFFFu;
            f += odd;
            e = (f >> 20) & 0xFFu;
        }
        out |= (e | (sign >> 24)) << (8 * i);
    }
    return (T)out;
}"""
_quantize4 = torch.cuda.jiterator._create_jit_fn(_QUANTIZE4)


if triton is not None:
    # x / scale rounded to nearest even as the IEEE division does, then the E4M3 byte. The reciprocal is the correctly
    # rounded 1 / scale, computed once per row (rcp); then q = x * rcp and one fused residual correction give the
    # correctly rounded quotient (Markstein), in three instructions instead of the division sequence. x is rounded to
    # bf16 first. The conversion is cvt.rn.satfinite.e4m3x2.f32 (nearest even; the clamp to +-448 is done before it).
    @triton.jit
    def _encode_e4m3(x, scale, rcp):
        xb = x.to(tl.bfloat16).to(tl.float32)
        q0 = xb * rcp
        q = tl.fma(tl.fma(-q0, scale, xb), rcp, q0)
        q = tl.minimum(tl.maximum(q, -448.0), 448.0)
        return q.to(tl.float8e4nv).to(tl.uint8, bitcast=True)


if triton is not None:
    # The whole of quantize_rows for fp32 rows that stand for bf16 values, one program per row: the peak of the row,
    # its scale (bf16 rounding, the multiplication by fp32(1 / 448) that aten::div does for a scalar divisor, the
    # 1e-12 floor) and the E4M3 bytes of quantize4. The row is read from memory once and no reduction, cast or
    # scale kernel runs beside it. No step here is a product followed by a sum, so nothing can contract into an FMA.
    @triton.jit
    def _quantize_rows_kernel(x_ptr, q_ptr, scale_ptr, K: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        offsets = row * K + tl.arange(0, BLOCK)
        peak = tl.zeros((BLOCK,), dtype=tl.float32)
        for i in range(0, K, BLOCK):
            peak = tl.maximum(peak, tl.abs(tl.load(x_ptr + offsets + i).to(tl.float32)))
        p = tl.max(peak, axis=0).to(tl.uint32, bitcast=True)
        p = ((p + 0x7FFF + ((p >> 16) & 1)) >> 16) << 16
        scale = tl.maximum(p.to(tl.float32, bitcast=True) * 0.002232142857142857, 1e-12)
        tl.store(scale_ptr + row, scale)
        rcp = tl.div_rn(scale * 0.0 + 1.0, scale)
        for i in range(0, K, BLOCK):
            tl.store(q_ptr + offsets + i, _encode_e4m3(tl.load(x_ptr + offsets + i).to(tl.float32), scale, rcp))


if triton is not None:
    # One step of the combine of two Welford partials (cuWelfordCombine of aten's vectorized layer norm) for partials of
    # C values each: the weights nA and nB are exactly 0.5 for every count met here, and the sum is not contracted.
    @triton.jit
    def _welford_combine(m1, s1, m2, s2, C: tl.constexpr):
        d = m1 - m2
        return 0.5 * m2 + 0.5 * m1, (s2 + s1) + ((d * d) * C) * 0.5

    # [4, N] lane partials -> [4, N / 2], lane l combined with lane l + N / 2 as the shuffle-down of the warp does.
    @triton.jit
    def _welford_halve(m, s, C: tl.constexpr, N: tl.constexpr):
        if N == 2:
            m_lo, m_hi = tl.split(m)
            s_lo, s_hi = tl.split(s)
        else:
            m_lo, m_hi = tl.split(tl.permute(tl.reshape(m, [4, 2, N // 2]), (0, 2, 1)))
            s_lo, s_hi = tl.split(tl.permute(tl.reshape(s, [4, 2, N // 2]), (0, 2, 1)))
        return _welford_combine(m_lo, s_lo, m_hi, s_hi, C)

    # layer_norm (no affine, eps) of a bf16 row, the modulation (1 + scale) * normed + shift and the row quantization of
    # _quantize_rows_kernel in one program per row. The mean and the variance are made as aten's vectorized layer-norm
    # kernel for fp32 does with its 128 threads: each thread runs Welford over its 4-element vectors (thread t takes
    # vectors t, t + 128, ...), the 32 lanes of a warp combine at offsets 16, 8, 4, 2, 1, then the 4 warps at 2 and 1.
    @triton.jit
    def _layernorm_quantize_kernel(x_ptr, shift_ptr, scale_ptr, q_ptr, qs_ptr, shift_stride, scale_stride, eps, b1, b2, b3,
                                   K: tl.constexpr, J: tl.constexpr, P: tl.constexpr, COMPACT: tl.constexpr):
        row = tl.program_id(0)
        if COMPACT:  # one modulation row per segment of rows: [0, b1), [b1, b2), [b2, b3), [b3, ...)
            mrow = (row >= b1).to(tl.int32) + (row >= b2).to(tl.int32) + (row >= b3).to(tl.int32)
        else:
            mrow = row
        xb = x_ptr + row * K
        t = tl.arange(0, 128)
        one = tl.full([128], 1.0, tl.float32)
        mean = tl.zeros([128], dtype=tl.float32)
        m2 = tl.zeros([128], dtype=tl.float32)
        for j in tl.static_range(J):
            for ii in tl.static_range(4):
                val = tl.load(xb + (j * 128 + t) * 4 + ii).to(tl.float32)
                inv = tl.div_rn(one, tl.full([128], (4 * j + ii + 1) * 1.0, tl.float32))
                delta = val - mean
                new_mean = tl.fma(delta, inv, mean)
                m2 = tl.fma(delta, val - new_mean, m2)
                mean = new_mean
        m, s = tl.reshape(mean, [4, 32]), tl.reshape(m2, [4, 32])
        m, s = _welford_halve(m, s, 4.0 * J, 32)
        m, s = _welford_halve(m, s, 8.0 * J, 16)
        m, s = _welford_halve(m, s, 16.0 * J, 8)
        m, s = _welford_halve(m, s, 32.0 * J, 4)
        m, s = _welford_halve(m, s, 64.0 * J, 2)
        m_lo, m_hi = tl.split(tl.permute(tl.reshape(m, [2, 2]), (1, 0)))
        s_lo, s_hi = tl.split(tl.permute(tl.reshape(s, [2, 2]), (1, 0)))
        m, s = _welford_combine(m_lo, s_lo, m_hi, s_hi, 128.0 * J)
        i2 = tl.arange(0, 2)
        m0, m1 = tl.sum(tl.where(i2 == 0, m, 0.0), axis=0), tl.sum(tl.where(i2 == 1, m, 0.0), axis=0)
        s0, s1 = tl.sum(tl.where(i2 == 0, s, 0.0), axis=0), tl.sum(tl.where(i2 == 1, s, 0.0), axis=0)
        mu, sigma2 = _welford_combine(m0, s0, m1, s1, 256.0 * J)
        rstd = tl.rsqrt(tl.div_rn(sigma2, sigma2 * 0.0 + K) + eps)
        f = tl.arange(0, P)
        mask = f < K
        x = tl.load(xb + f, mask=mask, other=0.0).to(tl.float32)
        y = rstd * (x - mu)
        a = (1.0 + tl.load(scale_ptr + mrow * scale_stride + f, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        z = a * y + tl.load(shift_ptr + mrow * shift_stride + f, mask=mask, other=0.0).to(tl.float32)
        p = tl.max(tl.where(mask, tl.abs(z), 0.0), axis=0).to(tl.uint32, bitcast=True)
        p = ((p + 0x7FFF + ((p >> 16) & 1)) >> 16) << 16
        scale = tl.maximum(p.to(tl.float32, bitcast=True) * 0.002232142857142857, 1e-12)
        tl.store(qs_ptr + row, scale)
        rcp = tl.div_rn(scale * 0.0 + 1.0, scale)
        tl.store(q_ptr + row * K + f, _encode_e4m3(z, scale, rcp), mask=mask)


def _layernorm_quantize_triton(x: Tensor, shift: Tensor, scale: Tensor, eps: float,
                               segments: tuple[int, int, int] | None) -> tuple[Tensor, Tensor]:
    m, k = x.shape
    quantized = torch.empty((m, k), dtype=torch.uint8, device=x.device)
    row_scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    b = segments or (0, 0, 0)  # shift and scale then hold one row per segment, starting at these rows
    _layernorm_quantize_kernel[(m,)](x, shift, scale, quantized, row_scale, shift.stride(0), scale.stride(0), eps, *b,
                                     K=k, J=k // 512, P=triton.next_power_of_2(k), COMPACT=segments is not None,
                                     num_warps=4, enable_fp_fusion=False)
    return quantized.view(FP8), row_scale


def _layernorm_quantize_cuda(x: Tensor, shift: Tensor, gain: Tensor, eps: float,
                             segments: tuple[int, int, int]) -> tuple[Tensor, Tensor]:
    m, k = x.shape
    quantized = torch.empty((m, k), dtype=torch.uint8, device=x.device)
    row_scale = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    _cuda.ln_quantize(x, shift, gain, quantized, row_scale, shift.stride(0), gain.stride(0), eps, *segments)
    return quantized.view(FP8), row_scale


def layernorm_quantize(x: Tensor, shift: Tensor, scale: Tensor, eps: float = 1e-6,
                       segments: tuple[int, int, int] | None = None, gain: Tensor | None = None) -> tuple[Tensor, Tensor]:
    """x (M, K) bf16 contiguous; shift and scale (M, K) bf16 with unit column stride. The E4M3 rows and (M, 1) scales of
    (1 + scale) * layer_norm(x.float()) + shift.float(), the activations the four projections of a block quantize.
    With segments, shift and scale hold one row per segment of rows, and gain, when given, is the bf16 1 + scale."""
    m, k = x.shape
    if (gain is not None and segments is not None and k == 3072 and shift.stride(0) % 8 == 0 and gain.stride(0) % 8 == 0
            and gain.stride(1) == 1 and _cuda_ready("layernorm", m, x, shift, gain)):
        out = _layernorm_quantize_cuda(x, shift, gain, eps, segments)
        if "layernorm" in _cuda_ok:
            return out
        probe = _probe_rows(m, k, x.device)
        if _cuda_same("layernorm", [(out, _layernorm_quantize_triton(x, shift, scale, eps, segments)),
                                    (_layernorm_quantize_cuda(probe, shift, gain, eps, segments),
                                     _layernorm_quantize_triton(probe, shift, scale, eps, segments))]):
            return out
    return _layernorm_quantize_triton(x, shift, scale, eps, segments)


if triton is not None:
    # quantize_rows of the attention output, read straight from the bf16 (1, H, L, D) result of the attention: the
    # same arithmetic as _quantize_rows_kernel on a row of H*D values, with the rows from `valid` on read as zeros.
    @triton.jit
    def _quantize_heads_kernel(c_ptr, q_ptr, scale_ptr, valid, sh, sl, sd,
                               H: tl.constexpr, HP: tl.constexpr, D: tl.constexpr):
        row = tl.program_id(0)
        hh = tl.arange(0, HP)[:, None]
        dd = tl.arange(0, D)[None, :]
        mask = (hh < H) & (row < valid)
        x = tl.load(c_ptr + hh * sh + row * sl + dd * sd, mask=mask, other=0.0).to(tl.float32)
        p = tl.max(tl.max(tl.abs(x), axis=1), axis=0).to(tl.uint32, bitcast=True)
        p = ((p + 0x7FFF + ((p >> 16) & 1)) >> 16) << 16
        scale = tl.maximum(p.to(tl.float32, bitcast=True) * 0.002232142857142857, 1e-12)
        tl.store(scale_ptr + row, scale)
        rcp = tl.div_rn(scale * 0.0 + 1.0, scale)
        tl.store(q_ptr + row * (H * D) + hh * D + dd, _encode_e4m3(x, scale, rcp), mask=hh < H)


def _quantize_heads_triton(chunk: Tensor, length: int) -> tuple[Tensor, Tensor]:
    _, h, valid, d = chunk.shape
    quantized = torch.empty((length, h * d), dtype=torch.uint8, device=chunk.device)
    scale = torch.empty((length, 1), dtype=torch.float32, device=chunk.device)
    _quantize_heads_kernel[(length,)](chunk, quantized, scale, valid, chunk.stride(1), chunk.stride(2), chunk.stride(3),
                                      H=h, HP=triton.next_power_of_2(h), D=d, num_warps=HEADS_WARPS, enable_fp_fusion=False)
    return quantized.view(FP8), scale


def _quantize_heads_cuda(chunk: Tensor, length: int) -> tuple[Tensor, Tensor]:
    _, h, valid, d = chunk.shape
    quantized = torch.empty((length, h * d), dtype=torch.uint8, device=chunk.device)
    scale = torch.empty((length, 1), dtype=torch.float32, device=chunk.device)
    _cuda.quantize_heads(chunk, quantized, scale, valid, chunk.stride(1), chunk.stride(2))
    return quantized.view(FP8), scale


def quantize_heads(chunk: Tensor, length: int) -> tuple[Tensor, Tensor]:
    """chunk: bf16 (1, H, valid, D). The (length, H*D) E4M3 rows and (length, 1) scales of the attention output laid
    out as rows of H*D values and padded with zero rows to length."""
    _, h, valid, d = chunk.shape
    if ((h, d) == (24, 128) and chunk.dtype == torch.bfloat16 and chunk.stride(3) == 1 and chunk.stride(1) % 8 == 0
            and chunk.stride(2) % 8 == 0 and _cuda_ready("heads", length, chunk)):
        out = _quantize_heads_cuda(chunk, length)
        if "heads" in _cuda_ok:
            return out
        probe = _probe_rows(valid, h * d, chunk.device).view(valid, h, d).transpose(0, 1).contiguous()[None]
        if _cuda_same("heads", [(out, _quantize_heads_triton(chunk, length)),
                                (_quantize_heads_cuda(probe, length), _quantize_heads_triton(probe, length))]):
            return out
    return _quantize_heads_triton(chunk, length)


def _quantize_rows_triton(rows: Tensor) -> tuple[Tensor, Tensor]:
    m, k = rows.shape
    quantized = torch.empty((m, k), dtype=torch.uint8, device=rows.device)
    scale = torch.empty(m, dtype=torch.float32, device=rows.device)
    # rows may be bf16: the kernel widens each load to fp32 (exact)
    _quantize_rows_kernel[(m,)](rows, quantized, scale, K=k, BLOCK=1024 if k % 1024 == 0 else 256,
                                num_warps=4, enable_fp_fusion=False)
    return quantized.view(FP8), scale


def _quantize_rows_cuda(rows: Tensor) -> tuple[Tensor, Tensor]:
    m, k = rows.shape
    quantized = torch.empty((m, k), dtype=torch.uint8, device=rows.device)
    scale = torch.empty(m, dtype=torch.float32, device=rows.device)
    _cuda.quantize_rows(rows, quantized, scale)
    return quantized.view(FP8), scale


def _quantize_rows_fused(rows: Tensor) -> tuple[Tensor, Tensor]:
    m, k = rows.shape
    if k == 9216 and rows.dtype == torch.bfloat16 and rows.is_contiguous() and _cuda_ready("rows", m, rows):
        out = _quantize_rows_cuda(rows)
        if "rows" in _cuda_ok:
            return out
        probe = _probe_rows(m, k, rows.device)
        if _cuda_same("rows", [(out, _quantize_rows_triton(rows)), (_quantize_rows_cuda(probe), _quantize_rows_triton(probe))]):
            return out
    return _quantize_rows_triton(rows)


_fused_checked: dict[int, bool] = {}  # row width -> the Triton kernel gave the bytes and scales of the two-pass path


def _fused_matches(rows: Tensor) -> bool:
    """Whether rows of this width go to the Triton kernel: decided once per width, outside a graph capture, by
    comparing it with the two-pass path on these rows and on rows that span the E4M3 range."""
    k = rows.shape[1]
    known = _fused_checked.get(k)
    if known is not None:
        return known
    if triton is None or k % 256 != 0 or torch.cuda.is_current_stream_capturing():
        return False
    try:
        generator = torch.Generator(device=rows.device).manual_seed(k)
        rand = lambda *shape: torch.rand(*shape, device=rows.device, generator=generator)
        probe = torch.randn(512, k, device=rows.device, generator=generator)
        probe = probe * torch.pow(10.0, 8.0 * rand(512, 1) - 4.0) * torch.pow(2.0, -24.0 * rand(512, k) * (rand(512, k) < 0.5))
        probe[::7] = probe[::7].to(torch.bfloat16).float()
        probe[5::64] = 0.0
        probe[9::64, ::3] = 0.0
        ok = True
        for case in (rows, probe.contiguous()):
            want_q, want_scale = quantize_rows(case, True, fused=False)
            got_q, got_scale = _quantize_rows_fused(case)
            bytes_differ = int((want_q.view(torch.uint8) != got_q.view(torch.uint8)).sum())
            scales_differ = int((want_scale.view(torch.int32) != got_scale.view(torch.int32)).sum())
            if bytes_differ or scales_differ:
                raise RuntimeError(f"width {k}: {bytes_differ} of {case.numel()} bytes and {scales_differ} of "
                                   f"{case.shape[0]} scales differ from the two-pass path")
    except Exception as error:  # this width keeps the two-pass path
        ok = False
        print(f"Triton row quantization disabled: {error!r}", flush=True)
    _fused_checked[k] = ok
    return ok


def quantize_rows(value: Tensor, round_bf16: bool = False, fused: bool = True) -> tuple[Tensor, Tensor]:
    """round_bf16: value is fp32 and is quantized as its bf16 cast would be."""
    rows = value.reshape(-1, value.shape[-1]).float()
    if fused and round_bf16 and rows.is_cuda and rows.numel() > 0 and rows.is_contiguous() and _fused_matches(rows):
        quantized, scale = _quantize_rows_fused(rows)
        return quantized.reshape_as(value), scale
    if rows.is_cuda and rows.numel() > 0:
        peak = torch.linalg.vector_norm(rows, ord=float("inf"), dim=1)  # abs and amax in one pass
        if round_bf16:  # the cast is monotonic and symmetric: the peak of the cast rows is the cast of the peak
            peak = peak.to(torch.bfloat16).float()
        scale = (peak / FP8_MAX).clamp(min=1e-12)
        if round_bf16 and rows.shape[1] % 4 == 0 and rows.is_contiguous():
            bits = rows.view(torch.int32).view(rows.shape[0], -1, 4)
            packed = _quantize4(bits[..., 0], bits[..., 1], bits[..., 2], bits[..., 3], scale.view(torch.int32)[:, None])
            quantized = packed.contiguous().view(torch.uint8).view(FP8)
        else:
            quantized = (_round_div_clamp if round_bf16 else _div_clamp)(rows, scale[:, None]).to(FP8)
    else:
        if round_bf16:
            rows = rows.to(torch.bfloat16).float()
        scale = (rows.abs().amax(dim=1) / FP8_MAX).clamp(min=1e-12)
        quantized = (rows / scale[:, None]).clamp(-FP8_MAX, FP8_MAX).to(FP8)
    return quantized.reshape_as(value), scale


_unit: dict = {}


def _unit_scale(device) -> Tensor:
    t = _unit.get(device)
    if t is None:
        t = _unit[device] = torch.ones((), dtype=torch.float32, device=device)
    return t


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
        flat = flat.contiguous()
        if (not fp32 and flat.is_cuda and flat.numel() > 0 and k % 256 == 0 and (known := _fused_checked.get(k)) is not False
                and (known or _fused_matches(flat.float()))):  # bf16 rows read by the Triton kernel, no fp32 copy
            q, q_scale = _quantize_rows_fused(flat)
            return q.reshape(flat.shape), q_scale[:, None].contiguous()
        q, q_scale = quantize_rows(flat, fp32)
        return q, q_scale[:, None].contiguous()

    def forward_raw(self, q: Tensor) -> Tensor:
        """The bf16 product of the quantized rows q and the weight with tensor-wise unit scales (the row and column
        scales are applied by the consumer). Needs N and K aligned and q with aligned rows."""
        one = _unit_scale(q.device)
        return torch._scaled_mm(q, self.weight.T, one, one, out_dtype=torch.bfloat16, use_fast_accum=True)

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
