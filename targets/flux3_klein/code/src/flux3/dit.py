""" Image DiT: per-mode blocks, then shared single-stream blocks."""

import math
from dataclasses import dataclass

import torch
import torch.cuda.jiterator
import torch.nn.functional as F
from torch import Tensor, nn
from torch.nn.attention import SDPBackend, sdpa_kernel

from flux3 import fp8 as _fp8
from flux3.fp8 import FP8Linear, ROW_ALIGNMENT
from flux3.fp8 import triton as _triton

if _triton is not None:
    from flux3.fp8 import layernorm_quantize, quantize_heads
else:
    layernorm_quantize = quantize_heads = None
try:  # FlashAttention 4, for the attention of FA4_TOKENS tokens or more (see _attention)
    from flash_attn.cute import interface as _fa4
except Exception:
    _fa4 = None

MODES = ("image", "image_cond", "text")  # sorted; the order tokens take inside a sample
IN_CHANNELS = {"image": 128, "image_cond": 128, "text": 20480}
HIDDEN = 3072
HEADS = 24
DEPTH = 5
DEPTH_SINGLE = 28
AXES_DIM = (32, 32, 32, 32)
MLP_RATIO = 3.0
THETA = 10000


@dataclass
class Packed:
    """Mode-major token pack. mode_indices[m][s] = (start, end) of sample s in data[m]."""

    data: dict[str, Tensor]
    ids: dict[str, Tensor]
    timesteps: dict[str, Tensor]
    mode_indices: dict[str, list[tuple[int, int]]]

    @property
    def num_samples(self) -> int:
        return len(self.mode_indices["image"])


def timestep_embedding(t: Tensor, dim: int = 256, max_period: int = 10000) -> Tensor:
    t = 1000.0 * t
    half = dim // 2
    freqs = torch.exp(-math.log(max_period) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1).to(t)


def rope(pos: Tensor, dim: int, theta: int) -> Tensor:
    scale = torch.arange(0, dim, 2, dtype=torch.float64, device=pos.device) / dim
    out = torch.einsum("...n,d->...nd", pos, 1.0 / (theta**scale))
    out = torch.stack([torch.cos(out), -torch.sin(out), torch.sin(out), torch.cos(out)], dim=-1)
    return out.reshape(*out.shape[:-1], 2, 2).float()


def rope_embed(ids: Tensor) -> Tensor:
    """ids (B, L, 4) -> rotation matrices (B, 1, L, head_dim // 2, 2, 2)."""
    with torch.autocast(device_type=ids.device.type, enabled=False):
        emb = torch.cat([rope(ids[..., i], AXES_DIM[i], THETA) for i in range(len(AXES_DIM))], dim=-3)
    return emb.unsqueeze(1)


# Fused fp32 kernels. __fmul_rn and __fadd_rn are never contracted into an FMA, so each product and sum rounds as the
# separate aten::mul and aten::add kernels do. Every input must be fp32: a kernel that casts its inputs is slower.
_NORM_ROTATE = """template <typename T> T norm_rotate(T f0, T f1, T x0, T x1, T r, T s0, T s1) {
    return __fadd_rn(__fmul_rn(f0, __fmul_rn(__fmul_rn(x0, r), s0)), __fmul_rn(f1, __fmul_rn(__fmul_rn(x1, r), s1)));
}"""
_SCALE_SHIFT = "template <typename T> T scale_shift(T a, T x, T b) { return __fadd_rn(__fmul_rn(a, x), b); }"
# Chains of bf16 ops as one kernel on the bit patterns (int16 or int32 views, so no input is cast). Each step is done
# in fp32 and rounded to bf16 (nearest even), as the bf16 kernels of aten::silu, aten::mul and aten::add do.
# silu(gate_in) * up for one (gate_in, up) bf16 pair packed in an int32; returns the fp32 bits of the bf16 product.
_SILU_MUL_PAIR = """template <typename T> T silu_mul_pair(T w) {
    unsigned int v = (unsigned int)w;
    float x = __uint_as_float(v << 16);
    float y = __uint_as_float(v & 0xFFFF0000u);
    float s = x / (1.0f + expf(-x));
    unsigned int u = __float_as_uint(s);
    s = s != s ? __uint_as_float(0x7FC00000u) : __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
    float p = __fmul_rn(s, y);
    u = __float_as_uint(p);
    return (T)(p != p ? 0x7FC00000u : ((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u));
}"""
# x + gate * (a + b) on bf16 bit patterns held in int16.
_GATED_RESIDUAL = """template <typename T> T gated_residual(T x, T g, T a, T b) {
    float fx = __uint_as_float((unsigned int)(unsigned short)x << 16);
    float fg = __uint_as_float((unsigned int)(unsigned short)g << 16);
    float fa = __uint_as_float((unsigned int)(unsigned short)a << 16);
    float fb = __uint_as_float((unsigned int)(unsigned short)b << 16);
    float s = __fadd_rn(fa, fb);
    unsigned int u = __float_as_uint(s);
    s = s != s ? __uint_as_float(0x7FC00000u) : __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
    float m = __fmul_rn(fg, s);
    u = __float_as_uint(m);
    m = m != m ? __uint_as_float(0x7FC00000u) : __uint_as_float((u + 0x7FFFu + ((u >> 16) & 1u)) & 0xFFFF0000u);
    float r = __fadd_rn(fx, m);
    u = __float_as_uint(r);
    return (T)(unsigned short)(r != r ? 0x7FC0u : ((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16));
}"""
# norm_rotate for one (x0, x1) bf16 pair packed in an int32, the fp32 inputs as their int32 bits; returns the rotated
# pair rounded to bf16 and packed the same way. x is then never widened and the result never written in fp32.
_NORM_ROTATE_PAIR = """template <typename T> T norm_rotate_pair(T w, T r, T s0, T s1, T f00, T f01, T f10, T f11) {
    unsigned int v = (unsigned int)w;
    float fr = __uint_as_float((unsigned int)r);
    float a = __fmul_rn(__fmul_rn(__uint_as_float(v << 16), fr), __uint_as_float((unsigned int)s0));
    float b = __fmul_rn(__fmul_rn(__uint_as_float(v & 0xFFFF0000u), fr), __uint_as_float((unsigned int)s1));
    float o0 = __fadd_rn(__fmul_rn(__uint_as_float((unsigned int)f00), a), __fmul_rn(__uint_as_float((unsigned int)f01), b));
    float o1 = __fadd_rn(__fmul_rn(__uint_as_float((unsigned int)f10), a), __fmul_rn(__uint_as_float((unsigned int)f11), b));
    unsigned int u0 = __float_as_uint(o0), u1 = __float_as_uint(o1);
    u0 = o0 != o0 ? 0x7FC0u : ((u0 + 0x7FFFu + ((u0 >> 16) & 1u)) >> 16);
    u1 = o1 != o1 ? 0x7FC00000u : ((u1 + 0x7FFFu + ((u1 >> 16) & 1u)) & 0xFFFF0000u);
    return (T)(u0 | u1);
}"""
# mean(x^2) + 1e-6 over a row of 128 bf16 values, from the bit patterns and with the fp32 sums in the order of the
# aten::mean reduce kernel (Reduce.cuh, 128 contiguous fp32 inputs: 32 lanes each sum 4 adjacent squares in sequence,
# then lanes are combined at offsets 16, 8, 4, 2, 1), so x is never widened and its squares never written.
# Each int64 is one lane; input g holds lanes 4g + j and the result is the partial sum of lanes j, j + 4, ..., j + 28.
_SQUARE_SUM_LANES = """template <typename T> T square_sum_lanes(T w0, T w1, T w2, T w3, T w4, T w5, T w6, T w7) {
    unsigned long long in[8] = {(unsigned long long)w0, (unsigned long long)w1, (unsigned long long)w2,
                                (unsigned long long)w3, (unsigned long long)w4, (unsigned long long)w5,
                                (unsigned long long)w6, (unsigned long long)w7};
    float v[8];
    for (int g = 0; g < 8; ++g) {
        unsigned int lo = (unsigned int)in[g], hi = (unsigned int)(in[g] >> 32);
        float a = __uint_as_float(lo << 16), b = __uint_as_float(lo & 0xFFFF0000u);
        float c = __uint_as_float(hi << 16), d = __uint_as_float(hi & 0xFFFF0000u);
        v[g] = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(a, a), __fmul_rn(b, b)), __fmul_rn(c, c)), __fmul_rn(d, d));
    }
    float y = __fadd_rn(__fadd_rn(__fadd_rn(v[0], v[4]), __fadd_rn(v[2], v[6])),
                        __fadd_rn(__fadd_rn(v[1], v[5]), __fadd_rn(v[3], v[7])));
    return (T)__float_as_uint(y);
}"""
# The last two lane offsets, the division by 128 and the eps; returns the fp32 bits in the low half of the int64.
_MEAN_EPS_LANES = """template <typename T> T mean_eps_lanes(T y0, T y1, T y2, T y3) {
    float f0 = __uint_as_float((unsigned int)y0), f1 = __uint_as_float((unsigned int)y1);
    float f2 = __uint_as_float((unsigned int)y2), f3 = __uint_as_float((unsigned int)y3);
    float m = __fmul_rn(__fadd_rn(__fadd_rn(f0, f2), __fadd_rn(f1, f3)), 0.0078125f);
    return (T)__float_as_uint(__fadd_rn(m, 1e-6f));
}"""
_norm_rotate = torch.cuda.jiterator._create_jit_fn(_NORM_ROTATE)
_square_sum_lanes = torch.cuda.jiterator._create_jit_fn(_SQUARE_SUM_LANES)
_mean_eps_lanes = torch.cuda.jiterator._create_jit_fn(_MEAN_EPS_LANES)
_norm_rotate_pair = torch.cuda.jiterator._create_jit_fn(_NORM_ROTATE_PAIR)
_silu_mul_pair = torch.cuda.jiterator._create_jit_fn(_SILU_MUL_PAIR)
_gated_residual = torch.cuda.jiterator._create_jit_fn(_GATED_RESIDUAL)

if _triton is not None:
    import triton.language as tl

    # x + gate * (attn + hidden) of _GATED_RESIDUAL on bf16, the gate read once per segment of rows instead of per row.
    @_triton.jit
    def _gated_residual_kernel(x_ptr, g_ptr, a_ptr, b_ptr, out_ptr, g_stride, b1, b2, b3, K: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mrow = (row >= b1).to(tl.int32) + (row >= b2).to(tl.int32) + (row >= b3).to(tl.int32)
        off = row.to(tl.int64) * K + cols
        fx = tl.load(x_ptr + off).to(tl.float32)
        fa = tl.load(a_ptr + off).to(tl.float32)
        fb = tl.load(b_ptr + off).to(tl.float32)
        fg = tl.load(g_ptr + mrow * g_stride + cols).to(tl.float32)
        s = (fa + fb).to(tl.bfloat16).to(tl.float32)
        m = (fg * s).to(tl.bfloat16).to(tl.float32)
        tl.store(out_ptr + off, (fx + m).to(tl.bfloat16))

    # _gated_residual_kernel on the unit-scale products of attn_out and mlp_out: each is scaled by its row scale and
    # the column scale of its linear, then rounded to bf16, before the sum.
    @_triton.jit
    def _gated_residual_raw_kernel(x_ptr, g_ptr, a_ptr, b_ptr, sa_ptr, sb_ptr, wa_ptr, wb_ptr, out_ptr, g_stride, b1, b2, b3,
                                   K: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        mrow = (row >= b1).to(tl.int32) + (row >= b2).to(tl.int32) + (row >= b3).to(tl.int32)
        off = row.to(tl.int64) * K + cols
        fx = tl.load(x_ptr + off).to(tl.float32)
        fa = tl.load(a_ptr + off).to(tl.float32) * tl.load(sa_ptr + row) * tl.load(wa_ptr + cols)
        fb = tl.load(b_ptr + off).to(tl.float32) * tl.load(sb_ptr + row) * tl.load(wb_ptr + cols)
        fg = tl.load(g_ptr + mrow * g_stride + cols).to(tl.float32)
        s = (fa.to(tl.bfloat16).to(tl.float32) + fb.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        m = (fg * s).to(tl.bfloat16).to(tl.float32)
        tl.store(out_ptr + off, (fx + m).to(tl.bfloat16))


    # _gated_residual_kernel for samples of T rows laid end to end, each with one gate row (Block.forward_slots).
    @_triton.jit
    def _gated_residual_slots_kernel(x_ptr, g_ptr, a_ptr, b_ptr, out_ptr, g_stride, T, K: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        off = row.to(tl.int64) * K + cols
        fx = tl.load(x_ptr + off).to(tl.float32)
        fa = tl.load(a_ptr + off).to(tl.float32)
        fb = tl.load(b_ptr + off).to(tl.float32)
        fg = tl.load(g_ptr + (row // T) * g_stride + cols).to(tl.float32)
        s = (fa + fb).to(tl.bfloat16).to(tl.float32)
        m = (fg * s).to(tl.bfloat16).to(tl.float32)
        tl.store(out_ptr + off, (fx + m).to(tl.bfloat16))


_gated_residual_ok: dict[int, bool] = {}
_slots_residual_ok: dict[int, bool] = {}  # width -> the kernel gave the bits of the jiterator kernel, in an eager call
SLOT_RESIDUAL = True  # the gated residual of Block.forward_slots by _gated_residual_slots_kernel
SLOT_SILU_WARPS = 4  # the warps of a program of _silu_mul_rows_kernel in Block.forward_slots
SLOT_QK_WARPS = 1  # the warps of a program of _qk_norm_rope_kernel in Block.forward_slots


def _gated_residual_compact(x: Tensor, attn: Tensor, hidden: Tensor, compact: tuple) -> Tensor | None:
    """The gated residual with the gate of compact = (shift, scale, gate, segments), or None when it is not run."""
    gate, segs = compact[2], compact[3]
    k = x.shape[1]
    if (_triton is None or x.dim() != 2 or k % 1024 or gate.stride(1) != 1 or not gate.is_contiguous()):
        return None
    known = _gated_residual_ok.get(k)
    if known is False or (known is None and torch.cuda.is_current_stream_capturing()):
        return None
    out = torch.empty_like(x)
    _gated_residual_kernel[(x.shape[0], k // 1024)](x, gate, attn, hidden, out, gate.stride(0), *segs, K=k, BLOCK=1024,
                                                    num_warps=4, enable_fp_fusion=False)
    if known is None:
        i16 = torch.int16
        ok = True
        try:
            r = torch.arange(x.shape[0], device=x.device)
            full = gate[(r >= segs[0]).long() + (r >= segs[1]).long() + (r >= segs[2]).long()]
            want = _gated_residual(x.view(i16), full.view(i16), attn.view(i16), hidden.view(i16)).view(torch.bfloat16)
            ok = bool(torch.equal(want.view(i16), out.view(i16)))
        except Exception:
            ok = False
        _gated_residual_ok[k] = ok
        if not ok:
            print("Triton gated residual disabled: result differs from the jiterator kernel", flush=True)
            return None
    return out

_scale_shift = torch.cuda.jiterator._create_jit_fn(_SCALE_SHIFT)


if _triton is not None:
    import triton.language as tl

    # _NORM_ROTATE_PAIR as one Triton program per position: the (head, pair) tile of that position, the rotation and
    # the scale read once per pair for all heads. No product is followed by a sum without a rounding in between
    # (fp contraction is off), the result is rounded to bf16 to nearest even and packed as two bf16 in an int32.
    @_triton.jit
    def _norm_rotate_kernel(w_ptr, r_ptr, s_ptr, f_ptr, out_ptr, H, HP: tl.constexpr, P: tl.constexpr):
        pos = tl.program_id(0)
        hh = tl.arange(0, HP)[:, None]
        pp = tl.arange(0, P)[None, :]
        mask = hh < H
        offsets = pos * H * P + hh * P + pp
        w = tl.load(w_ptr + offsets, mask=mask, other=0).to(tl.uint32, bitcast=True)
        r = tl.load(r_ptr + pos * H + hh, mask=mask, other=0.0)
        s0 = tl.load(s_ptr + pp * 2)
        s1 = tl.load(s_ptr + pp * 2 + 1)
        fb = f_ptr + pos * P * 4 + pp * 4
        f00, f01, f10, f11 = tl.load(fb), tl.load(fb + 1), tl.load(fb + 2), tl.load(fb + 3)
        x0 = (w << 16).to(tl.float32, bitcast=True)
        x1 = (w & 0xFFFF0000).to(tl.float32, bitcast=True)
        a = (x0 * r) * s0
        b = (x1 * r) * s1
        o0 = f00 * a + f01 * b
        o1 = f10 * a + f11 * b
        lo = o0.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        hi = o1.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        tl.store(out_ptr + offsets, (lo | (hi << 16)).to(tl.int32, bitcast=True), mask=mask)

    # _norm_rotate_kernel with the 1/rms of each 128-wide row computed in the kernel, summing the squares in the order of
    # the aten mean kernel (32 lanes of 4 adjacent squares in sequence, then the lanes at offsets 16, 8, 4, 2, 1).
    @_triton.jit
    def _norm_rope_fused_kernel(w_ptr, s_ptr, f_ptr, out_ptr, H, HP: tl.constexpr, P: tl.constexpr):
        pos = tl.program_id(0)
        hh = (tl.program_id(1) * HP + tl.arange(0, HP))[:, None]
        pp = tl.arange(0, P)[None, :]
        mask = hh < H
        offsets = pos * H * P + hh * P + pp
        w = tl.load(w_ptr + offsets, mask=mask, other=0).to(tl.uint32, bitcast=True)
        s0 = tl.load(s_ptr + pp * 2)
        s1 = tl.load(s_ptr + pp * 2 + 1)
        fb = f_ptr + pos * P * 4 + pp * 4
        f00, f01, f10, f11 = tl.load(fb), tl.load(fb + 1), tl.load(fb + 2), tl.load(fb + 3)
        x0 = (w << 16).to(tl.float32, bitcast=True)
        x1 = (w & 0xFFFF0000).to(tl.float32, bitcast=True)
        q0 = tl.reshape(x0 * x0, [HP, P // 2, 2])
        q1 = tl.reshape(x1 * x1, [HP, P // 2, 2])
        a, c = tl.split(q0)
        b, d = tl.split(q1)
        t = ((a + b) + c) + d  # (HP, 32): lane l holds elements 4l .. 4l + 3
        t = tl.reshape(t, [HP, 2, 16])
        t = tl.permute(t, (0, 2, 1))
        lo, hi = tl.split(t)
        t = lo + hi
        t = tl.reshape(t, [HP, 2, 8])
        t = tl.permute(t, (0, 2, 1))
        lo, hi = tl.split(t)
        t = lo + hi
        t = tl.reshape(t, [HP, 2, 4])
        t = tl.permute(t, (0, 2, 1))
        lo, hi = tl.split(t)
        t = lo + hi
        t = tl.reshape(t, [HP, 2, 2])
        t = tl.permute(t, (0, 2, 1))
        lo, hi = tl.split(t)
        t = lo + hi
        t = tl.reshape(t, [HP, 2, 1])
        t = tl.permute(t, (0, 2, 1))
        lo, hi = tl.split(t)
        t = lo + hi  # (HP, 1)
        r = tl.math.rsqrt(t * 0.0078125 + 1e-6)
        a = (x0 * r) * s0
        b = (x1 * r) * s1
        o0 = f00 * a + f01 * b
        o1 = f10 * a + f11 * b
        lo = o0.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        hi = o1.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        tl.store(out_ptr + offsets, (lo | (hi << 16)).to(tl.int32, bitcast=True), mask=mask)


    # _norm_rope_fused_kernel on the raw tensor-wise product of the FP8 GEMM: the row scale sa[pos] and the column
    # scale sw[head, 2 pair] are applied in fp32 before the norm, and the plain fp32 sum of squares gives the rms.
    @_triton.jit
    def _norm_rope_raw_kernel(w_ptr, sa_ptr, sw_ptr, s_ptr, f_ptr, out_ptr, H, HP: tl.constexpr, P: tl.constexpr):
        pos = tl.program_id(0)
        hh = (tl.program_id(1) * HP + tl.arange(0, HP))[:, None]
        pp = tl.arange(0, P)[None, :]
        mask = hh < H
        offsets = pos * H * P + hh * P + pp
        w = tl.load(w_ptr + offsets, mask=mask, other=0).to(tl.uint32, bitcast=True)
        row = tl.load(sa_ptr + pos)
        c0 = tl.load(sw_ptr + hh * (2 * P) + pp * 2, mask=mask, other=0.0) * row
        c1 = tl.load(sw_ptr + hh * (2 * P) + pp * 2 + 1, mask=mask, other=0.0) * row
        s0 = tl.load(s_ptr + pp * 2)
        s1 = tl.load(s_ptr + pp * 2 + 1)
        fb = f_ptr + pos * P * 4 + pp * 4
        f00, f01, f10, f11 = tl.load(fb), tl.load(fb + 1), tl.load(fb + 2), tl.load(fb + 3)
        x0 = (w << 16).to(tl.float32, bitcast=True) * c0
        x1 = (w & 0xFFFF0000).to(tl.float32, bitcast=True) * c1
        t = tl.sum(x0 * x0 + x1 * x1, axis=1)[:, None]
        r = tl.math.rsqrt(t * 0.0078125 + 1e-6)
        a = (x0 * r) * s0
        b = (x1 * r) * s1
        o0 = f00 * a + f01 * b
        o1 = f10 * a + f11 * b
        lo = o0.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        hi = o1.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        tl.store(out_ptr + offsets, (lo | (hi << 16)).to(tl.int32, bitcast=True), mask=mask)


if _triton is not None:
    # _norm_rope_raw_kernel for q and k, and the scaled v, read where one GEMM on the stacked FP8 weights of a block
    # wrote its unit-scale product: row pos of a bf16 buffer with `stride` int32 per row holds the H heads of q, of k
    # and of v. sw holds the column scales in that order and s the QK-norm weight of q at 0 and of k at 2 H P. The
    # result is (rows, 3 H, P) int32: the rotated q and k and the scaled v of a row side by side.
    @_triton.jit
    def _qkv_raw_kernel(w_ptr, sa_ptr, sw_ptr, s_ptr, f_ptr, out_ptr, stride, H, HP: tl.constexpr, P: tl.constexpr):
        pos = tl.program_id(0)
        first = tl.program_id(1) * HP
        group = first // H
        hh = (first + tl.arange(0, HP))[:, None]
        pp = tl.arange(0, P)[None, :]
        w = tl.load(w_ptr + pos * stride + hh * P + pp).to(tl.uint32, bitcast=True)
        row = tl.load(sa_ptr + pos)
        c0 = tl.load(sw_ptr + hh * (2 * P) + pp * 2) * row
        c1 = tl.load(sw_ptr + hh * (2 * P) + pp * 2 + 1) * row
        sb = s_ptr + tl.minimum(group, 1) * (2 * H * P)
        s0 = tl.load(sb + pp * 2)
        s1 = tl.load(sb + pp * 2 + 1)
        fb = f_ptr + pos * P * 4 + pp * 4
        f00, f01, f10, f11 = tl.load(fb), tl.load(fb + 1), tl.load(fb + 2), tl.load(fb + 3)
        x0 = (w << 16).to(tl.float32, bitcast=True) * c0
        x1 = (w & 0xFFFF0000).to(tl.float32, bitcast=True) * c1
        t = tl.sum(x0 * x0 + x1 * x1, axis=1)[:, None]
        r = tl.math.rsqrt(t * 0.0078125 + 1e-6)
        a = (x0 * r) * s0
        b = (x1 * r) * s1
        o0 = tl.where(group < 2, f00 * a + f01 * b, x0)
        o1 = tl.where(group < 2, f10 * a + f11 * b, x1)
        lo = o0.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        hi = o1.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        tl.store(out_ptr + pos * (3 * H * P) + hh * P + pp, (lo | (hi << 16)).to(tl.int32, bitcast=True))


_norm_rotate_checked: dict[int, bool] = {}  # head dim -> the Triton kernel gave the bits of the jiterator kernel


def _norm_rotate_triton(rows_i32: Tensor, r: Tensor, s: Tensor, f: Tensor, reference) -> Tensor | None:
    """rows_i32 (1, l, h, d // 2) int32, r (1, l, h, 1) int32 bits, s (d // 2, 2) int32 bits, f (1, l, d // 2, 2, 2)
    int32 bits. None when the jiterator kernel is to be used. reference() is that kernel's result."""
    if _triton is None or not rows_i32.is_cuda or not f.is_contiguous():
        return None
    _, l, h, p = rows_i32.shape
    key = p
    known = _norm_rotate_checked.get(key)
    if known is False or (known is None and torch.cuda.is_current_stream_capturing()):
        return None
    out = torch.empty_like(rows_i32)
    _norm_rotate_kernel[(l,)](rows_i32, r.contiguous().view(torch.float32), s.contiguous().view(torch.float32),
                              f.view(torch.float32), out, h, HP=_triton.next_power_of_2(h), P=p,
                              num_warps=4, enable_fp_fusion=False)
    if known is None:
        try:
            ok = bool(torch.equal(out, reference()))
        except Exception:
            ok = False
        _norm_rotate_checked[key] = ok
        if not ok:
            print("Triton norm-rotate disabled: result differs from the jiterator kernel", flush=True)
            return None
    return out


_norm_rope_fused_ok: dict[int, bool] = {}


def _norm_rope_fused(rows_i32: Tensor, s: Tensor, f: Tensor, reference) -> Tensor | None:
    """The result of reference() (bf16 pairs packed in int32) made by one kernel, or None when it differs or cannot run."""
    if _triton is None or not rows_i32.is_cuda or not f.is_contiguous() or rows_i32.shape[-1] != 64:
        return None
    known = _norm_rope_fused_ok.get(0)
    if known is False or (known is None and torch.cuda.is_current_stream_capturing()):
        return None
    _, l, h, p = rows_i32.shape
    out = torch.empty_like(rows_i32)
    try:
        block = 4 if h % 4 == 0 else _triton.next_power_of_2(h)  # heads per program: no padded head, more programs
        _norm_rope_fused_kernel[(l, -(-h // block))](rows_i32, s.contiguous().view(torch.float32), f.view(torch.float32), out, h,
                                                     HP=block, P=p, num_warps=1, enable_fp_fusion=False)
        if known is None:
            ok = bool(torch.equal(out, reference()))
            _norm_rope_fused_ok[0] = ok
            if not ok:
                print("Triton fused norm-rope disabled: result differs from the jiterator kernels", flush=True)
                return None
    except Exception as error:
        _norm_rope_fused_ok[0] = False
        print(f"Triton fused norm-rope disabled: {error!r}", flush=True)
        return None
    return out


_scale_bits_cache: dict[tuple, tuple[Tensor, Tensor]] = {}


def _scale_bits(scale: Tensor, d: int) -> Tensor:
    """The fp32 bits of a QK-norm scale as (d // 2, 2) int32, made once per parameter (outside a graph capture, where a
    cached value would be one the replay never refreshes) instead of by copy kernels in every block of every step."""
    key = (scale.data_ptr(), tuple(scale.shape))
    hit = _scale_bits_cache.get(key)
    if hit is not None:
        return hit[1]
    bits = scale.float().contiguous().view(torch.int32).reshape(d // 2, 2)
    if not torch.cuda.is_current_stream_capturing():
        _scale_bits_cache[key] = (scale, bits)
    return bits


try:
    from . import norm_rope_cuda as _nrc
    _cuda_norm_rope = _nrc.get()
except Exception:  # no compiler: the Triton kernel
    _cuda_norm_rope = None


def rmsnorm_rope_raw(raw: Tensor, row_scale: Tensor, col_scale: Tensor, scale: Tensor, freqs: Tensor, heads: int) -> Tensor:
    """rmsnorm_rope of the scaled product, from the raw (L, heads * 128) bf16 GEMM output; returns (1, heads, L, 128)."""
    l = raw.shape[0]
    freqs = freqs.float()
    i32 = torch.int32
    s = _scale_bits(scale, 128).view(torch.float32)
    out = torch.empty(1, l, heads, 64, dtype=i32, device=raw.device)
    if _cuda_norm_rope is not None and l >= 2048 and raw.is_contiguous() and row_scale.dtype == torch.float32 and col_scale.dtype == torch.float32:
        _cuda_norm_rope.norm_rope(raw.view(i32), row_scale.contiguous(), col_scale.contiguous(), s, freqs.view(torch.float32)[0, 0], out, l, heads)
        return out.view(torch.bfloat16).transpose(1, 2)
    block = 4 if heads % 4 == 0 else _triton.next_power_of_2(heads)
    _norm_rope_raw_kernel[(l, -(-heads // block))](raw.view(i32), row_scale, col_scale, s, freqs.view(torch.float32)[0, 0], out, heads,
                                                  HP=block, P=64, num_warps=1, enable_fp_fusion=False)
    return out.view(torch.bfloat16).transpose(1, 2)


def rmsnorm_rope(x: Tensor, scale: Tensor, freqs: Tensor, eps: float = 1e-6) -> Tensor:
    with torch.autocast(device_type="cuda", enabled=False):
        b, h, l, d = x.shape
        freqs = freqs.float()
        rows = x.transpose(1, 2)  # (b, l, h, d): the layout the projection wrote
        if x.is_cuda and x.numel() > 0 and b == 1 and x.dtype == torch.bfloat16 and rows.is_contiguous() and freqs.is_contiguous():
            i32 = torch.int32
            if d == 128 and eps == 1e-6:
                f = freqs.view(i32)[0, 0, :, None]
                s = _scale_bits(scale, d)

                def reference():
                    lanes = rows.view(torch.int64).view(b, l, h, 8, 4)
                    y = _square_sum_lanes(*(lanes[..., g, :] for g in range(8)))
                    mean = _mean_eps_lanes(y[..., 0], y[..., 1], y[..., 2], y[..., 3])
                    r = mean.view(i32).view(b, l, h, 2)[..., :1].view(torch.float32).rsqrt().view(i32)
                    return _norm_rotate_pair(rows.view(i32), r, s[:, 0], s[:, 1],
                                             f[..., 0, 0], f[..., 0, 1], f[..., 1, 0], f[..., 1, 1])

                packed = _norm_rope_fused(rows.view(i32), s, freqs.view(i32)[0, 0], reference)
                if packed is None:
                    packed = reference()
                return packed.contiguous().view(torch.bfloat16).transpose(1, 2)
            if d == 128 and eps == 1e-6:
                lanes = rows.view(torch.int64).view(b, l, h, 8, 4)
                y = _square_sum_lanes(*(lanes[..., g, :] for g in range(8)))
                mean = _mean_eps_lanes(y[..., 0], y[..., 1], y[..., 2], y[..., 3])
                r = mean.view(i32).view(b, l, h, 2)[..., :1].view(torch.float32).rsqrt().view(i32)
            else:
                r = x.float().pow(2).mean(-1, keepdim=True).add(eps).rsqrt().transpose(1, 2).view(i32)
            f = freqs.view(i32)[0, 0, :, None]  # (l, 1, d // 2, 2, 2)
            s = scale.float().contiguous().view(i32).reshape(d // 2, 2)
            reference = lambda: _norm_rotate_pair(rows.view(i32), r, s[:, 0], s[:, 1],
                                                  f[..., 0, 0], f[..., 0, 1], f[..., 1, 0], f[..., 1, 1])
            packed = _norm_rotate_triton(rows.view(i32), r, s, freqs.view(i32)[0, 0], reference)
            if packed is None:
                packed = reference()
            return packed.contiguous().view(torch.bfloat16).transpose(1, 2)
        x_f = x.float()
        r = x_f.pow(2).mean(-1, keepdim=True).add(eps).rsqrt()
        if x.is_cuda and x.numel() > 0:
            x_r, s = x_f.reshape(b, h, l, d // 2, 1, 2), scale.float().reshape(d // 2, 1, 2)
            rotated = _norm_rotate(freqs[..., 0], freqs[..., 1], x_r[..., 0], x_r[..., 1], r[..., None], s[..., 0], s[..., 1])
        else:
            x_r = (x_f * r * scale.float()).reshape(b, h, l, d // 2, 1, 2)
            rotated = freqs[..., 0] * x_r[..., 0] + freqs[..., 1] * x_r[..., 1]
        return rotated.reshape(b, h, l, d).to(x.dtype)


def fp32_modulation(mod: tuple[Tensor, Tensor, Tensor]) -> tuple[Tensor, ...]:
    """(shift, scale, gate) plus the fp32 values of 1 + scale and shift, which every block of a stream reuses."""
    shift, scale, gate = mod
    return shift, scale, gate.contiguous(), (1.0 + scale).float(), shift.float()


class LazyModulation:
    """The tuple of fp32_modulation, made when an entry is first read. The blocks of a stream that take the compact
    form of the same values, one row per segment, or the raw (shift, scale, gate), never read it: its full-size
    tensors are then not made."""

    def __init__(self, make, raw: tuple | None = None) -> None:
        self._make, self._made, self.raw = make, None, raw  # raw: (shift, scale, gate) as the modulation made them
        self._gate = None

    def __getitem__(self, item):
        if self._made is None:
            if self.raw is not None and not _mod_off and isinstance(item, int) and 0 <= item <= 2:
                if item < 2:  # the shift and the scale of the tuple are the raw ones
                    return self.raw[item]
                if self._gate is None:
                    self._gate = self.raw[2].contiguous()
                return self._gate
            self._made = self._make()
        return self._made[item]


def layernorm_modulation(x: Tensor, scale: Tensor, shift: Tensor, fp32: tuple[Tensor, ...] = ()) -> Tensor:
    normed = F.layer_norm(x, (x.shape[-1],), eps=1e-6)
    if fp32 and normed.is_cuda and normed.dtype == torch.float32 and normed.numel() > 0:
        return _scale_shift(fp32[0], normed, fp32[1])
    return (1.0 + scale) * normed + shift


_txt_off = False
_modulate_ok: dict[int, bool] = {}  # width -> the kernel gave the bits of the separate kernels


def _modulate_run(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor:
    out = torch.empty_like(x)
    stride = lambda t: t.stride(0) if t.shape[0] == x.shape[0] else 0
    _fp8._cuda.ln_modulate(x, shift, scale, out, stride(shift), stride(scale), 1e-6)
    return out


def layernorm_modulate(x: Tensor, shift: Tensor, scale: Tensor) -> Tensor | None:
    """The bf16 cast of layernorm_modulation(x.float(), scale, shift), which a bf16 linear makes of it, by one kernel
    from the bf16 x (M, 3072). shift and scale are bf16 with unit column stride and hold a row for every row of x, or
    one row for all. None when the separate kernels are to be used. The kernel is compared with them once, outside a
    graph capture, on this input and on random rows."""
    if (_fp8._cuda is None or _txt_off or not x.is_cuda or x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or x.shape[0] == 0 or x.shape[1] != 3072 or x.data_ptr() % 16):
        return None
    m, k = x.shape
    for t in (shift, scale):
        if (t.dtype != torch.bfloat16 or t.dim() != 2 or t.shape[1] != k or t.stride(1) != 1 or t.shape[0] not in (1, m)
                or t.stride(0) % 8 or t.data_ptr() % 16):
            return None
    known = _modulate_ok.get(k)
    if known is False or (known is None and torch.cuda.is_current_stream_capturing()):
        return None
    if known is None:
        _modulate_ok[k] = False
        try:
            generator = torch.Generator(device=x.device).manual_seed(k)
            rand = lambda *shape: torch.randn(*shape, device=x.device, generator=generator)
            probes = [(x, shift, scale),
                      ((rand(4096, k) * 3 + 5).bfloat16(), rand(4096, k).bfloat16(), rand(4096, k).bfloat16()),
                      ((rand(4096, k) * 0.05 - 2).bfloat16(), (rand(1, k) * 4).bfloat16(), (rand(1, k) * 0.5).bfloat16()),
                      ((rand(4099, k) * torch.pow(10.0, 4.0 * rand(4099, 1).clamp(-1, 1))).bfloat16(), rand(4099, k).bfloat16(),
                       (rand(4099, k) * 0.3).bfloat16())]
            differ = []
            for px, psh, psc in probes:
                normed = F.layer_norm(px.float(), (k,), eps=1e-6)
                want = _scale_shift((1.0 + psc).float().expand_as(normed), normed, psh.float().expand_as(normed)).to(torch.bfloat16)
                differ.append(int((want.view(torch.int16) != _modulate_run(px, psh, psc).view(torch.int16)).sum()))
            _modulate_ok[k] = not any(differ)
            if any(differ):
                print(f"layer-norm modulation kernel not used: values that differ from the separate kernels {differ}", flush=True)
        except Exception as error:
            print(f"layer-norm modulation kernel disabled: {error!r}", flush=True)
        if not _modulate_ok[k]:
            return None
    return _modulate_run(x, shift, scale)


def _gain(scale: Tensor, rows: int) -> tuple[Tensor, ...]:
    """The fifth entry of a compact modulation: the bf16 1 + scale of its rows, which the CUDA layer-norm quantizer
    reads in place of the scale. Empty when that kernel does not run for this many rows."""
    if _fp8._cuda is None or rows < _fp8.CUDA_ROWS or scale.dtype != torch.bfloat16:
        return ()
    return ((1.0 + scale).contiguous(),)


_mod_off = False  # True: the modulation chain of a step as separate torch kernels
_chain_ok: dict[str, bool] = {}  # kernel of the chain -> it gave the bits of the torch operations, on its first input and on probes
_embed_freqs: dict = {}  # device -> the frequencies of timestep_embedding, made as it makes them


def _chain_kernel(name: str, t: Tensor, run, reference, probes) -> Tensor | None:
    """run() of a CUDA kernel of the chain, or None when the torch operations are to be used. The first call, outside
    a graph capture, compares the kernel with reference() on its input and with the (kernel, torch) pairs of probes()."""
    known = _chain_ok.get(name)
    if (_mod_off or known is False or _fp8._cuda is None or not t.is_cuda
            or (known is None and torch.cuda.is_current_stream_capturing())):
        return None
    if known is None:
        _chain_ok[name] = False
        try:
            pairs = [(run(), reference())] + list(probes())
            bits = lambda v: v.contiguous().view(torch.int16)
            differ = [int((bits(a) != bits(b)).sum()) if a.shape == b.shape and a.dtype == b.dtype else -1 for a, b in pairs]
            _chain_ok[name] = not any(differ)
            if any(differ):
                print(f"{name} kernel not used: values that differ from the torch operations {differ}", flush=True)
        except Exception as error:
            print(f"{name} kernel disabled: {error!r}", flush=True)
        if not _chain_ok[name]:
            return None
    return run()


def _time_embed(t: Tensor, dtype: torch.dtype) -> Tensor:
    """timestep_embedding(t.to(dtype)) for a bf16 dtype, by one kernel."""
    plain = lambda v=t: timestep_embedding(v.to(dtype))
    if (dtype != torch.bfloat16 or t.dim() != 1 or t.shape[0] == 0 or t.dtype not in (torch.bfloat16, torch.float32)
            or not t.is_contiguous() or not t.is_cuda):
        return plain()

    def run(v=t):
        freqs = _embed_freqs.get(v.device)
        if freqs is None:  # the expression of timestep_embedding
            freqs = _embed_freqs[v.device] = torch.exp(-math.log(10000) * torch.arange(128, device=v.device, dtype=torch.float32) / 128)
        out = torch.empty(v.shape[0], 256, device=v.device, dtype=torch.bfloat16)
        _fp8._cuda.time_embed(v, freqs, out)
        return out

    def probes():
        generator = torch.Generator(device=t.device).manual_seed(256)
        values = torch.cat((torch.rand(4096, device=t.device, generator=generator), torch.linspace(0, 1, 1025, device=t.device),
                            _schedule_times(t.device)))
        return [(run(v), plain(v)) for v in (values, values.to(torch.bfloat16))]
    out = _chain_kernel("time_embed", t, run, plain, probes)
    return out if out is not None else plain()


def _schedule_times(device) -> Tensor:
    """The times of the 2- to 64-step schedules of sampling.timesteps with alpha 16."""
    parts = []
    for steps in (2, 4, 8, 16, 32, 64):
        v = torch.linspace(1.0, 0.0, steps + 1)
        parts.append(16.0 * v / (1.0 + 15.0 * v))
    return torch.cat(parts).to(device)


def _add_silu(a: Tensor, b: Tensor) -> Tensor | None:
    """F.silu(a + b) for bf16 a (M, K) and the one row b (1, K), by one kernel. None when the torch operations are to
    be used."""
    if (a.dim() != 2 or b.dim() != 2 or b.shape[0] != 1 or a.shape[0] == 0 or a.shape[1] != b.shape[1] or a.shape[1] % 8
            or a.dtype != torch.bfloat16 or b.dtype != torch.bfloat16 or not a.is_contiguous() or not a.is_cuda
            or a.data_ptr() % 16 or b.data_ptr() % 16):
        return None

    def run(x=a, y=b):
        out = torch.empty_like(x)
        _fp8._cuda.add_silu(x, y, out)
        return out

    def probes():
        generator = torch.Generator(device=a.device).manual_seed(a.shape[1])
        rand = lambda rows, size: (torch.randn(rows, a.shape[1], device=a.device, generator=generator) * size).bfloat16()
        cases = [(rand(64, 1.0), rand(1, 1.0)), (rand(64, 0.05), rand(1, 0.01)), (rand(64, 8.0), rand(1, 3.0)),
                 (rand(64, 60.0), rand(1, 20.0)), (rand(3, 300.0), rand(1, 1e4))]
        return [(run(x, y), F.silu(x + y)) for x, y in cases]
    return _chain_kernel("add_silu", a, run, lambda: F.silu(a + b), probes)


def _mod_compact(rows: list, k: int) -> Tensor | None:
    """The compact modulation of the segments of a stream by one kernel: rows[j] is the (1, 3 * K) bf16 row
    (shift | scale | gate) of segment j, or None for a segment of zeros. Returns (4, segments, K) bf16: the rows of
    shift, of scale, of gate and of the bf16 1 + scale (the entry of _gain). None when the torch operations are to be
    used."""
    given = [r for r in rows if r is not None]
    if (not given or not 1 <= len(rows) <= 4 or k % 8
            or any(r.dtype != torch.bfloat16 or r.shape != (1, 3 * k) or not r.is_cuda or r.data_ptr() % 16 for r in given)):
        return None

    def run(rows=rows):
        some = next(r for r in rows if r is not None)
        out = torch.empty(4, len(rows), k, device=some.device, dtype=torch.bfloat16)
        args = [r if r is not None else some for r in rows] + [some] * (4 - len(rows))
        _fp8._cuda.mod_compact(*args, sum(1 << j for j, r in enumerate(rows) if r is not None), len(rows), out)
        return out

    def plain(rows=rows):
        some = next(r for r in rows if r is not None)
        full = torch.cat([r if r is not None else some.new_zeros(1, 3 * k) for r in rows])
        shift, scale, gate = full.chunk(3, dim=-1)
        return torch.stack((shift, scale, gate, 1.0 + scale))

    def probes():
        generator = torch.Generator(device=given[0].device).manual_seed(k)
        rand = lambda: torch.randn(1, 3 * k, device=given[0].device, generator=generator).bfloat16()
        cases = [[rand(), rand(), rand(), rand()], [rand(), None, rand()], [rand()], [None, rand() * 100]]
        return [(run(c), plain(c)) for c in cases]
    return _chain_kernel("mod_compact", given[0], run, plain, probes)


_layernorm_checked: dict[int, bool] = {}  # width -> the Triton kernel gave the bytes and scales of the separate kernels


def layernorm_modulation_quantize(x: Tensor, mod: tuple[Tensor, ...], linear: FP8Linear,
                                  compact: tuple | None = None) -> tuple[Tensor, Tensor] | None:
    """The quantized modulated layer norm of x that linear.quantize_input(layernorm_modulation(x, ...)) gives, made by
    one kernel from the bf16 x. None when the separate kernels are to be used. The kernel is compared with them once per
    width, on this input and on random rows."""
    if (_triton is None or not x.is_cuda or x.dim() != 2 or x.dtype != torch.bfloat16 or not x.is_contiguous()
            or x.shape[0] % ROW_ALIGNMENT or x.shape[1] % 512 or x.shape[1] != linear.in_features or x.shape[1] % 256):
        return None
    k = x.shape[1]
    known = _layernorm_checked.get(k)
    if known is False or (known is None and torch.cuda.is_current_stream_capturing()):
        return None
    if (known and compact is not None and not _glue_off and compact[0].dtype == compact[1].dtype == torch.bfloat16
            and compact[0].shape[1] == compact[1].shape[1] == k and compact[0].stride(1) == compact[1].stride(1) == 1):
        # the kernel reads the rows of the segments alone: a lazy per-row modulation is not made
        return layernorm_quantize(x, compact[0], compact[1], segments=compact[3], gain=compact[4] if len(compact) > 4 else None)
    shift, scale = mod[0], mod[1]
    if (shift.dtype != torch.bfloat16 or scale.dtype != torch.bfloat16 or shift.shape != x.shape
            or scale.shape != x.shape or shift.stride(1) != 1 or scale.stride(1) != 1):
        return None
    fast = (layernorm_quantize(x, compact[0], compact[1], segments=compact[3], gain=compact[4] if len(compact) > 4 else None)
            if compact is not None else None)
    got = layernorm_quantize(x, shift, scale) if fast is None or known is None else None
    if known is None:
        ok = True
        try:
            if fast is not None and (not torch.equal(fast[0].view(torch.uint8), got[0].view(torch.uint8))
                                     or not torch.equal(fast[1], got[1])):
                raise RuntimeError("the per-segment modulation differs from the per-row one")
            generator = torch.Generator(device=x.device).manual_seed(k)
            rand = lambda *shape: torch.randn(*shape, device=x.device, generator=generator)
            probes = [(x, shift, scale, mod[3:]),
                      ((rand(256, k) * 3 + 5).bfloat16(), rand(256, k).bfloat16(), rand(256, k).bfloat16(), None),
                      ((rand(256, k) * 0.05 - 2).bfloat16(), (rand(256, k) * 4).bfloat16(), (rand(256, k) * 0.5).bfloat16(), None)]
            for px, psh, psc, fp32 in probes:
                if fp32 is None:
                    fp32 = ((1.0 + psc).float(), psh.float())
                want = linear.quantize_input(layernorm_modulation(px, psc, psh, fp32))
                have = got if px is x else layernorm_quantize(px, psh, psc)
                differ = int((want[0].view(torch.uint8) != have[0].view(torch.uint8)).sum())
                scales = int((want[1].view(torch.int32) != have[1].view(torch.int32)).sum())
                if differ or scales:
                    raise RuntimeError(f"{differ} of {px.numel()} bytes and {scales} of {px.shape[0]} scales differ")
        except Exception as error:
            ok = False
            print(f"Triton layer-norm quantization disabled: {error!r}", flush=True)
        _layernorm_checked[k] = ok
        if not ok:
            return None
    return got if fast is None else fast


def _attention(q: Tensor, k: Tensor, v: Tensor) -> Tensor:
    """softmax(q k^T / sqrt(D)) v of (1, H, L, D) bf16. From FA4_TOKENS tokens FlashAttention 4 with its defaults
    takes about 3% less time than cuDNN's kernel when the GPU runs at its power limit, as it does within an image
    (B200, 24 heads, head dim 128, loops of 2 s: 195 -> 190 us at 4176 tokens, 2658 -> 2564 us at 16464). With few
    tokens it is several times slower."""
    if _fa4 is not None and q.is_cuda and q.shape[0] == 1 and q.shape[2] >= FA4_TOKENS and q.dtype == torch.bfloat16:
        rows, keys, values = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        cut = _attention_cut(q.shape[2], q.shape[1], q.shape[3], q.device)
        if not cut:
            return _fa4._flash_attn_fwd(rows, keys, values)[0].transpose(1, 2)
        # the queries of the whole tiles by the default kernel and the few after them by a split-KV call
        out = torch.empty(rows.shape, dtype=q.dtype, device=q.device)
        rest = lambda: _fa4._flash_attn_fwd(rows[:, cut:], keys, values, out=out[:, cut:], num_splits=REST_SPLITS)
        side = _side_stream(q.device) if REST_FORK else None
        if side is None:
            _fa4._flash_attn_fwd(rows[:, :cut], keys, values, out=out[:, :cut])
            rest()
            return out.transpose(1, 2)
        main = torch.cuda.current_stream(q.device)  # q, k, v and out live until the join
        forked = torch.cuda.Event()
        forked.record(main)
        side.wait_event(forked)
        with torch.cuda.stream(side):
            rest()
            joined = torch.cuda.Event()
            joined.record(side)
        _fa4._flash_attn_fwd(rows[:, :cut], keys, values, out=out[:, :cut])
        main.wait_event(joined)
        return out.transpose(1, 2)
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION if q.is_cuda else SDPBackend.MATH):
        return F.scaled_dot_product_attention(q, k, v)


def _attention_cut(length: int, heads: int, dim: int, device) -> int:
    """The count of leading query rows that FlashAttention 4 takes as a call of its own, or 0 for one call on all.
    Its default kernel for 128-wide heads works on tiles of 512 query rows (2 Q stages of 128 rows on each CTA of a
    pair), each of which walks all the keys, on half as many pairs as the GPU has SMs: its time is the count of
    rounds of the tiles over the pairs, so 240 tiles on 74 pairs take 4 rounds and 216 take 3 (B200, 2 s loops:
    4736 tokens 257 us, 4608 queries on 4736 keys 213 us; 6224 tokens 426 us, 6144 queries 365 us). When the tiles
    that fill one round less leave at most REST_ROWS rows, these rows are a call of their own with the keys split
    over several CTAs (FA4 chooses how many): 18-20 us for 80-128 rows, 60-77 us for 480-560 rows on 8240 keys
    (8240 tokens: 688 us as one call, 664-671 us as two)."""
    if not SPLIT_REST or dim != 128:
        return 0
    pairs = torch.cuda.get_device_properties(device).multi_processor_count // 2
    if pairs < 1:
        return 0
    rounds = -(-(-(-length // 512)) * heads // pairs)  # of the tiles of one call on all the rows
    whole = min((rounds - 1) * pairs // heads, length // 512)
    return 512 * whole if whole > 0 and 0 < length - 512 * whole <= REST_ROWS else 0


def packed_attention(q: Tensor, k: Tensor, v: Tensor, bounds: list[tuple[int, int]],
                     dtype: torch.dtype | None = None) -> Tensor:
    """Per-sample attention over (1, H, L, D); samples never attend to each other.
    dtype: of the result, cast in the copy that lays the heads out (default: that of q)."""
    _, heads, length, dim = q.shape
    out = torch.empty(length, heads * dim, device=q.device, dtype=dtype or q.dtype)
    backend = SDPBackend.CUDNN_ATTENTION if q.is_cuda else SDPBackend.MATH
    done = 0
    for start, end in bounds:
        if start == end:
            continue
        if start > done:
            out[done:start].zero_()
        with sdpa_kernel(backend):
            chunk = F.scaled_dot_product_attention(q[:, :, start:end], k[:, :, start:end], v[:, :, start:end])
        out[start:end].view(end - start, heads, dim).copy_(chunk[0].transpose(0, 1))
        done = end
    if done < length:
        out[done:].zero_()
    return out


class RMSNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.scale = nn.Parameter(torch.ones(dim))


class QKNorm(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.query_norm = RMSNorm(dim)
        self.key_norm = RMSNorm(dim)

    def forward(self, q: Tensor, k: Tensor, freqs: Tensor) -> tuple[Tensor, Tensor]:
        return rmsnorm_rope(q, self.query_norm.scale, freqs), rmsnorm_rope(k, self.key_norm.scale, freqs)


class MLPEmbedder(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int):
        super().__init__()
        self.in_layer = nn.Linear(in_dim, hidden_dim, bias=False)
        self.out_layer = nn.Linear(hidden_dim, hidden_dim, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.out_layer(F.silu(self.in_layer(x)))


class ModeModulation(nn.Module):
    def __init__(self, dim: int):
        super().__init__()
        self.lin = nn.Linear(dim, 3 * dim, bias=False)

    def forward(self, vec: Tensor) -> tuple[Tensor, Tensor, Tensor]:
        return tuple(self.lin(F.silu(vec)).chunk(3, dim=-1))  # shift, scale, gate


class LastLayer(nn.Module):
    def __init__(self, hidden: int, out_channels: int):
        super().__init__()
        self.linear = nn.Linear(hidden, out_channels, bias=False)
        self.adaLN_modulation = nn.Sequential(nn.SiLU(), nn.Linear(hidden, 2 * hidden, bias=False))

    def forward(self, x: Tensor, vec: Tensor | None, act: Tensor | None = None, rows: Tensor | None = None) -> Tensor:
        """act: silu(vec), when the caller has made it. rows: the (shift | scale) row that the linear of the modulation
        gave for act, when the caller has made that."""
        if rows is None:
            rows = self.adaLN_modulation(vec) if act is None else self.adaLN_modulation[1](act)
        shift, scale = rows.chunk(2, dim=-1)
        fp32 = ()
        one = shift.shape[0] != x.shape[0]  # one modulation for all rows
        modulated = layernorm_modulate(x, shift[:1] if one else shift, scale[:1] if one else scale)
        if modulated is not None:
            return self.linear(modulated)
        if one:
            if not _glue_off:  # its fp32 form, made on one row, for the fused kernel of layernorm_modulation
                fp32 = tuple(t.expand(x.shape[0], -1) for t in ((1.0 + scale[:1]).float(), shift[:1].float()))
            shift, scale = shift[:1].expand(x.shape[0], -1), scale[:1].expand(x.shape[0], -1)
        return self.linear(layernorm_modulation(x, scale, shift, fp32))


if _triton is not None:
    from triton.language.extra import libdevice as _libdevice

    # _SILU_MUL_PAIR with the bf16 product written as bf16 (half the bytes of the fp32 bits) instead of fp32. expf is
    # the libdevice one and the division is IEEE; no product is contracted.
    @_triton.jit
    def _silu_mul_bf16_kernel(w_ptr, out_ptr, n, BLOCK: tl.constexpr):
        offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n
        v = tl.load(w_ptr + offs, mask=mask, other=0)
        x = (v << 16).to(tl.float32, bitcast=True)
        y = (v & -65536).to(tl.float32, bitcast=True)
        e = tl.exp(-x)
        s = tl.fdiv(x, 1.0 + e).to(tl.bfloat16).to(tl.float32)
        tl.store(out_ptr + offs, (s * y).to(tl.bfloat16), mask=mask)

    from flux3.fp8 import _encode_e4m3

    # _silu_mul_bf16_kernel followed by _quantize_rows_kernel for one row per program: the bf16 products stay in
    # registers (K = 8192 + a tail of at most 1024), the same arithmetic as the two kernels, no hidden tensor.
    @_triton.jit
    def _silu_quantize_kernel(w_ptr, q_ptr, scale_ptr, K: tl.constexpr, TAIL: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        a = tl.arange(0, 8192)
        b = tl.arange(0, TAIL)
        mb = b < K - 8192
        va = tl.load(w_ptr + row * K + a)
        vb = tl.load(w_ptr + row * K + 8192 + b, mask=mb, other=0)
        xa = (va << 16).to(tl.float32, bitcast=True)
        ya = (va & -65536).to(tl.float32, bitcast=True)
        xb = (vb << 16).to(tl.float32, bitcast=True)
        yb = (vb & -65536).to(tl.float32, bitcast=True)
        sa = tl.fdiv(xa, 1.0 + tl.exp(-xa)).to(tl.bfloat16).to(tl.float32)
        sb = tl.fdiv(xb, 1.0 + tl.exp(-xb)).to(tl.bfloat16).to(tl.float32)
        ha = (sa * ya).to(tl.bfloat16).to(tl.float32)
        hb = (sb * yb).to(tl.bfloat16).to(tl.float32)
        peak = tl.maximum(tl.max(tl.abs(ha), axis=0), tl.max(tl.abs(hb), axis=0))
        p = peak.to(tl.uint32, bitcast=True)
        p = ((p + 0x7FFF + ((p >> 16) & 1)) >> 16) << 16
        scale = tl.maximum(p.to(tl.float32, bitcast=True) * 0.002232142857142857, 1e-12)
        tl.store(scale_ptr + row, scale)
        rcp = tl.div_rn(scale * 0.0 + 1.0, scale)
        tl.store(q_ptr + row * K + a, _encode_e4m3(ha, scale, rcp))
        tl.store(q_ptr + row * K + 8192 + b, _encode_e4m3(hb, scale, rcp), mask=mb)


    # _silu_quantize_kernel on the raw (unit-scale) product of the GEMM: gate and up are scaled by the row scale and the
    # column scales of the interleaved weight here, and rounded to bf16 as the scaled GEMM output would be.
    @_triton.jit
    def _silu_quantize_raw_kernel(w_ptr, sa_ptr, sg_ptr, su_ptr, q_ptr, scale_ptr, stride, K: tl.constexpr, TAIL: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        r = tl.load(sa_ptr + row)
        a = tl.arange(0, 8192)
        b = tl.arange(0, TAIL)
        mb = b < K - 8192
        va = tl.load(w_ptr + row * stride + a)
        vb = tl.load(w_ptr + row * stride + 8192 + b, mask=mb, other=0)
        xa = ((va << 16).to(tl.float32, bitcast=True) * (r * tl.load(sg_ptr + a))).to(tl.bfloat16).to(tl.float32)
        ya = ((va & -65536).to(tl.float32, bitcast=True) * (r * tl.load(su_ptr + a))).to(tl.bfloat16).to(tl.float32)
        xb = ((vb << 16).to(tl.float32, bitcast=True) * (r * tl.load(sg_ptr + 8192 + b, mask=mb, other=0.0))).to(tl.bfloat16).to(tl.float32)
        yb = ((vb & -65536).to(tl.float32, bitcast=True) * (r * tl.load(su_ptr + 8192 + b, mask=mb, other=0.0))).to(tl.bfloat16).to(tl.float32)
        sa = tl.fdiv(xa, 1.0 + tl.exp(-xa)).to(tl.bfloat16).to(tl.float32)
        sb = tl.fdiv(xb, 1.0 + tl.exp(-xb)).to(tl.bfloat16).to(tl.float32)
        ha = (sa * ya).to(tl.bfloat16).to(tl.float32)
        hb = (sb * yb).to(tl.bfloat16).to(tl.float32)
        peak = tl.maximum(tl.max(tl.abs(ha), axis=0), tl.max(tl.abs(hb), axis=0))
        p = peak.to(tl.uint32, bitcast=True)
        p = ((p + 0x7FFF + ((p >> 16) & 1)) >> 16) << 16
        scale = tl.maximum(p.to(tl.float32, bitcast=True) * 0.002232142857142857, 1e-12)
        tl.store(scale_ptr + row, scale)
        rcp = tl.div_rn(scale * 0.0 + 1.0, scale)
        tl.store(q_ptr + row * K + a, _encode_e4m3(ha, scale, rcp))
        tl.store(q_ptr + row * K + 8192 + b, _encode_e4m3(hb, scale, rcp), mask=mb)


if _triton is not None:
    # _gated_residual_raw_kernel and the layer-norm quantizer of the next block of the stream as one program per row:
    # the new x is written as bf16 and its bf16 values are normed (mean and variance as plain fp32 sums), modulated
    # with the rows of the segments and quantized as fp8._layernorm_quantize_kernel does.
    @_triton.jit
    def _residual_ln_quantize_kernel(x_ptr, g_ptr, a_ptr, b_ptr, sa_ptr, sb_ptr, wa_ptr, wb_ptr, out_ptr, shift_ptr, scale_ptr,
                                     q_ptr, qs_ptr, g_stride, shift_stride, scale_stride, eps, b1, b2, b3,
                                     K: tl.constexpr, P: tl.constexpr):
        row = tl.program_id(0)
        mrow = (row >= b1).to(tl.int32) + (row >= b2).to(tl.int32) + (row >= b3).to(tl.int32)
        f = tl.arange(0, P)
        mask = f < K
        off = row.to(tl.int64) * K + f
        fx = tl.load(x_ptr + off, mask=mask, other=0.0).to(tl.float32)
        fa = tl.load(a_ptr + off, mask=mask, other=0.0).to(tl.float32) * tl.load(sa_ptr + row) * tl.load(wa_ptr + f, mask=mask, other=0.0)
        fb = tl.load(b_ptr + off, mask=mask, other=0.0).to(tl.float32) * tl.load(sb_ptr + row) * tl.load(wb_ptr + f, mask=mask, other=0.0)
        fg = tl.load(g_ptr + mrow * g_stride + f, mask=mask, other=0.0).to(tl.float32)
        s = (fa.to(tl.bfloat16).to(tl.float32) + fb.to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        m = (fg * s).to(tl.bfloat16).to(tl.float32)
        new = (fx + m).to(tl.bfloat16)
        tl.store(out_ptr + off, new, mask=mask)
        x = new.to(tl.float32)
        mu = tl.sum(x, axis=0) / K
        d = tl.where(mask, x - mu, 0.0)
        rstd = tl.rsqrt(tl.sum(d * d, axis=0) / K + eps)
        y = rstd * d
        a = (1.0 + tl.load(scale_ptr + mrow * scale_stride + f, mask=mask, other=0.0).to(tl.float32)).to(tl.bfloat16).to(tl.float32)
        z = a * y + tl.load(shift_ptr + mrow * shift_stride + f, mask=mask, other=0.0).to(tl.float32)
        p = tl.max(tl.where(mask, tl.abs(z), 0.0), axis=0).to(tl.uint32, bitcast=True)
        p = ((p + 0x7FFF + ((p >> 16) & 1)) >> 16) << 16
        scale = tl.maximum(p.to(tl.float32, bitcast=True) * 0.002232142857142857, 1e-12)
        tl.store(qs_ptr + row, scale)
        rcp = tl.div_rn(scale * 0.0 + 1.0, scale)
        tl.store(q_ptr + off, _encode_e4m3(z, scale, rcp), mask=mask)


_silu_raw_off = False
_silu_triton_ok: bool | None = None
_silu_quant_ok: bool | None = None


def _silu_quantize(mlp: Tensor, linear: FP8Linear):
    """(bytes, (rows, 1) scales) of silu(gate) * up of an interleaved bf16 mlp output as linear.quantize_input makes them
    from the bf16 product, or None (checked once against that path)."""
    global _silu_quant_ok
    k = mlp.shape[1] // 2
    if _triton is None or _silu_quant_ok is False or not (8192 < k <= 9216) or k % 256 or mlp.shape[0] % ROW_ALIGNMENT or k != linear.in_features:
        return None
    def run(t):
        q = torch.empty(t.shape[0], k, dtype=torch.uint8, device=t.device)
        sc = torch.empty(t.shape[0], 1, dtype=torch.float32, device=t.device)
        _silu_quantize_kernel[(t.shape[0],)](t.view(torch.int32), q, sc, K=k, TAIL=triton_pow2(k - 8192), num_warps=8, enable_fp_fusion=False)
        return q.view(linear.weight.dtype), sc
    if _silu_quant_ok is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            g = torch.Generator(device=mlp.device).manual_seed(11)
            probe = (torch.randn(256, 2 * k, device=mlp.device, generator=g)
                     * torch.pow(10.0, 6.0 * torch.rand(256, 2 * k, device=mlp.device, generator=g) - 3.0)).to(torch.bfloat16)
            ok = True
            for case in (mlp, probe):
                want_q, want_s = linear.quantize_input(_silu_mul_pair(case.view(torch.int32)).view(torch.float32).to(torch.bfloat16))
                got_q, got_s = run(case)
                ok = ok and bool((want_q.view(torch.uint8) == got_q.view(torch.uint8)).all()) and bool((want_s.view(torch.int32) == got_s.view(torch.int32)).all())
        except Exception as error:
            ok = False
            print(f"Triton silu_quantize disabled: {error!r}", flush=True)
        _silu_quant_ok = ok
        if not ok:
            return None
    return run(mlp)


def _silu_quantize_raw(raw: Tensor, row_scale: Tensor, linear: FP8Linear, mlp_in: FP8Linear):
    """_silu_quantize of the unit-scale product `raw` of mlp_in (scales row_scale and mlp_in.weight_scale), or None.
    raw may be the last columns of a wider buffer."""
    k = raw.shape[1] // 2
    if _triton is None or not (8192 < k <= 9216) or k % 256 or k != linear.in_features or raw.stride(1) != 1 or raw.stride(0) % 2:
        return None
    q = torch.empty(raw.shape[0], k, dtype=torch.uint8, device=raw.device)
    sc = torch.empty(raw.shape[0], 1, dtype=torch.float32, device=raw.device)
    if getattr(mlp_in, "_pair_scales", None) is None:
        mlp_in._pair_scales = (mlp_in.weight_scale[0::2].contiguous(), mlp_in.weight_scale[1::2].contiguous())
    pairs = raw.view(torch.int32)
    _silu_quantize_raw_kernel[(raw.shape[0],)](pairs, row_scale, *mlp_in._pair_scales, q, sc, pairs.stride(0), K=k,
                                               TAIL=triton_pow2(k - 8192), num_warps=SILU_WARPS, enable_fp_fusion=False)
    return q.view(linear.weight.dtype), sc


_quack_ok: bool | None = None
_quack_mod = None
_quack_cfg = None


def _quack_hidden(q: Tensor, row_scale: Tensor, mlp_in: FP8Linear) -> Tensor | None:
    """silu(gate) * up of the mlp_in product of the quantized rows q as bf16, made by one CuTe-DSL GEMM whose epilogue
    applies the row and column scales and the SwiGLU, or None (checked once against the raw path)."""
    global _quack_ok, _quack_mod, _quack_cfg
    if _quack_ok is False or not q.is_cuda:
        return None
    if _quack_ok is None and torch.cuda.is_current_stream_capturing():
        return None
    def run():
        out = torch.empty(q.shape[0], mlp_in.out_features // 2, dtype=torch.bfloat16, device=q.device)
        epi = _epilogues() if SMALL_TILES and q.shape[0] < 1024 else None
        config = epi.hidden_config(q.shape[0]) if epi else _quack_cfg
        _quack_mod(q, mlp_in.weight.T, None, out={"mAuxOut": out}, store_d=False, config=config, tuned=False,
                   dynamic_scheduler=False, mColVecBroadcast=row_scale.view(-1), mRowVecBroadcast=mlp_in.weight_scale)
        return out
    if _quack_ok is None:
        try:
            from quack.epilogue.library import norm_act_mod
            from quack.gemm_config import GemmConfig
            _quack_mod = norm_act_mod("swiglu", gated=True, has_c=False, has_rowvec=True, has_colvec=True)
            _quack_cfg = GemmConfig(tile_m=256, tile_n=256, cluster_m=2, cluster_n=1, pingpong=False, device_capacity=10)
            got = run()
            raw = mlp_in.forward_raw(q).float() * row_scale * mlp_in.weight_scale[None, :]
            want = F.silu(raw[:, 0::2]) * raw[:, 1::2]
            ok = bool(((got.float() - want).abs().mean() <= 2e-2 * want.abs().mean()).item())
        except Exception as error:
            ok = False
            print(f"quack mlp_in disabled: {error!r}", flush=True)
        _quack_ok = ok
        if not ok:
            return None
        return got
    return run()


# Up to this many rows q and k are the halves of one (rows, 2 * hidden) product: one GEMM on the merged weight is faster
# than two, and cuDNN attention reads the halves as fast as two buffers. Above (the 4 MP kinds) two GEMMs are as fast.
QK_MERGED_ROWS = 12288
V_QUACK_ROWS = 2048  # from this many rows the v product is faster with the scale epilogue than as a row-wise scaled GEMM
_epi = None  # flux3.epilogues, or False when it cannot be imported
_qk_checked: dict[tuple, bool] = {}
_v_checked: bool | None = None
_rope_tables: list[tuple[Tensor, Tensor]] = []
# From this many rows the gated residual is faster inside the attn_out and mlp_out GEMMs than as a kernel after them.
RES_QUACK_ROWS = 2048
_res_checked: dict[tuple[int, int], bool] = {}  # by the count of segments and the tile width
_res_masks: dict[tuple, tuple[Tensor, ...]] = {}
_res_gates: list[tuple[Tensor, Tensor]] = []
_qk_off = _v_off = _pad_off = _glue_off = _res_off = False
_slots_off = False  # True: every step computes its text blocks and its modulation itself
FEW_ROWS = 1024  # under this many rows an FP8 block runs as Block._forward_few (from 1024 rows forward is as fast)
MERGED_ROWS = 1024  # under this many rows Block._forward_few makes q, k, v and mlp_in as raw GEMMs on the stacked weights
FORK = True  # Block._forward_few runs the MLP branch on a second stream
CUDA_FEW = True  # Block._forward_few makes q, k, v from the raw product with the CUDA kernel of quant_cuda (else the Triton one)
SPLIT_FEW = True  # Block._forward_few runs two GEMMs, q/k/v and mlp_in, in place of one
CHAIN_FEW = True  # Block._forward_few makes the quantized input of the next block in its residual kernel
CHAIN_WARPS = 16  # the warps of a row of that kernel (4: 39.8 ms for 16 steps of kind 12, 8: 39.5, 16: 39.2, 32: 39.9)
SILU_WARPS = 32  # the warps of a row of _silu_quantize_raw_kernel (8: 38.4 ms for 16 steps of kind 12, 16: 38.7, 32: 37.5)
SMALL_TILES = True  # the tile shapes of epilogues.qk_config and hidden_config under 2048 rows
FA4_TOKENS = 3000  # from this many tokens the attention of an FP8 block is FlashAttention 4 (see _attention)
SPLIT_REST = True  # the query rows past the last whole tile as a call of their own when that saves a round (_attention_cut)
REST_ROWS = 640  # at most this many rows in that call (1104 rows of 4176 as a call of their own gain nothing)
REST_SPLITS = 0  # the CTAs of a head that share the keys in that call (0: FA4 chooses, 6 for 80-128 rows, 2-3 for 480-560)
REST_FORK = True  # that call runs on a second stream, beside the call on the whole tiles
SLOT_ROWS = 2560  # the text rows of one pass of DiT.schedule_table over the text blocks
BESIDE = True  # the quantizers of the hidden and of the attention run on a second stream, beside a GEMM (Block._forward_beside)
BESIDE_ROWS = 12288  # up to this many rows (from RES_QUACK_ROWS): nothing at 16512 rows, 4.5% slower steps at 1152


def _epilogues():
    global _epi
    if _epi is None:
        try:
            from . import epilogues
            _epi = epilogues
        except Exception as error:
            _epi = False
            print(f"quack epilogues disabled: {error!r}", flush=True)
    return _epi


def _rope_table(freqs: Tensor) -> Tensor:
    """The (L, 128) fp32 table of the (cos, sin) pairs of the rotations freqs (1, 1, L, 64, 2, 2), made once per freqs
    tensor (the last few are kept): every block of a stream gets the same one."""
    table = getattr(freqs, "table", None)  # DiT.invariants made it with the rotations
    if table is not None:
        return table
    for known, table in _rope_tables:
        if known is freqs:
            return table
    f = freqs[0, 0]
    table = torch.stack((f[..., 0, 0], f[..., 1, 0]), dim=-1).reshape(f.shape[0], -1).contiguous()
    _rope_tables.append((freqs, table))
    del _rope_tables[:-3]
    return table


def _quack_qk(block: "Block", q: Tensor, row_scale: Tensor, freqs: Tensor) -> tuple[Tensor, Tensor] | None:
    """rmsnorm_rope of the q and k products of the quantized rows q, each (1, heads, L, 128) bf16, made by CuTe-DSL
    GEMMs whose epilogue applies the row and column scales, the per-head norm and the rotation to the fp32 accumulator,
    or None (each kernel is checked once against the raw path)."""
    m, heads, weight = q.shape[0], block.heads, block.qk_weight
    if _qk_off or weight is None or not q.is_cuda or weight.device != q.device or freqs.shape[2] != m:
        return None
    epi = _epilogues()
    if not epi:
        return None
    config = epi.qk_config(m) if SMALL_TILES else (epi.WIDE if m >= 1024 else epi.NARROW)
    merged, wide = m <= QK_MERGED_ROWS, config  # each config is checked once
    known = _qk_checked.get((merged, wide))
    if known is False or (known is None and torch.cuda.is_current_stream_capturing()):
        return None
    n = weight.shape[0] // 2

    def run():
        table, rows = _rope_table(freqs), row_scale.view(-1)
        if merged:
            out = torch.empty(m, 2 * n, dtype=torch.bfloat16, device=q.device)
            epi.qk_norm_rope(q, weight.T, None, out={"D": out}, config=config, tuned=False, dynamic_scheduler=False,
                             tab=table, qk=128, w=block.qk_norm, rs=rows, sw=block.qk_scale)
            halves = out.view(1, m, 2, heads, 128)
            return halves[:, :, 0].transpose(1, 2), halves[:, :, 1].transpose(1, 2)
        outs = []
        for i in range(2):
            out = torch.empty(m, n, dtype=torch.bfloat16, device=q.device)
            epi.qk_norm_rope(q, weight[i * n:(i + 1) * n].T, None, out={"D": out}, config=config, tuned=False,
                             dynamic_scheduler=False, tab=table, qk=128, w=block.qk_norm[i * n:(i + 1) * n], rs=rows,
                             sw=block.qk_scale[i * n:(i + 1) * n])
            outs.append(out.view(1, m, heads, 128).transpose(1, 2))
        return outs[0], outs[1]
    if known is None:
        try:
            got = run()
            ok = True
            for i, (linear, norm) in enumerate(((block.q_proj, block.norm.query_norm), (block.k_proj, block.norm.key_norm))):
                want = rmsnorm_rope_raw(linear.forward_raw(q), row_scale, linear.weight_scale, norm.scale, freqs, heads).float()
                ok = ok and bool(((got[i].float() - want).abs().mean() <= 1e-2 * want.abs().mean()).item())
        except Exception as error:
            ok = False
            print(f"quack q/k disabled for {m} rows: {error!r}", flush=True)
        _qk_checked[(merged, wide)] = ok
        return got if ok else None
    return run()


def _quack_v(q: Tensor, row_scale: Tensor, linear: FP8Linear) -> Tensor | None:
    """The scaled bf16 product of the quantized rows q and the weight of the FP8 linear, by a CuTe-DSL GEMM whose
    epilogue applies both scales, or None (checked once against the row-wise scaled GEMM)."""
    global _v_checked
    if _v_off or _v_checked is False or not q.is_cuda or q.shape[0] < V_QUACK_ROWS:
        return None
    if _v_checked is None and torch.cuda.is_current_stream_capturing():
        return None
    epi = _epilogues()
    if not epi:
        return None

    def run():
        out = torch.empty(q.shape[0], linear.out_features, dtype=torch.bfloat16, device=q.device)
        epi.scaled(q, linear.weight.T, None, out={"D": out}, config=epi.WIDE, tuned=False, dynamic_scheduler=False,
                   rs=row_scale.view(-1), sw=linear.weight_scale)
        return out
    if _v_checked is None:
        try:
            got = run()
            want = torch._scaled_mm(q, linear.weight.T, row_scale, linear.weight_scale[None, :].contiguous(),
                                    out_dtype=torch.bfloat16, use_fast_accum=True)
            ok = bool(((got.view(torch.int16) != want.view(torch.int16)).float().mean() <= 1e-4).item())
        except Exception as error:
            ok = False
            print(f"quack v disabled: {error!r}", flush=True)
        _v_checked = ok
        return got if ok else None
    return run()


def _residual_plan(x: Tensor, compact: tuple) -> tuple | None:
    """(config, operands, key of _res_checked) of the two gated GEMMs of _quack_residual on x, or None when they do
    not run for it."""
    gate, segs = compact[2], compact[3]
    m, terms = x.shape[0], gate.shape[0]
    epi = _epilogues()
    if _res_off or not epi or m < RES_QUACK_ROWS or not 1 <= terms <= 3:
        return None
    config = epi.gated_config(m, x.shape[1], torch.cuda.get_device_properties(x.device).multi_processor_count)
    checked = (terms, config.tile_n)
    known = _res_checked.get(checked)
    key = (m, segs, x.device)
    masks = _res_masks.get(key)
    if known is False or ((known is None or masks is None) and torch.cuda.is_current_stream_capturing()):
        return None
    if masks is None:  # the 0/1 column of each segment, made in an eager call
        r = torch.arange(m, device=x.device)
        index = (r >= segs[0]).long() + (r >= segs[1]).long() + (r >= segs[2]).long()
        masks = _res_masks[key] = tuple((index == j).float() for j in range(terms))
    rows = next((made for seen, made in _res_gates if seen is gate), None)
    if rows is None:  # every block of a stream gets the same gate: its fp32 rows are made once
        rows = gate.float().contiguous()
        _res_gates.append((gate, rows))
        del _res_gates[:-2]
    ops = {f"g{j + 1}": rows[j] for j in range(terms)}
    if terms > 1:
        ops.update({f"m{j + 1}": masks[j] for j in range(terms)})
    return config, ops, checked


def _residual_term(x: Tensor, pair: tuple[Tensor, Tensor], linear: FP8Linear, plan: tuple) -> None:
    """x += gate * (the scaled product of the quantized pair and the weight of the linear), by one gated GEMM."""
    config, ops, checked = plan
    _epi.GATED[checked[0]](
        pair[0], linear.weight.T, None, out={"D": x}, add_to_output=True, config=config, tuned=False,
        dynamic_scheduler=False, rs=pair[1].view(-1), sw=linear.weight_scale, **ops)


def _quack_residual(x: Tensor, compact: tuple, attn: tuple[Tensor, Tensor], hidden: tuple[Tensor, Tensor],
                    attn_out: FP8Linear, mlp_out: FP8Linear) -> bool:
    """x + gate * (attn_out + mlp_out) written into x: each of the two CuTe-DSL GEMMs on the quantized pairs attn and
    hidden applies the row and column scales and the gate of compact to its fp32 accumulator and adds the bf16 result
    to x in its store. x is rounded after each of the two terms, where the kernel after two raw GEMMs rounds their sum:
    the first use of each kernel must be as close to the fp32 sum as that kernel is. False when not run."""
    plan = _residual_plan(x, compact)
    if plan is None:
        return False
    gate, segs = compact[2], compact[3]
    m, checked = x.shape[0], plan[2]
    known = _res_checked.get(checked)

    def run():
        _residual_term(x, attn, attn_out, plan)
        _residual_term(x, hidden, mlp_out, plan)
    if known is None:
        before = x.clone()
        try:
            masks, rows = _res_masks[m, segs, x.device], next(made for seen, made in _res_gates if seen is gate)
            a_raw, b_raw = attn_out.forward_raw(attn[0]), mlp_out.forward_raw(hidden[0])
            want = torch.empty_like(x)
            _gated_residual_raw_kernel[(m, x.shape[1] // 1024)](
                x, gate, a_raw, b_raw, attn[1], hidden[1], attn_out.weight_scale, mlp_out.weight_scale, want,
                gate.stride(0), *segs, K=x.shape[1], BLOCK=1024, num_warps=4, enable_fp_fusion=False)
            full = sum(k[:, None] * g[None, :] for k, g in zip(masks, rows))
            exact = x.float() + full * (a_raw.float() * attn[1] * attn_out.weight_scale
                                        + b_raw.float() * hidden[1] * mlp_out.weight_scale)
            run()
            ok = bool(((x.float() - exact).abs().mean() <= 2.0 * (want.float() - exact).abs().mean()).item())
        except Exception as error:
            ok = False
            print(f"quack gated residual disabled: {error!r}", flush=True)
        _res_checked[checked] = ok
        if not ok:
            x.copy_(before)
        return ok
    run()
    return True


def triton_pow2(n: int) -> int:
    return 1 << (n - 1).bit_length()


def _silu_mul_bf16(mlp: Tensor) -> Tensor | None:
    """silu(gate_in) * up of an interleaved bf16 (rows, 2n) mlp output as bf16 (rows, n), or None when the Triton kernel
    is not available or (checked once, on random pairs and on this input) differs from the jiterator kernel."""
    global _silu_triton_ok
    if _triton is None or _silu_triton_ok is False:
        return None
    def run(t):
        out = torch.empty(t.shape[0], t.shape[1] // 2, dtype=torch.bfloat16, device=t.device)
        n = out.numel()
        _silu_mul_bf16_kernel[(-(-n // 1024),)](t.view(torch.int32), out, n, BLOCK=1024, num_warps=4, enable_fp_fusion=False)
        return out
    if _silu_triton_ok is None:
        if torch.cuda.is_current_stream_capturing():
            return None
        try:
            g = torch.Generator(device=mlp.device).manual_seed(7)
            probe = (torch.randn(256, 2048, device=mlp.device, generator=g)
                     * torch.pow(10.0, 6.0 * torch.rand(256, 2048, device=mlp.device, generator=g) - 3.0)).to(torch.bfloat16)
            ok = True
            for case in (mlp, probe):
                want = _silu_mul_pair(case.view(torch.int32)).view(torch.float32)
                got = run(case).float()
                ok = ok and bool((want.view(torch.int32) == got.view(torch.int32)).all())
        except Exception as error:
            ok = False
            print(f"Triton silu_mul disabled: {error!r}", flush=True)
        _silu_triton_ok = ok
        if not ok:
            return None
    return run(mlp)


if _triton is not None:
    # _norm_rope_fused_kernel for q and k at once, read where one GEMM on the stacked weights of a bf16 block wrote
    # them: row pos of a bf16 buffer with `stride` int32 per row holds the H heads of q, then the H heads of k. s holds
    # the QK-norm weight of q, then that of k. The result is (rows, 2 H, P) int32: q and k of a row side by side.
    @_triton.jit
    def _qk_norm_rope_kernel(w_ptr, s_ptr, f_ptr, out_ptr, stride, H, HP: tl.constexpr, P: tl.constexpr):
        pos = tl.program_id(0)
        first = tl.program_id(1) * HP
        hh = (first + tl.arange(0, HP))[:, None]
        pp = tl.arange(0, P)[None, :]
        w = tl.load(w_ptr + pos * stride + hh * P + pp).to(tl.uint32, bitcast=True)
        sb = s_ptr + (first // H) * (2 * P)
        s0 = tl.load(sb + pp * 2)
        s1 = tl.load(sb + pp * 2 + 1)
        fb = f_ptr + pos * P * 4 + pp * 4
        f00, f01, f10, f11 = tl.load(fb), tl.load(fb + 1), tl.load(fb + 2), tl.load(fb + 3)
        x0 = (w << 16).to(tl.float32, bitcast=True)
        x1 = (w & 0xFFFF0000).to(tl.float32, bitcast=True)
        q0 = tl.reshape(x0 * x0, [HP, P // 2, 2])
        q1 = tl.reshape(x1 * x1, [HP, P // 2, 2])
        a, c = tl.split(q0)
        b, d = tl.split(q1)
        t = ((a + b) + c) + d  # (HP, 32): lane l holds elements 4l .. 4l + 3
        t = tl.reshape(t, [HP, 2, 16])
        t = tl.permute(t, (0, 2, 1))
        lo, hi = tl.split(t)
        t = lo + hi
        t = tl.reshape(t, [HP, 2, 8])
        t = tl.permute(t, (0, 2, 1))
        lo, hi = tl.split(t)
        t = lo + hi
        t = tl.reshape(t, [HP, 2, 4])
        t = tl.permute(t, (0, 2, 1))
        lo, hi = tl.split(t)
        t = lo + hi
        t = tl.reshape(t, [HP, 2, 2])
        t = tl.permute(t, (0, 2, 1))
        lo, hi = tl.split(t)
        t = lo + hi
        t = tl.reshape(t, [HP, 2, 1])
        t = tl.permute(t, (0, 2, 1))
        lo, hi = tl.split(t)
        t = lo + hi  # (HP, 1)
        r = tl.math.rsqrt(t * 0.0078125 + 1e-6)
        a = (x0 * r) * s0
        b = (x1 * r) * s1
        o0 = f00 * a + f01 * b
        o1 = f10 * a + f11 * b
        lo = o0.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        hi = o1.to(tl.bfloat16).to(tl.uint16, bitcast=True).to(tl.uint32)
        tl.store(out_ptr + pos * (2 * H * P) + hh * P + pp, (lo | (hi << 16)).to(tl.int32, bitcast=True))

    # silu(gate_in) * up as the bf16 kernels of aten::silu and aten::mul give it (the silu rounded to bf16, then the
    # product), for gate_in and up at two places of a bf16 buffer whose rows are g_stride and u_stride apart.
    @_triton.jit
    def _silu_mul_rows_kernel(g_ptr, u_ptr, out_ptr, g_stride, u_stride, K: tl.constexpr, BLOCK: tl.constexpr):
        row = tl.program_id(0).to(tl.int64)
        cols = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        x = tl.load(g_ptr + row * g_stride + cols).to(tl.float32)
        y = tl.load(u_ptr + row * u_stride + cols).to(tl.float32)
        s = tl.fdiv(x, 1.0 + tl.exp(-x)).to(tl.bfloat16).to(tl.float32)
        tl.store(out_ptr + row * K + cols, (s * y).to(tl.bfloat16))


_side_streams: dict = {}


def _side_stream(device) -> torch.cuda.Stream:
    """The second stream of a device, for the branch of a block that runs beside its main one."""
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    if index not in _side_streams:
        _side_streams[index] = torch.cuda.Stream(device=index)
    return _side_streams[index]


class Block(nn.Module):
    def __init__(self, hidden: int, heads: int, mlp_ratio: float):
        super().__init__()
        self.heads = heads
        mlp_hidden = int(hidden * mlp_ratio)
        self.q_proj = nn.Linear(hidden, hidden, bias=False)
        self.k_proj = nn.Linear(hidden, hidden, bias=False)
        self.v_proj = nn.Linear(hidden, hidden, bias=False)
        self.mlp_in = nn.Linear(hidden, mlp_hidden * 2, bias=False)
        self.attn_out = nn.Linear(hidden, hidden, bias=False)
        self.mlp_out = nn.Linear(mlp_hidden, hidden, bias=False)
        self.norm = QKNorm(hidden // heads)
        self.mlp_interleaved = False  # mlp_in rows reordered to (gate_in[0], up[0], gate_in[1], up[1], ...)
        for name in ("qk_weight", "qk_scale", "qk_norm", "in_weight", "in_norm", "fp8_weight", "fp8_scale"):
            self.register_buffer(name, None, persistent=False)  # see merge_qk, merge_in and merge_fp8

    def merge_qk(self) -> None:
        """Stores the FP8 weights of q_proj and k_proj as the halves of one (2 * hidden, hidden) weight, which the two
        linears then view, with their column scales and their QK-norm weights (repeated per head) as one fp32 row
        each: one GEMM on the same quantized input makes both products."""
        q, k = self.q_proj, self.k_proj
        if (self.qk_weight is not None or not (isinstance(q, FP8Linear) and isinstance(k, FP8Linear))
                or q.weight.shape != k.weight.shape or q.out_features != self.heads * 128):
            return
        n = q.out_features
        self.qk_weight = torch.cat((q.weight.view(torch.uint8), k.weight.view(torch.uint8))).view(q.weight.dtype)
        q.weight, k.weight = self.qk_weight[:n], self.qk_weight[n:]
        self.qk_scale = torch.cat((q.weight_scale, k.weight_scale)).float().contiguous()
        norms = (self.norm.query_norm.scale, self.norm.key_norm.scale)
        self.qk_norm = torch.cat([s.detach().float().repeat(self.heads) for s in norms]).contiguous()

    def merge_fp8(self) -> None:
        """After merge_qk and interleave_mlp: stores the FP8 weights of q_proj, k_proj, v_proj and mlp_in as one
        (9 * hidden, hidden) weight, which the four linears and qk_weight then view, with their column scales as one
        fp32 row: one GEMM on the quantized input makes the four unit-scale products (see _forward_few)."""
        linears = (self.q_proj, self.k_proj, self.v_proj, self.mlp_in)
        n = self.heads * 128
        if (self.fp8_weight is not None or self.qk_weight is None or not self.mlp_interleaved
                or not all(isinstance(p, FP8Linear) for p in linears) or self.v_proj.out_features != n
                or self.v_proj.weight.shape[1] != self.qk_weight.shape[1] or self.mlp_in.weight.shape[1] != self.qk_weight.shape[1]):
            return
        dtype = self.qk_weight.dtype
        self.fp8_weight = torch.cat([t.view(torch.uint8) for t in (self.qk_weight, self.v_proj.weight, self.mlp_in.weight)]).view(dtype)
        self.qk_weight = self.fp8_weight[:2 * n]
        self.q_proj.weight, self.k_proj.weight = self.fp8_weight[:n], self.fp8_weight[n:2 * n]
        self.v_proj.weight, self.mlp_in.weight = self.fp8_weight[2 * n:3 * n], self.fp8_weight[3 * n:]
        self.fp8_scale = torch.cat([p.weight_scale for p in linears]).float().contiguous()

    def _forward_few(self, x: Tensor, shared: tuple[Tensor, Tensor], freqs: Tensor, end: int, compact: tuple,
                     chain: bool = False) -> Tensor | None:
        """forward of an FP8 block on few rows (under FEW_ROWS), where a kernel takes about as long whatever its size
        and the count of kernels in a row sets the time. shared is the quantized modulated input, end the count of
        tokens that attend. Under MERGED_ROWS rows two GEMMs on merge_fp8's weight give the unit-scale bf16 products
        of q, k, v and of mlp_in; one kernel makes q and k (normed and rotated) and v from the first and one the
        quantized silu(gate) * up from the second, each with the row scales shared[1] and the column scales. From
        MERGED_ROWS rows the projections are those of forward, mlp_in first. With FORK the MLP branch (its GEMM, the
        quantizer of the hidden and mlp_out) runs on a second stream beside q, k, v, the attention and attn_out, and
        joins before the gated residual. With chain the result goes to a block with the same modulation rows: the
        residual kernel then makes that block's quantized input too and leaves it on the result as `.shared`. None
        when not run."""
        q8, row_scale = shared
        m, heads = x.shape[0], self.heads
        n = heads * 128
        merged = m < MERGED_ROWS and self.fp8_weight is not None and 8192 < self.mlp_out.in_features <= 9216
        if freqs.shape != (1, 1, m, 64, 2, 2) or not freqs.is_contiguous() or not (merged or m >= MERGED_ROWS):
            return None
        cuda = _fp8._cuda if CUDA_FEW and heads == 24 else None
        if merged:
            one = _fp8._unit_scale(q8.device)
            product = lambda weight: torch._scaled_mm(q8, weight.T, one, one, out_dtype=torch.bfloat16, use_fast_accum=True)
            # two GEMMs (q, k, v and mlp_in) take less time than one, and the second belongs to the MLP branch
            raw = product(self.fp8_weight[:3 * n] if SPLIT_FEW else self.fp8_weight)
            quantize = lambda: _silu_quantize_raw(product(self.fp8_weight[3 * n:]) if SPLIT_FEW else raw[:, 3 * n:],
                                                  row_scale, self.mlp_out, self.mlp_in)
        else:
            pre = _quack_hidden(q8, row_scale, self.mlp_in)
            if pre is None:
                return None
            quantize = lambda: self.mlp_out.quantize_input(pre)

        def mlp():
            hidden = quantize()
            return hidden, self.mlp_out.forward_raw(hidden[0])
        side = _side_stream(x.device) if FORK else None
        if side is not None:  # every tensor that the side stream reads or writes lives until the join below
            main = torch.cuda.current_stream(x.device)
            forked = torch.cuda.Event()
            forked.record(main)
            side.wait_event(forked)
            with torch.cuda.stream(side):
                hidden, b_raw = mlp()
                joined = torch.cuda.Event()
                joined.record(side)
        if merged:
            packed = torch.empty(m, 3 * heads, 64, dtype=torch.int32, device=x.device)
            if cuda is not None:
                cuda.qkv_raw(raw, row_scale, self.fp8_scale, self.qk_norm, freqs, packed, raw.stride(0))
            else:
                _qkv_raw_kernel[(m, 3 * heads // 4)](raw.view(torch.int32), row_scale, self.fp8_scale, self.qk_norm, freqs, packed,
                                                     raw.shape[1] // 2, heads, HP=4, P=64, num_warps=1, enable_fp_fusion=False)
            thirds = packed.view(torch.bfloat16).view(1, m, 3, heads, 128)
            q, k, v = (thirds[:, :, i].transpose(1, 2) for i in range(3))
        else:
            v_raw = _quack_v(q8, row_scale, self.v_proj)
            if v_raw is None:
                v_raw = self.v_proj(x, shared)
            v = v_raw.view(1, m, heads, 128).transpose(1, 2)
            qk = _quack_qk(self, q8, row_scale, freqs)
            if qk is not None:
                q, k = qk
            else:
                q = rmsnorm_rope_raw(self.q_proj.forward_raw(q8), row_scale, self.q_proj.weight_scale,
                                     self.norm.query_norm.scale, freqs, heads)
                k = rmsnorm_rope_raw(self.k_proj.forward_raw(q8), row_scale, self.k_proj.weight_scale,
                                     self.norm.key_norm.scale, freqs, heads)
        chunk = _attention(q[:, :, :end], k[:, :, :end], v[:, :, :end])
        attn = quantize_heads(chunk, m)
        a_raw = self.attn_out.forward_raw(attn[0])
        if side is None:
            hidden, b_raw = mlp()
        else:
            main.wait_event(joined)
        out = torch.empty_like(x)
        gate, k = compact[2], x.shape[1]
        if (chain and CHAIN_FEW and compact[0].dtype == compact[1].dtype == torch.bfloat16
                and compact[0].shape[1] == compact[1].shape[1] == k and compact[0].stride(1) == compact[1].stride(1) == 1):
            quantized = torch.empty((m, k), dtype=torch.uint8, device=x.device)
            scales = torch.empty((m, 1), dtype=torch.float32, device=x.device)
            _residual_ln_quantize_kernel[(m,)](
                x, gate, a_raw, b_raw, attn[1], hidden[1], self.attn_out.weight_scale, self.mlp_out.weight_scale, out,
                compact[0], compact[1], quantized, scales, gate.stride(0), compact[0].stride(0), compact[1].stride(0), 1e-6,
                *compact[3], K=k, P=_triton.next_power_of_2(k), num_warps=CHAIN_WARPS, enable_fp_fusion=False)
            out.shared = (quantized.view(_fp8.FP8), scales)
            return out
        _gated_residual_raw_kernel[(m, k // 1024)](
            x, gate, a_raw, b_raw, attn[1], hidden[1], self.attn_out.weight_scale, self.mlp_out.weight_scale, out,
            gate.stride(0), *compact[3], K=k, BLOCK=1024, num_warps=4, enable_fp_fusion=False)
        return out

    def _forward_beside(self, x: Tensor, shared: tuple[Tensor, Tensor], freqs: Tensor, end: int, compact: tuple) -> Tensor | None:
        """forward of an FP8 block on RES_QUACK_ROWS to BESIDE_ROWS rows, written into x, with its two row quantizers
        on a second stream, each beside a GEMM of the first: a quantizer reads and writes at the rate of the memory
        and leaves the tensor cores idle, a GEMM does the reverse. The order is v, mlp_in, then q/k beside the
        quantizer of the hidden, the attention, then mlp_out beside the quantizer of the attention result, then
        attn_out: x takes the term of mlp_out before that of attn_out. In 2 s loops of 16 steps at the power limit of
        the B200: 0.6-1.2% less at 4112 to 4256 rows, 0.8% at 6272, 0.7% at 8320, 1.3% at 4736 with 640 text tokens,
        nothing at 16512 rows. (The quantizer of the hidden alone: 0.5-0.6%. The same order at 1152 rows, with the
        kernels of forward: 4.5% more. A GEMM beside a GEMM, the whole MLP branch beside the attention branch,
        FlashAttention 4 with its stealing scheduler: nothing, or slower.) None when not run: every kernel must have
        passed its first check, in an eager call."""
        q8, row_scale = shared
        m, heads = x.shape[0], self.heads
        plan = _residual_plan(x, compact)
        epi = _epilogues()
        if (plan is None or _res_checked.get(plan[2]) is not True or _quack_ok is not True or _v_checked is not True
                or _qk_off or _v_off or self.qk_weight is None or m < V_QUACK_ROWS or freqs.shape[2] != m
                or _qk_checked.get((m <= QK_MERGED_ROWS, epi.qk_config(m) if SMALL_TILES else epi.WIDE)) is not True
                or _fp8._cuda_ok.get("rows") is not True or _fp8._cuda_ok.get("heads") is not True
                or self.mlp_out.in_features != 9216 or _fp8._fused_checked.get(9216) is not True):
            return None
        side, main = _side_stream(x.device), torch.cuda.current_stream(x.device)

        def beside(work):  # work() on the second stream from here on: its result and the event of its end
            forked = torch.cuda.Event()
            forked.record(main)
            side.wait_event(forked)
            with torch.cuda.stream(side):
                made = work()
                done = torch.cuda.Event()
                done.record(side)
            return made, done
        # every tensor that the second stream reads or writes lives until the wait for its event
        v = _quack_v(q8, row_scale, self.v_proj).view(1, m, heads, 128).transpose(1, 2)
        pre = _quack_hidden(q8, row_scale, self.mlp_in)
        hidden, rows_done = beside(lambda: self.mlp_out.quantize_input(pre))
        q, k = _quack_qk(self, q8, row_scale, freqs)
        chunk = _attention(q[:, :, :end], k[:, :, :end], v[:, :, :end])
        main.wait_event(rows_done)
        attn, heads_done = beside(lambda: quantize_heads(chunk, m))
        _residual_term(x, hidden, self.mlp_out, plan)
        main.wait_event(heads_done)
        _residual_term(x, attn, self.attn_out, plan)
        return x

    def merge_in(self) -> None:
        """Stores the bf16 weights of q_proj, k_proj, v_proj and mlp_in of a block of plain linears (the text blocks) as
        one (5 * hidden + ..., hidden) weight, which the four linears then view, and the two QK-norm weights as one
        (2, 64, 2) fp32 table: one GEMM on the modulated input makes the four products (see _forward_bf16)."""
        linears = (self.q_proj, self.k_proj, self.v_proj, self.mlp_in)
        if (self.in_weight is not None or any(type(p) is not nn.Linear or p.bias is not None for p in linears)
                or any(p.weight.dtype != torch.bfloat16 or not p.weight.is_cuda or p.in_features != self.q_proj.in_features
                       for p in linears)
                or not self.q_proj.out_features == self.k_proj.out_features == self.v_proj.out_features == self.heads * 128
                or self.mlp_in.out_features % 2048):
            return
        self.in_weight = torch.cat([p.weight.detach() for p in linears])
        start = 0
        for p in linears:
            p.weight = nn.Parameter(self.in_weight[start:start + p.out_features], requires_grad=False)
            start += p.out_features
        norms = (self.norm.query_norm.scale, self.norm.key_norm.scale)
        self.in_norm = torch.stack([n.detach().float().reshape(64, 2) for n in norms]).contiguous()

    def _forward_bf16(self, x: Tensor, freqs: Tensor, bounds: list[tuple[int, int]], mod) -> Tensor | None:
        """forward of a block of bf16 linears on one sample, with the kernels between its GEMMs fused: the layer norm
        with its modulation as one kernel that writes bf16, one GEMM for q, k, v and mlp_in (merge_in), the QK-norm
        and the rotation of q and k as one kernel, silu(gate_in) * up as one, the gated residual as one. Each gives the
        bits of the kernels it replaces. None when not run; the first call of a block on a row count is an eager one
        and compares the result with that of the separate kernels."""
        global _txt_off
        rows, k = x.shape[0], x.shape[-1]
        if (_txt_off or _triton is None or self.in_weight is None or not x.is_cuda or x.dim() != 2 or rows == 0
                or x.dtype != torch.bfloat16 or not x.is_contiguous() or k != self.in_weight.shape[1] or k % 1024
                or len(bounds) != 1 or bounds[0] != (0, rows)
                or type(self.attn_out) is not nn.Linear or type(self.mlp_out) is not nn.Linear
                or self.attn_out.weight.dtype != torch.bfloat16 or self.mlp_out.weight.dtype != torch.bfloat16
                or freqs.shape != (1, 1, rows, 64, 2, 2) or freqs.dtype != torch.float32 or not freqs.is_contiguous()):
            return None
        checked = self.__dict__.setdefault("_bf16_checked", {})
        known = checked.get(rows)
        if known is False or (known is None and torch.cuda.is_current_stream_capturing()):
            return None
        shift, scale, gate = mod.raw if isinstance(mod, LazyModulation) and mod.raw is not None else (mod[0], mod[1], mod[2])
        if gate.shape != x.shape or gate.dtype != torch.bfloat16:
            return None

        def run() -> Tensor | None:
            x_mod = layernorm_modulate(x, shift, scale)
            if x_mod is None:
                return None
            heads, n = self.heads, self.heads * 128
            merged = F.linear(x_mod, self.in_weight)  # q, k, v, gate_in, up side by side
            packed = torch.empty(rows, 2 * heads, 64, dtype=torch.int32, device=x.device)
            _qk_norm_rope_kernel[(rows, 2 * heads // 4)](merged.view(torch.int32), self.in_norm, freqs[0, 0], packed,
                                                         merged.shape[1] // 2, heads, HP=4, P=64, num_warps=1,
                                                         enable_fp_fusion=False)
            halves = packed.view(torch.bfloat16).view(1, rows, 2, heads, 128)
            q, key = halves[:, :, 0].transpose(1, 2), halves[:, :, 1].transpose(1, 2)
            v = merged[:, 2 * n:3 * n].view(1, rows, heads, 128).transpose(1, 2)
            attn = packed_attention(q, key, v, bounds, None)
            gate_in, up = merged[:, 3 * n:].chunk(2, dim=-1)
            hidden = torch.empty(rows, up.shape[1], dtype=torch.bfloat16, device=x.device)
            _silu_mul_rows_kernel[(rows, up.shape[1] // 1024)](gate_in, up, hidden, gate_in.stride(0), up.stride(0),
                                                               K=up.shape[1], BLOCK=1024, num_warps=4, enable_fp_fusion=False)
            i16 = torch.int16
            return _gated_residual(x.view(i16), gate.view(i16), self.attn_out(attn).view(i16),
                                   self.mlp_out(hidden).view(i16)).view(torch.bfloat16)
        if known is None:
            ok = False
            try:
                got = run()
                if got is not None:
                    _txt_off = True
                    try:
                        want = self(x, freqs, bounds, mod)
                    finally:
                        _txt_off = False
                    differ = int((want.view(torch.int16) != got.view(torch.int16)).sum())
                    ok = differ == 0
                    if differ:
                        print(f"fused bf16 block not used on {rows} rows: {differ} of {want.numel()} values differ from "
                              f"the separate kernels", flush=True)
            except Exception as error:
                print(f"fused bf16 block disabled on {rows} rows: {error!r}", flush=True)
            checked[rows] = ok
            return got if ok else None
        return run()

    def forward_slots(self, x: Tensor, freqs: Tensor, slots: int, mod: Tensor, gate: Tensor) -> Tensor:
        """The kernels of _forward_bf16 on `slots` samples of the same length laid end to end, each with a modulation
        of its own: x (slots * T, K) bf16, freqs (slots * T, 64, 2, 2) fp32, mod (slots * T, 2 K) bf16 with the
        (shift | scale) of each row, gate (slots, 1, K) bf16. No token attends to a token of another slot."""
        rows, k = x.shape
        t, heads, n = rows // slots, self.heads, self.heads * 128
        x_mod = torch.empty_like(x)
        _fp8._cuda.ln_modulate(x, mod, mod[:, k:], x_mod, mod.stride(0), mod.stride(0), 1e-6)
        merged = F.linear(x_mod, self.in_weight)  # q, k, v, gate_in, up side by side
        packed = torch.empty(rows, 2 * heads, 64, dtype=torch.int32, device=x.device)
        _qk_norm_rope_kernel[(rows, 2 * heads // 4)](merged.view(torch.int32), self.in_norm, freqs, packed,
                                                     merged.shape[1] // 2, heads, HP=4, P=64, num_warps=SLOT_QK_WARPS,
                                                     enable_fp_fusion=False)
        halves = packed.view(torch.bfloat16).view(slots, t, 2, heads, 128)
        v = merged[:, 2 * n:3 * n].view(slots, t, heads, 128).transpose(1, 2)
        with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
            chunk = F.scaled_dot_product_attention(halves[:, :, 0].transpose(1, 2), halves[:, :, 1].transpose(1, 2), v)
        attn = torch.empty(rows, n, dtype=torch.bfloat16, device=x.device)
        attn.view(slots, t, heads, 128).copy_(chunk.transpose(1, 2))
        gate_in, up = merged[:, 3 * n:].chunk(2, dim=-1)
        hidden = torch.empty(rows, up.shape[1], dtype=torch.bfloat16, device=x.device)
        _silu_mul_rows_kernel[(rows, up.shape[1] // 1024)](gate_in, up, hidden, gate_in.stride(0), up.stride(0),
                                                           K=up.shape[1], BLOCK=1024, num_warps=SLOT_SILU_WARPS,
                                                           enable_fp_fusion=False)
        a, b = self.attn_out(attn), self.mlp_out(hidden)
        i16 = torch.int16
        view = lambda v: v.view(i16).view(slots, t, k)
        plain = lambda: _gated_residual(view(x), gate.view(i16), view(a), view(b)).view(torch.bfloat16).view(rows, k)
        known = _slots_residual_ok.get(k)
        if (not SLOT_RESIDUAL or known is False or k % 1024 or gate.stride(2) != 1 or a.shape != x.shape or b.shape != x.shape
                or not (a.is_contiguous() and b.is_contiguous()) or (known is None and torch.cuda.is_current_stream_capturing())):
            return plain()
        out = torch.empty_like(x)
        _gated_residual_slots_kernel[(rows, k // 1024)](x, gate, a, b, out, gate.stride(0), t, K=k, BLOCK=1024, num_warps=4,
                                                        enable_fp_fusion=False)
        if known is None:  # the first call, an eager one, compares the kernel with the jiterator kernel
            _slots_residual_ok[k] = bool(torch.equal(out.view(i16), plain().view(i16)))
            if not _slots_residual_ok[k]:
                print("Triton gated residual of the slots disabled: result differs from the jiterator kernel", flush=True)
                return plain()
        return out

    def interleave_mlp(self) -> None:
        """Reorders the rows of an FP8 mlp_in so that each (gate_in, up) pair of its output is adjacent: one int32 of
        the output is then one pair, and a contiguous kernel reads it. An output column does not depend on its place."""
        linear = self.mlp_in
        if self.mlp_interleaved or not isinstance(linear, FP8Linear):
            return
        n, k = linear.weight.shape
        linear.weight = linear.weight.view(torch.uint8).view(2, n // 2, k).transpose(0, 1).reshape(n, k).contiguous().view(linear.weight.dtype)
        linear.weight_scale = linear.weight_scale.view(2, n // 2).T.reshape(n).contiguous()
        self.mlp_interleaved = True

    def forward(self, x: Tensor, freqs: Tensor, bounds: list[tuple[int, int]], mod: tuple[Tensor, Tensor, Tensor], compact: tuple | None = None,
                own: bool = False, chain: bool = False) -> Tensor:
        """own: no one else reads x, so the result may be written into it. chain: the result goes straight to a block
        with the same compact modulation, which may then find its quantized input on it as `.shared`."""
        split = lambda t: t.reshape(1, t.shape[0], self.heads, -1).transpose(1, 2)  # L (H D) -> 1 H L D
        projections = (self.q_proj, self.k_proj, self.v_proj, self.mlp_in)
        if all(isinstance(p, FP8Linear) for p in projections) and x.shape[0] > 0:
            shared = getattr(x, "shared", None)  # left by the block before (_forward_few with chain)
            if shared is None or shared[0].shape != x.shape:
                shared = layernorm_modulation_quantize(x, mod, self.q_proj, compact)  # the four projections quantize the same input
            x_mod = x if shared is not None else layernorm_modulation(x, mod[1], mod[0], mod[3:])
            if shared is None:
                shared = self.q_proj.quantize_input(x_mod)
            raw_ok = (self.mlp_interleaved and _triton is not None and x.shape[0] % ROW_ALIGNMENT == 0 and shared[0].shape[0] == x.shape[0]
                      and self.mlp_in.out_features % 256 == 0 and self.mlp_in.in_features % 256 == 0 and x.is_cuda and not _silu_raw_off)
            if (raw_ok and compact is not None and x.shape[0] < FEW_ROWS and freqs.dtype == torch.float32
                    and len(bounds) == 1 and bounds[0][0] == 0 and bounds[0][1] > 0 and quantize_heads is not None
                    and isinstance(self.attn_out, FP8Linear) and isinstance(self.mlp_out, FP8Linear)
                    and self.mlp_out.in_features == self.mlp_in.out_features // 2 and x.dtype == torch.bfloat16
                    and x.is_contiguous() and x.shape[1] % 1024 == 0 and self.attn_out.in_features == self.heads * 128
                    and self.attn_out.out_features == self.mlp_out.out_features == x.shape[1]
                    and compact[2].stride(1) == 1 and compact[2].is_contiguous()):
                out = self._forward_few(x, shared, freqs, bounds[0][1], compact, chain)
                if out is not None:
                    return out
            if (BESIDE and raw_ok and own and compact is not None and RES_QUACK_ROWS <= x.shape[0] <= BESIDE_ROWS
                    and freqs.dtype == torch.float32 and freqs.shape[-3:] == (64, 2, 2) and freqs.is_contiguous()
                    and len(bounds) == 1 and bounds[0][0] == 0 and bounds[0][1] > 0 and quantize_heads is not None
                    and isinstance(self.attn_out, FP8Linear) and isinstance(self.mlp_out, FP8Linear)
                    and self.mlp_out.in_features == self.mlp_in.out_features // 2 and x.dtype == torch.bfloat16
                    and x.is_contiguous() and x.shape[1] % 1024 == 0 and self.attn_out.in_features == self.heads * 128
                    and self.q_proj.out_features == self.k_proj.out_features == self.v_proj.out_features == self.heads * 128
                    and self.attn_out.out_features == self.mlp_out.out_features == x.shape[1]
                    and compact[2].stride(1) == 1 and compact[2].is_contiguous()):
                out = self._forward_beside(x, shared, freqs, bounds[0][1], compact)
                if out is not None:
                    return out
            v_raw = _quack_v(shared[0], shared[1], self.v_proj) if raw_ok else None
            if v_raw is None:
                v_raw = self.v_proj(x_mod, shared)
            if raw_ok and self.q_proj.out_features == self.k_proj.out_features == self.heads * 128 and freqs.shape[-3:] == (64, 2, 2) and freqs.dtype == torch.float32 and freqs.is_contiguous():
                q_raw = k_raw = None
                qk = _quack_qk(self, shared[0], shared[1], freqs)
                if qk is not None:
                    q, k = qk
                else:
                    q = rmsnorm_rope_raw(self.q_proj.forward_raw(shared[0]), shared[1], self.q_proj.weight_scale,
                                         self.norm.query_norm.scale, freqs, self.heads)
                    k = rmsnorm_rope_raw(self.k_proj.forward_raw(shared[0]), shared[1], self.k_proj.weight_scale,
                                         self.norm.key_norm.scale, freqs, self.heads)
            else:
                q_raw, k_raw = self.q_proj(x_mod, shared), self.k_proj(x_mod, shared)
            pre_hidden = _quack_hidden(shared[0], shared[1], self.mlp_in) if raw_ok and self.mlp_out.in_features == self.mlp_in.out_features // 2 else None
            if pre_hidden is not None:
                mlp = pre_hidden
            else:
                mlp = self.mlp_in.forward_raw(shared[0]) if raw_ok else self.mlp_in(x_mod, shared)
            mlp_raw = raw_ok
        else:
            out = self._forward_bf16(x, freqs, bounds, mod)
            if out is not None:
                return out
            x_mod = layernorm_modulation(x, mod[1], mod[0], mod[3:])
            q_raw, k_raw, v_raw, mlp = (p(x_mod) for p in projections)
            mlp_raw = False
            pre_hidden = None
        if q_raw is not None:
            q, k = self.norm(split(q_raw), split(k_raw), freqs)
        v = split(v_raw)
        fused = x.is_cuda and x.numel() > 0 and isinstance(self.attn_out, FP8Linear) and isinstance(self.mlp_out, FP8Linear)
        # the bf16 values in fp32, which the FP8 linear quantizes without a cast pass
        direct = (fused and len(bounds) == 1 and bounds[0][0] == 0 and bounds[0][1] > 0 and q.dtype == torch.bfloat16
                  and v.dtype == torch.bfloat16 and q.shape[-1] in (64, 128, 256) and x.shape[0] % 128 == 0
                  and self.attn_out.in_features == q.shape[1] * q.shape[3] and quantize_heads is not None)
        if direct:  # the attention result is quantized in place of the fp32 layout copy
            end = bounds[0][1]
            chunk = _attention(q[:, :, :end], k[:, :, :end], v[:, :, :end])
            qa, sa = quantize_heads(chunk, x.shape[0])
            attn = (qa, sa)
        else:
            attn = packed_attention(q, k, v.to(q.dtype), bounds, torch.float32 if fused else None)
        fused_q = None
        if pre_hidden is not None:
            if direct and pre_hidden.is_contiguous():
                fused_q = self.mlp_out.quantize_input(pre_hidden)
        elif mlp_raw:
            if direct and mlp.dtype == torch.bfloat16 and mlp.is_contiguous():
                fused_q = _silu_quantize_raw(mlp, shared[1], self.mlp_out, self.mlp_in)
            if fused_q is None:
                mlp = (mlp.float() * shared[1] * self.mlp_in.weight_scale[None, :]).to(torch.bfloat16)
        elif direct and self.mlp_interleaved and mlp.dtype == torch.bfloat16 and mlp.is_contiguous():
            fused_q = _silu_quantize(mlp, self.mlp_out)
        if fused_q is not None:
            hidden = None
        elif pre_hidden is not None:
            hidden = pre_hidden
        elif self.mlp_interleaved and fused and mlp.dtype == torch.bfloat16 and mlp.is_contiguous():
            hidden = _silu_mul_bf16(mlp)
            if hidden is None:
                hidden = _silu_mul_pair(mlp.view(torch.int32)).view(torch.float32)
        else:
            gate_in, up = (mlp[..., 0::2], mlp[..., 1::2]) if self.mlp_interleaved else mlp.chunk(2, dim=-1)
            hidden = F.silu(gate_in) * up
        if (direct and fused_q is not None and compact is not None and _triton is not None and not _silu_raw_off
                and x.dtype == torch.bfloat16 and x.is_contiguous() and x.shape[1] % 1024 == 0 and x.shape[0] % ROW_ALIGNMENT == 0
                and self.attn_out.out_features == x.shape[1] and self.mlp_out.out_features == x.shape[1]
                and self.attn_out.in_features % 256 == 0 and self.mlp_out.in_features % 256 == 0
                and attn[0].shape[0] == x.shape[0] and compact[2].stride(1) == 1 and compact[2].is_contiguous()
                ):
            if own and _quack_residual(x, compact, attn, fused_q, self.attn_out, self.mlp_out):
                return x
            a_raw = self.attn_out.forward_raw(attn[0])
            b_raw = self.mlp_out.forward_raw(fused_q[0])
            out = torch.empty_like(x)
            gate = compact[2]
            _gated_residual_raw_kernel[(x.shape[0], x.shape[1] // 1024)](
                x, gate, a_raw, b_raw, attn[1], fused_q[1], self.attn_out.weight_scale, self.mlp_out.weight_scale, out,
                gate.stride(0), *compact[3], K=x.shape[1], BLOCK=1024, num_warps=4, enable_fp_fusion=False)
            return out
        if direct:
            attn = self.attn_out(attn[0], attn)
            hidden = self.mlp_out(mlp, fused_q) if fused_q is not None else self.mlp_out(hidden)
        else:
            attn, hidden = self.attn_out(attn), self.mlp_out(hidden)
        gate = mod[2]
        bf16 = all(t.dtype == torch.bfloat16 and t.shape == x.shape and t.is_contiguous() for t in (x, gate, attn, hidden))
        if fused and bf16:
            if compact is not None:
                out = _gated_residual_compact(x, attn, hidden, compact)
                if out is not None:
                    return out
            i16 = torch.int16
            return _gated_residual(x.view(i16), gate.view(i16), attn.view(i16), hidden.view(i16)).view(torch.bfloat16)
        return x + gate * (attn + hidden)


def _rows_agree(linear: nn.Linear, rows: int, candidate: int) -> bool:
    """Whether the linear gives the same bits on the first `candidate` rows as in a call on `rows` rows, for random rows
    and for one row repeated (every row of the tall call equal to the short call's first)."""
    generator = torch.Generator(device=linear.weight.device).manual_seed(rows)
    x = torch.randn(rows, linear.in_features, device=linear.weight.device, generator=generator).to(torch.bfloat16)
    if not torch.equal(linear(x)[:candidate], linear(x[:candidate])):
        return False
    tall = linear(x[:1].expand(rows, -1).contiguous())
    return torch.equal(tall, linear(x[:1].expand(candidate, -1).contiguous())[:1].expand_as(tall))


class DiT(nn.Module):
    def __init__(self, flow_map: bool = False) -> None:
        super().__init__()
        self.flow_map = flow_map
        self.emb_in = nn.ModuleDict({m: nn.Linear(IN_CHANNELS[m], HIDDEN, bias=False) for m in ("image", "image_cond")})
        self.txt_in = nn.Linear(IN_CHANNELS["text"], HIDDEN, bias=False)
        self.time_in = MLPEmbedder(256, HIDDEN)
        if flow_map:
            self.ref_time_in = MLPEmbedder(256, HIDDEN)
        self.early_stream_modulations = nn.ModuleDict({k: ModeModulation(HIDDEN) for k in ("image", "image_cond", "txt")})
        self.single_stream_modulations = nn.ModuleDict({k: ModeModulation(HIDDEN) for k in ("image", "image_cond", "txt")})
        self.content_mode_blocks = nn.ModuleDict({
            m: nn.ModuleList([Block(HIDDEN, HEADS, MLP_RATIO) for _ in range(DEPTH)]) for m in ("image", "image_cond")
        })
        self.txt_mode_blocks = nn.ModuleList([Block(HIDDEN, HEADS, MLP_RATIO) for _ in range(DEPTH)])
        self.single_blocks = nn.ModuleList([Block(HIDDEN, HEADS, MLP_RATIO) for _ in range(DEPTH_SINGLE)])
        self.final_layer = nn.ModuleDict({"image": LastLayer(HIDDEN, IN_CHANNELS["image"])})

    def _modulation_chain(self, m: str, ts: Tensor, ref: Tensor | None):
        v = self.time_in(timestep_embedding(ts))
        if ref is not None:
            v = v + ref[0:1].expand(v.shape[0], -1)
        k = "txt" if m == "text" else m
        return v, self.early_stream_modulations[k](v), self.single_stream_modulations[k](v)

    def _modulation_linears(self, m: str):
        k = "txt" if m == "text" else m
        linears = [self.time_in.in_layer, self.time_in.out_layer, self.early_stream_modulations[k].lin,
                   self.single_stream_modulations[k].lin]
        return linears + [self.final_layer["image"].adaLN_modulation[1]] if m == "image" else linears

    def _reduced_rows(self, m: str, rows: int, ts: Tensor, ref: Tensor | None, num_samples: int) -> int:
        """The number of leading rows that give the modulation of all `rows` rows of mode m (0: use every row). Decided
        once per row count, in an eager call: the smallest candidate whose rows equal, bit for bit, every row of the
        full computation (a GEMM of another height could pick another kernel)."""
        cache = self.__dict__.setdefault("_reduced", {})
        key = (m, rows)
        if key in cache:
            return cache[key]
        if num_samples != 1 or rows < 1024 or not ts.is_cuda or torch.cuda.is_current_stream_capturing():
            return 0
        found = 0
        try:
            full = self._modulation_chain(m, ts, ref)
            last = self.final_layer["image"].adaLN_modulation(full[0]) if m == "image" else None
            for candidate in (128, 256, 512):
                if rows < 2 * candidate:
                    break
                if not all(_rows_agree(lin, rows, candidate) for lin in self._modulation_linears(m)):
                    continue
                got = self._modulation_chain(m, ts[:candidate], ref)
                pairs = [(full[0], got[0])] + list(zip(full[1], got[1])) + list(zip(full[2], got[2]))
                if last is not None:
                    pairs.append((last, self.final_layer["image"].adaLN_modulation(got[0])))
                if all(torch.equal(a, b[:1].expand_as(a)) for a, b in pairs):
                    found = candidate
                    break
        except Exception:
            found = 0
        cache[key] = found
        return found

    def _uniform_rows(self, m: str, rows: int, mod: tuple[Tensor, ...]) -> bool:
        """Whether every row of the modulation of mode m equals its first row (one sample has one time per mode).
        Decided once per row count, in an eager call."""
        cache = self.__dict__.setdefault("_uniform", {})
        key = (m, rows)
        if key not in cache:
            if torch.cuda.is_current_stream_capturing():
                return False
            cache[key] = all(torch.equal(t, t[:1].expand_as(t)) for t in mod)
        return cache[key]

    def _zero_rows(self, packed: Packed, m: str) -> int:
        """The zero rows that the stream of mode m may get after its tokens for the blocks of its mode (see forward)."""
        one_sample = (packed.num_samples == 1 and _triton is not None and not _pad_off
                      and isinstance(self.single_blocks[0].q_proj, FP8Linear))
        rows = packed.data[m].shape[0]
        return -rows % ROW_ALIGNMENT if one_sample and packed.data[m].is_cuda and rows >= 1024 else 0

    def _single_ids(self, packed: Packed, ids: dict[str, Tensor], active: tuple[str, ...]) -> Tensor:
        """The ids of the rows of the single stream: the modes of each sample in MODES order, then the zero rows."""
        chunks = [ids[m][a:b] for s in range(packed.num_samples) for m in MODES
                  for a, b in (packed.mode_indices[m][s],) if b > a and m in active]
        pad = -sum(c.shape[0] for c in chunks) % ROW_ALIGNMENT if isinstance(self.single_blocks[0].q_proj, FP8Linear) else 0
        if pad:
            chunks.append(chunks[0].new_zeros(pad, 4))
        return torch.cat(chunks)

    def slots(self, packed: Packed) -> bool:
        """Whether a sampling call on this pack runs as schedule_table and forward(slot=...): one sample of text and
        image tokens on the GPU, FP8 blocks for the image, merged bf16 text blocks and the CUDA kernels."""
        blocks = self.txt_mode_blocks
        return (self.flow_map and not _slots_off and not _glue_off and not _txt_off and packed.num_samples == 1
                and _fp8._cuda is not None and _triton is not None and packed.data["image"].is_cuda
                and packed.data["image"].shape[0] > 0 and packed.data["text"].shape[0] > 0
                and packed.data["image_cond"].shape[0] == 0 and packed.data["text"].dtype == torch.bfloat16
                and isinstance(self.single_blocks[0].q_proj, FP8Linear)
                and all(b.in_weight is not None and b.in_weight.shape[1] == HIDDEN and type(b.attn_out) is nn.Linear
                        and type(b.mlp_out) is nn.Linear for b in blocks))

    def schedule_table(self, text: Tensor, ids: Tensor, timesteps: Tensor, times: Tensor, freqs: Tensor | None = None) -> Tensor:
        """What the steps of a schedule compute from the text and from their two times alone, for all the steps of
        times at once. text, ids and timesteps are those of the text of a pack of slots(); times (2, S) fp32 holds the
        time of the image before each step and the time the step jumps to. Returns (S, W) bf16, one row per step: the
        text rows after the blocks of the text mode (T x K), then the rows that the linears of the modulations give:
        the early one of the image (3 K), the single-stream ones of the text and of the image (3 K each) and the one of
        the last layer (2 K). The text has the same time in every step, so its blocks see the step only through the
        time it jumps to, and no token of a step attends to a token of another. freqs: rope_embed(ids[None])[0, 0],
        when the caller has made it."""
        k, rows, slots, dtype = HIDDEN, text.shape[0], times.shape[1], text.dtype
        ref = self.ref_time_in(_time_embed(times[1], dtype))
        act = F.silu(self.time_in(_time_embed(times[0], dtype)) + ref)
        zero = self.time_in(_time_embed(timesteps[:1], dtype))  # every text row has this time
        act_text = _add_silu(ref, zero)
        if act_text is None:
            act_text = F.silu(ref + zero)
        early = self.early_stream_modulations["txt"].lin(act_text)
        parts = [self.early_stream_modulations["image"].lin(act), self.single_stream_modulations["txt"].lin(act_text),
                 self.single_stream_modulations["image"].lin(act), self.final_layer["image"].adaLN_modulation[1](act)]
        table = torch.empty(slots, rows * k + sum(p.shape[1] for p in parts), device=text.device, dtype=dtype)
        table[:, rows * k:] = torch.cat(parts, dim=1)
        per = slots  # the slots of one pass over the text blocks: a power of two, at most SLOT_ROWS rows when above one
        while per > 1 and (per * rows > SLOT_ROWS or slots % per):
            per //= 2
        widen = lambda t: t[None].expand(per, *t.shape).reshape(per * rows, *t.shape[1:])
        embedded, freqs = widen(self.txt_in(text)), widen(rope_embed(ids[None])[0, 0] if freqs is None else freqs)
        for first in range(0, slots, per):
            mod = early[first:first + per, None, :2 * k].expand(per, rows, 2 * k).reshape(per * rows, 2 * k)
            gate = early[first:first + per, None, 2 * k:]
            x = embedded
            for block in self.txt_mode_blocks:
                x = block.forward_slots(x, freqs, per, mod, gate)
            table[first:first + per, :rows * k] = x.view(per, rows * k)
        return table

    def _forward_slot(self, packed: Packed, static: dict, slot: Tensor) -> Tensor:
        """forward for a pack of slots(), with a row of schedule_table in place of what it holds."""
        data, k = packed.data, HIDDEN
        tokens, rows = data["image"].shape[0], data["text"].shape[0]
        cut = rows * k
        text = slot[:cut].view(rows, k)
        first = tuple(slot[cut + i * k:cut + (i + 1) * k].view(1, k) for i in range(3))  # shift, scale, gate
        single = {"text": slot[cut + 3 * k:cut + 6 * k].view(1, 3 * k), "image": slot[cut + 6 * k:cut + 9 * k].view(1, 3 * k)}
        last = slot[cut + 9 * k:cut + 11 * k].view(1, 2 * k)
        grow = self._zero_rows(packed, "image")
        n = tokens + grow
        early = LazyModulation(lambda: tuple(t.expand(n, -1) for t in fp32_modulation(first)))
        compact = (first[0], first[1], first[2], (1 << 30,) * 3) + _gain(first[1], n)
        x = self.emb_in["image"](data["image"])
        if grow:
            x = F.pad(x, (0, 0, 0, grow))
        freqs = static.get(("rope", "image"))
        if freqs is None or freqs.shape[2] != n:
            freqs = rope_embed((F.pad(packed.ids["image"], (0, 0, 0, grow)) if grow else packed.ids["image"])[None])
        blocks = self.content_mode_blocks["image"]
        for i, block in enumerate(blocks):
            x = block(x, freqs, packed.mode_indices["image"], early, compact, True, i + 1 < len(blocks))

        pad = -(tokens + rows) % ROW_ALIGNMENT
        h = torch.cat([x[:tokens], text] + ([x.new_zeros(pad, k)] if pad else []))
        freqs = static.get(("rope", "single"))
        if freqs is None or freqs.shape[2] != h.shape[0]:
            freqs = rope_embed(self._single_ids(packed, packed.ids, ("image", "text"))[None])
        big = 1 << 30
        segs = (tokens, tokens + rows if pad else big, big)
        order = [single["image"], single["text"]] + [None] * bool(pad)
        comp = _mod_compact(order, k)
        if comp is not None:
            compact = (comp[0], comp[1], comp[2], segs) + ((comp[3],) if h.shape[0] >= _fp8.CUDA_ROWS else ())
        else:
            comp = torch.cat([r if r is not None else slot.new_zeros(1, 3 * k) for r in order]).chunk(3, dim=-1)
            comp = [c.contiguous() for c in comp]
            compact = (comp[0], comp[1], comp[2], segs) + _gain(comp[1], h.shape[0])

        def full():  # the modulation of every row, for a block that does not read the compact form
            counts = (tokens, rows) + ((pad,) if pad else ())
            return fp32_modulation(tuple(torch.cat([c[j:j + 1].expand(count, -1) for j, count in enumerate(counts)])
                                         for c in compact[:3]))
        mods = LazyModulation(full)
        bounds = [(0, tokens + rows)]
        for i, block in enumerate(self.single_blocks):
            h = block(h, freqs, bounds, mods, compact, True, i + 1 < len(self.single_blocks))
        return self.final_layer["image"](h[:tokens], None, None, last)

    def invariants(self, packed: Packed, slots: bool = False) -> dict:
        """What forward makes from the ids, the text and the times of the modes other than the image: the rotations of
        each stream (with their table for the q/k epilogue), the embedded text and the time embedding of these modes.
        A sampling call changes none of these inputs between its steps, so it makes them once and every step gets them
        as forward(static=...). The choices that forward caches in an eager call are read, not made: forward makes
        itself any entry that is missing or has another row count than it needs."""
        static = {}
        active = tuple(m for m in MODES if packed.data[m].shape[0] > 0)
        if not active or _glue_off:
            return static
        reduced, uniform = self.__dict__.get("_reduced", {}), self.__dict__.get("_uniform", {})

        def rotations(ids: Tensor) -> Tensor:
            freqs = rope_embed(ids[None])
            if ids.shape[0] % ROW_ALIGNMENT == 0 and ids.shape[0] > 0:
                f = freqs[0, 0]
                freqs.table = torch.stack((f[..., 0, 0], f[..., 1, 0]), dim=-1).reshape(f.shape[0], -1).contiguous()
            return freqs
        if slots:  # what _forward_slot reads
            grow = self._zero_rows(packed, "image")
            static["rope", "image"] = rotations(F.pad(packed.ids["image"], (0, 0, 0, grow)) if grow else packed.ids["image"])
            static["rope", "single"] = rotations(self._single_ids(packed, packed.ids, active))
            return static
        for m in active:
            total = packed.data[m].shape[0]
            ids = packed.ids[m]
            if reduced.get((m, total)) or uniform.get((m, total)):
                grow = self._zero_rows(packed, m)
                ids = F.pad(ids, (0, 0, 0, grow)) if grow else ids
            static["rope", m] = rotations(ids)
            if m == "text":
                static["in", m] = self.txt_in(packed.data[m])
            if m != "image" and not reduced.get((m, total)):
                static["time", m] = self.time_in(timestep_embedding(packed.timesteps[m]))
        static["rope", "single"] = rotations(self._single_ids(packed, packed.ids, active))
        return static

    def forward(self, packed: Packed, timesteps_ref: Tensor | None = None, static: dict | None = None,
                slot: Tensor | None = None) -> Tensor:
        """Velocity prediction for the image tokens, in packed.data["image"] order.
        timesteps_ref: flow map only, the time each sample jumps to.
        static: the result of invariants(packed), while the inputs it was made from keep their values.
        slot: the row of schedule_table for the two times of this call, which are then read from it alone."""
        if (timesteps_ref is not None) != self.flow_map:
            raise ValueError("timesteps_ref is required by, and only by, a flow-map DiT")
        static = static or {}
        if slot is not None:
            return self._forward_slot(packed, static, slot)
        data, ids, timesteps = dict(packed.data), dict(packed.ids), dict(packed.timesteps)
        # an empty mode has no token in the single stream and nothing reads its blocks: it is not run
        active = tuple(m for m in MODES if data[m].shape[0] > 0)
        if not active:
            active = ("image",)
            data["image"], ids["image"], timesteps["image"] = data["image"].new_zeros(1, data["image"].shape[1]), ids["image"].new_zeros(1, 4), timesteps["image"].new_zeros(1)
        mod_key = lambda m: "txt" if m == "text" else m
        ref = self.ref_time_in(_time_embed(timesteps_ref, timesteps["image"].dtype)) if timesteps_ref is not None else None
        # act: silu(vec) where one kernel made it from the time embedding and ref, and the vec is then not made;
        # single_rows: the (shift | scale | gate) rows of the single-stream modulation as its linear made them
        vec, act, early, single, single_rows, early_compact = {}, {}, {}, {}, {}, {}
        one_ref = ref is not None and packed.num_samples == 1 and ref.shape[0] == 1
        # One sample on FP8 blocks: a stream of 1024 or more rows that are not whole row blocks gets zero rows after its
        # tokens for the blocks of its mode, which then take the path of whole row blocks (no padded copy inside each
        # linear, tensor-wise GEMMs with fused scales). No token attends to the added rows and they do not reach the
        # single stream. A shorter stream (the text) is as fast on the row-wise path.
        grow = {m: self._zero_rows(packed, m) if data[m] is packed.data[m] else 0 for m in active}
        for m in active:
            total = data[m].shape[0]
            rows = self._reduced_rows(m, total, timesteps[m], ref, packed.num_samples)
            timed = None if rows else static.get(("time", m))
            if timed is None or timed.shape[0] != total:
                ts = timesteps[m][:rows] if rows else timesteps[m]
                timed = self.time_in(_time_embed(ts, ts.dtype))
            s = _add_silu(timed, ref) if one_ref and any(b > a for a, b in packed.mode_indices[m]) else None
            if s is not None:  # the two modulations and the last layer read silu(vec) alone
                act[m] = s
                e = tuple(self.early_stream_modulations[mod_key(m)].lin(s).chunk(3, dim=-1))
                single_rows[m] = self.single_stream_modulations[mod_key(m)].lin(s)
                sg = tuple(single_rows[m].chunk(3, dim=-1))
            else:
                vec[m] = timed
                if ref is not None and rows:
                    vec[m] = vec[m] + ref[0:1].expand(vec[m].shape[0], -1)
                elif ref is not None:
                    parts = [ref[s].expand(b - a, -1) for s, (a, b) in enumerate(packed.mode_indices[m]) if b > a]
                    if parts:
                        vec[m] = vec[m] + torch.cat(parts)
                e = self.early_stream_modulations[mod_key(m)](vec[m])
                sg = self.single_stream_modulations[mod_key(m)](vec[m])
            if rows:  # one sample: every row of the mode has this modulation, computed on a few rows and broadcast
                n = total + grow[m]
                first = tuple(t[:1] for t in e)
                # the fp32 variants made on one row, never materialized, and not made when the blocks read the compact form
                widen = lambda first=first, n=n: tuple(t.expand(n, -1) for t in fp32_modulation(first))
                early[m] = widen() if _mod_off else LazyModulation(widen)
                early_compact[m] = (first[0], first[1], first[2], (1 << 30,) * 3) + _gain(first[1], n)
                single[m] = tuple(t[:1].expand(total, -1) for t in sg)
                continue
            if grow[m] and self._uniform_rows(m, total, e):  # the first row stands for all
                one = fp32_modulation(tuple(t[:1] for t in e))
                early[m] = tuple(t.expand(total + grow[m], -1) for t in one)
                early_compact[m] = (one[0], one[1], one[2], (1 << 30,) * 3) + _gain(one[1], total + grow[m])
            else:
                grow[m] = 0
                # a block of bf16 linears reads the (shift, scale, gate) of e: the fp32 forms are then not made
                # (FP8 blocks read the shift, the scale and the gate, which the lazy tuple gives without the fp32 forms)
                lazy = not _mod_off or (m == "text" and not _txt_off and self.txt_mode_blocks[0].in_weight is not None)
                early[m] = LazyModulation(lambda e=e: fp32_modulation(e), e) if lazy else fp32_modulation(e)
            single[m] = sg
        x, freqs = {}, {}
        for m in active:
            x[m] = static.get(("in", m))
            if x[m] is None or x[m].shape[0] != data[m].shape[0]:
                x[m] = (self.txt_in if m == "text" else self.emb_in[m])(data[m])
            if grow[m]:
                x[m] = F.pad(x[m], (0, 0, 0, grow[m]))
            freqs[m] = static.get(("rope", m))
            if freqs[m] is None or freqs[m].shape[2] != x[m].shape[0]:
                freqs[m] = rope_embed((F.pad(ids[m], (0, 0, 0, grow[m])) if grow[m] else ids[m])[None])
        for d in range(DEPTH):
            for m in ("image", "image_cond"):
                if m not in active:
                    continue
                x[m] = self.content_mode_blocks[m][d](x[m], freqs[m], packed.mode_indices[m], early[m], early_compact.get(m),
                                                      x[m] is not static.get(("in", m)))
            if "text" in active:
                x["text"] = self.txt_mode_blocks[d](x["text"], freqs["text"], packed.mode_indices["text"], early["text"],
                                                    early_compact.get("text"), x["text"] is not static.get(("in", "text")))

        chunks, mods, bounds, placement, offset = [], ([], [], []), [], [], 0
        for s in range(packed.num_samples):
            start = offset
            for m in MODES:
                a, b = packed.mode_indices[m][s]
                if b > a and m in active:
                    chunks.append(x[m][a:b])
                    for i in range(3):
                        mods[i].append(single[m][i][a:b])
                    placement.append((m, a, b, offset))
                    offset += b - a
            bounds.append((start, offset))
        pad = -offset % ROW_ALIGNMENT if isinstance(self.single_blocks[0].q_proj, FP8Linear) else 0
        if pad:  # zero rows that no sample attends to: the FP8 linears then get whole row blocks and pad nothing
            chunks.append(chunks[0].new_zeros(pad, HIDDEN))
        h = torch.cat(chunks)
        freqs_sm = static.get(("rope", "single"))
        if freqs_sm is None or freqs_sm.shape[2] != h.shape[0]:
            freqs_sm = rope_embed(self._single_ids(packed, ids, active)[None])
        # every row of a mode of a sample has the same modulation (one time per sample): one row per segment is kept
        starts = [p[3] for p in placement] + ([offset] if pad else [])
        compact = None

        def padded(parts=mods):  # the modulation rows of the segments with those of the zero rows
            return tuple(c + [c[0].new_zeros(pad, HIDDEN)] if pad else c for c in parts)
        if packed.num_samples == 1 and 0 < len(starts) <= 4 and _triton is not None:
            big = 1 << 30
            segs = tuple((starts[1:] + [big] * 3)[:3])
            comp = None
            if all(p[0] in single_rows for p in placement):  # one kernel reads the rows of the modulation linears
                comp = _mod_compact([single_rows[p[0]][p[1]:p[1] + 1] for p in placement] + [None] * bool(pad), HIDDEN)
            if comp is not None:
                compact = (comp[0], comp[1], comp[2], segs) + ((comp[3],) if h.shape[0] >= _fp8.CUDA_ROWS else ())
            else:
                lists = padded()
                comp = [torch.cat([lists[i][j][:1] for j in range(len(starts))]).contiguous() for i in range(3)]
                compact = (comp[0], comp[1], comp[2], segs) + _gain(comp[1], h.shape[0])
        full = lambda: fp32_modulation(tuple(torch.cat(c) for c in padded()))
        mods = full() if compact is None or _glue_off else LazyModulation(full)
        for block in self.single_blocks:
            h = block(h, freqs_sm, bounds, mods, compact, True)  # h is the copy that torch.cat made

        spans = [(a, b, start) for m, a, b, start in placement if m == "image"]
        if not _mod_off and len(spans) == 1 and spans[0][:2] == (0, data["image"].shape[0]):
            image = h[spans[0][2]:spans[0][2] + spans[0][1]]  # the rows of the image, read in place
        else:
            image = torch.empty_like(x["image"][:data["image"].shape[0]])
            for a, b, start in spans:
                image[a:b] = h[start : start + b - a]
        return self.final_layer["image"](image, vec.get("image"), act.get("image"))
