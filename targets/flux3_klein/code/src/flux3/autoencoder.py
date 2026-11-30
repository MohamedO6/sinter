"""Image autoencoder: 8x VAE + 2x2 patchify = 16x; latents are 128-channel tokens with (t, h, w, l) ids."""

import math

import torch
import torch.cuda.jiterator
import torch.nn.functional as F
from torch import Tensor, nn

EMBED_DIM = 32
CH = 128
CH_MULT = (1, 2, 4, 4)
NUM_RES_BLOCKS = 2
DOWNSAMPLING_RATIO = 16
LATENT_CHANNELS = 128
GRAPH_MAX_TOKENS = 1024  # decode of at most this many tokens replays a CUDA graph; a larger one is GPU-bound
_graph_off = False  # True: every decode runs eagerly, for a comparison


def swish(x: Tensor) -> Tensor:
    return x * torch.sigmoid(x)


# The per-channel affine form of a group norm and the swish after it in one kernel; every input must be fp32.
_AFFINE_SWISH = """template <typename T> T affine_swish(T x, T a, T b) {
    T y = a * x + b;
    return y * (T(1) / (T(1) + expf(-y)));
}"""
_AFFINE = "template <typename T> T affine(T x, T a, T b) { return a * x + b; }"
# The residual sum of a ResNet block with the biases of the two convolutions that were run without one: the same two
# roundings in the same order as add_(bias) after each convolution and then the residual add.
_RESIDUAL_BIAS = "template <typename T> T residual_bias(T x, T h, T bh) { return x + (h + bh); }"
_RESIDUAL_BIAS2 = "template <typename T> T residual_bias2(T x, T bx, T h, T bh) { return (x + bx) + (h + bh); }"
_residual_bias = torch.cuda.jiterator._create_jit_fn(_RESIDUAL_BIAS)
_residual_bias2 = torch.cuda.jiterator._create_jit_fn(_RESIDUAL_BIAS2)
# affine_swish of a convolution output that has not had its bias added yet: the bias add keeps its own rounding.
_AFFINE_SWISH_BIAS = """template <typename T> T affine_swish_bias(T x, T bias, T a, T b) {
    T y = a * (x + bias) + b;
    return y * (T(1) / (T(1) + expf(-y)));
}"""
_affine_swish_bias = torch.cuda.jiterator._create_jit_fn(_AFFINE_SWISH_BIAS)
_affine_swish = torch.cuda.jiterator._create_jit_fn(_AFFINE_SWISH)
_affine = torch.cuda.jiterator._create_jit_fn(_AFFINE)


try:
    import triton
    import triton.language as tl
    from triton.language.extra.libdevice import rsqrt as _rsqrt
except Exception:
    triton = None

if triton is not None:
    # Group statistics of a channels_last (P, C) fp32 map (plus a per-channel bias): each program reduces BP pixels of all
    # C channels to a (mean, centred sum of squares) pair per group, and _gn_combine merges the partials of a group
    # (Chan's formula). The partials of one group are contiguous, (G, nblk), which is how _gn_combine reads them.
    @triton.jit(do_not_specialize=["P", "nblk"])
    def _gn_partial(x_ptr, bias_ptr, pm_ptr, pm2_ptr, P, nblk, C: tl.constexpr, G: tl.constexpr, BP: tl.constexpr,
                    HAS_BIAS: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid.to(tl.int64) * BP + tl.arange(0, BP)
        valid = rows < P
        cols = tl.arange(0, C)
        x = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask=valid[:, None], other=0.0)
        if HAS_BIAS:
            x = x + tl.load(bias_ptr + cols)[None, :]
        x3 = tl.reshape(x, [BP, G, C // G])
        count = (tl.minimum(P - pid * BP, BP) * (C // G)).to(tl.float32)
        m = tl.sum(tl.sum(tl.where(valid[:, None, None], x3, 0.0), axis=2), axis=0) / count
        d = tl.where(valid[:, None, None], x3 - m[None, :, None], 0.0)
        m2 = tl.sum(tl.sum(d * d, axis=2), axis=0)
        g = tl.arange(0, G)
        tl.store(pm_ptr + g * nblk + pid, m)
        tl.store(pm2_ptr + g * nblk + pid, m2)

    @triton.jit(do_not_specialize=["P", "nblk"])
    def _gn_combine(pm_ptr, pm2_ptr, mean_ptr, var_ptr, nblk, P, CG: tl.constexpr, G: tl.constexpr, BP: tl.constexpr,
                    BLOCK: tl.constexpr):
        g = tl.program_id(0)
        total = (P * CG).to(tl.float32)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for i in range(0, nblk, BLOCK):
            idx = i + tl.arange(0, BLOCK)
            ok = idx < nblk
            n = (tl.minimum(P - idx * BP, BP) * CG).to(tl.float32)
            acc += tl.where(ok, n * tl.load(pm_ptr + g * nblk + idx, mask=ok, other=0.0), 0.0)
        mean = tl.sum(acc, axis=0) / total
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for i in range(0, nblk, BLOCK):
            idx = i + tl.arange(0, BLOCK)
            ok = idx < nblk
            n = (tl.minimum(P - idx * BP, BP) * CG).to(tl.float32)
            d = tl.load(pm_ptr + g * nblk + idx, mask=ok, other=0.0) - mean
            acc += tl.where(ok, tl.load(pm2_ptr + g * nblk + idx, mask=ok, other=0.0) + n * d * d, 0.0)
        tl.store(mean_ptr + g, mean)
        tl.store(var_ptr + g, tl.sum(acc, axis=0) / total)

    # _gn_combine with what the group norm makes of the mean and the variance of a group: the scale a = rsqrt(var + eps) *
    # weight and the offset b = bias - mean * a of each of its channels, in place of six small kernels per norm.
    @triton.jit(do_not_specialize=["P", "nblk"])
    def _gn_coefficients(pm_ptr, pm2_ptr, w_ptr, b_ptr, a_ptr, o_ptr, nblk, P, eps, CG: tl.constexpr, G: tl.constexpr,
                         BP: tl.constexpr, BLOCK: tl.constexpr):
        g = tl.program_id(0)
        total = (P * CG).to(tl.float32)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for i in range(0, nblk, BLOCK):
            idx = i + tl.arange(0, BLOCK)
            ok = idx < nblk
            n = (tl.minimum(P - idx * BP, BP) * CG).to(tl.float32)
            acc += tl.where(ok, n * tl.load(pm_ptr + g * nblk + idx, mask=ok, other=0.0), 0.0)
        mean = tl.sum(acc, axis=0) / total
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for i in range(0, nblk, BLOCK):
            idx = i + tl.arange(0, BLOCK)
            ok = idx < nblk
            n = (tl.minimum(P - idx * BP, BP) * CG).to(tl.float32)
            d = tl.load(pm_ptr + g * nblk + idx, mask=ok, other=0.0) - mean
            acc += tl.where(ok, tl.load(pm2_ptr + g * nblk + idx, mask=ok, other=0.0) + n * d * d, 0.0)
        var = tl.sum(acc, axis=0) / total
        channels = g * CG + tl.arange(0, CG)
        a = _rsqrt(var + eps) * tl.load(w_ptr + channels)
        tl.store(a_ptr + channels, a)
        tl.store(o_ptr + channels, tl.load(b_ptr + channels) - mean * a)


if triton is not None:
    # Nearest-neighbour 2x upsample of a channels_last (H*W, C) map: each program copies BP input pixels to their four
    # output pixels.
    @triton.jit(do_not_specialize=["P"])
    def _upsample2x_nhwc(x_ptr, y_ptr, P, W, C: tl.constexpr, BP: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * BP + tl.arange(0, BP)
        valid = rows < P
        cols = tl.arange(0, C)
        x = tl.load(x_ptr + rows[:, None] * C + cols[None, :], mask=valid[:, None], other=0.0)
        h = rows // W
        base = (2 * h * (2 * W) + 2 * (rows - h * W)) * C
        for k in tl.static_range(4):
            off = base + ((k // 2) * 2 * W + (k % 2)) * C
            tl.store(y_ptr + off[:, None] + cols[None, :], x, mask=valid[:, None])

if triton is not None:
    from triton.language.extra import libdevice as _ld

    # Elementwise passes over channels_last (P, C) fp32 maps with per-channel vectors: same operations and roundings as the
    # jiterator kernels above (libdevice expf and the IEEE division are the ones the CUDA kernels use).
    @triton.jit
    def _affine_kernel(x_ptr, bias_ptr, a_ptr, b_ptr, y_ptr, P, C: tl.constexpr, BP: tl.constexpr,
                       HAS_BIAS: tl.constexpr, SWISH: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * BP + tl.arange(0, BP)
        cols = tl.arange(0, C)
        offs = rows[:, None] * C + cols[None, :]
        m = rows[:, None] < P
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        a = tl.load(a_ptr + cols)[None, :]
        b = tl.load(b_ptr + cols)[None, :]
        if HAS_BIAS:
            x = x + tl.load(bias_ptr + cols)[None, :]
        y = a * x + b
        if SWISH:
            y = y * _ld.div_rn(1.0, 1.0 + _ld.exp(-y))
        tl.store(y_ptr + offs, y, mask=m)

    @triton.jit
    def _residual_kernel(x_ptr, bx_ptr, h_ptr, bh_ptr, y_ptr, P, C: tl.constexpr, BP: tl.constexpr, HAS_BX: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * BP + tl.arange(0, BP)
        cols = tl.arange(0, C)
        offs = rows[:, None] * C + cols[None, :]
        m = rows[:, None] < P
        x = tl.load(x_ptr + offs, mask=m, other=0.0)
        h = tl.load(h_ptr + offs, mask=m, other=0.0)
        if HAS_BX:
            x = x + tl.load(bx_ptr + cols)[None, :]
        tl.store(y_ptr + offs, x + (h + tl.load(bh_ptr + cols)[None, :]), mask=m)


    # _residual_kernel with the partial sums that _gn_partial makes of the map it stores, in the same partition: the
    # group norm that reads the result then needs no pass of its own for its statistics.
    @triton.jit(do_not_specialize=["P", "nblk"])
    def _residual_stats_kernel(x_ptr, bx_ptr, h_ptr, bh_ptr, y_ptr, pm_ptr, pm2_ptr, P, nblk, C: tl.constexpr, G: tl.constexpr,
                               BP: tl.constexpr, HAS_BX: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid.to(tl.int64) * BP + tl.arange(0, BP)
        valid = rows < P
        cols = tl.arange(0, C)
        offs = rows[:, None] * C + cols[None, :]
        x = tl.load(x_ptr + offs, mask=valid[:, None], other=0.0)
        h = tl.load(h_ptr + offs, mask=valid[:, None], other=0.0)
        if HAS_BX:
            x = x + tl.load(bx_ptr + cols)[None, :]
        y = x + (h + tl.load(bh_ptr + cols)[None, :])
        tl.store(y_ptr + offs, y, mask=valid[:, None])
        y3 = tl.reshape(y, [BP, G, C // G])
        count = (tl.minimum(P - pid * BP, BP) * (C // G)).to(tl.float32)
        m = tl.sum(tl.sum(tl.where(valid[:, None, None], y3, 0.0), axis=2), axis=0) / count
        d = tl.where(valid[:, None, None], y3 - m[None, :, None], 0.0)
        m2 = tl.sum(tl.sum(d * d, axis=2), axis=0)
        g = tl.arange(0, G)
        tl.store(pm_ptr + g * nblk + pid, m)
        tl.store(pm2_ptr + g * nblk + pid, m2)


    # The kernels of a ResNet block whose 3x3 convolutions are FP16 GEMMs (_resnet_gemm). A map of H x W pixels that
    # such a convolution wrote has W + 2 pixels a row, the W valid ones first ("padded"). The input of a convolution is
    # the buffer R of halves, (H (W + 2) + 2, 3, C): pixel (y, x + 1) holds the values of rows y - 1, y, y + 1 of
    # column x, so the 9 C values from pixel (y, x) on are the 3x3 neighbourhood of (y, x), one row of the GEMM.
    # _affine_kernel with the swish, written as halves (rounded to nearest, as a TF32 kernel rounds its input) to the
    # three places of R that read each value.
    @triton.jit(do_not_specialize=["P", "W", "H"])
    def _affine_rows3_kernel(x_ptr, bias_ptr, a_ptr, b_ptr, r_ptr, P, W, H, C: tl.constexpr, BP: tl.constexpr,
                             HAS_BIAS: tl.constexpr, PADDED: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * BP + tl.arange(0, BP)
        valid = rows < P
        py = rows // W
        px = rows - py * W
        cols = tl.arange(0, C)
        if PADDED:
            src = py * (W + 2) + px
        else:
            src = rows
        x = tl.load(x_ptr + src[:, None] * C + cols[None, :], mask=valid[:, None], other=0.0)
        a = tl.load(a_ptr + cols)[None, :]
        b = tl.load(b_ptr + cols)[None, :]
        if HAS_BIAS:
            x = x + tl.load(bias_ptr + cols)[None, :]
        y = a * x + b
        y = (y * _ld.div_rn(1.0, 1.0 + _ld.exp(-y))).to(tl.float16)
        for t in tl.static_range(3):
            row = py - t + 1
            ok = (valid & (row >= 0) & (row < H))[:, None]
            dst = ((row * (W + 2) + px + 1) * 3 + t)[:, None] * C + cols[None, :]
            tl.store(r_ptr + dst, y, mask=ok)

    # _gn_partial of a padded map plus a bias per channel.
    @triton.jit(do_not_specialize=["P", "nblk", "W"])
    def _gn_partial_padded(x_ptr, bias_ptr, pm_ptr, pm2_ptr, P, nblk, W, C: tl.constexpr, G: tl.constexpr, BP: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid.to(tl.int64) * BP + tl.arange(0, BP)
        valid = rows < P
        py = rows // W
        src = py * (W + 2) + (rows - py * W)
        cols = tl.arange(0, C)
        x = tl.load(x_ptr + src[:, None] * C + cols[None, :], mask=valid[:, None], other=0.0)
        x = x + tl.load(bias_ptr + cols)[None, :]
        x3 = tl.reshape(x, [BP, G, C // G])
        count = (tl.minimum(P - pid * BP, BP) * (C // G)).to(tl.float32)
        m = tl.sum(tl.sum(tl.where(valid[:, None, None], x3, 0.0), axis=2), axis=0) / count
        d = tl.where(valid[:, None, None], x3 - m[None, :, None], 0.0)
        m2 = tl.sum(tl.sum(d * d, axis=2), axis=0)
        g = tl.arange(0, G)
        tl.store(pm_ptr + g * nblk + pid, m)
        tl.store(pm2_ptr + g * nblk + pid, m2)

    # _residual_kernel (with STATS: _residual_stats_kernel) for a padded h.
    @triton.jit(do_not_specialize=["P", "nblk", "W"])
    def _residual_padded_kernel(x_ptr, bx_ptr, h_ptr, bh_ptr, y_ptr, pm_ptr, pm2_ptr, P, nblk, W, C: tl.constexpr, G: tl.constexpr,
                                BP: tl.constexpr, HAS_BX: tl.constexpr, STATS: tl.constexpr):
        pid = tl.program_id(0)
        rows = pid.to(tl.int64) * BP + tl.arange(0, BP)
        valid = rows < P
        py = rows // W
        src = py * (W + 2) + (rows - py * W)
        cols = tl.arange(0, C)
        offs = rows[:, None] * C + cols[None, :]
        x = tl.load(x_ptr + offs, mask=valid[:, None], other=0.0)
        h = tl.load(h_ptr + src[:, None] * C + cols[None, :], mask=valid[:, None], other=0.0)
        if HAS_BX:
            x = x + tl.load(bx_ptr + cols)[None, :]
        y = x + (h + tl.load(bh_ptr + cols)[None, :])
        tl.store(y_ptr + offs, y, mask=valid[:, None])
        if STATS:
            y3 = tl.reshape(y, [BP, G, C // G])
            count = (tl.minimum(P - pid * BP, BP) * (C // G)).to(tl.float32)
            m = tl.sum(tl.sum(tl.where(valid[:, None, None], y3, 0.0), axis=2), axis=0) / count
            d = tl.where(valid[:, None, None], y3 - m[None, :, None], 0.0)
            m2 = tl.sum(tl.sum(d * d, axis=2), axis=0)
            g = tl.arange(0, G)
            tl.store(pm_ptr + g * nblk + pid, m)
            tl.store(pm2_ptr + g * nblk + pid, m2)


_nhwc_off = False  # True: the jiterator kernels, for a comparison
_producer_off = False  # True: no residual kernel makes the statistics of the group norm after it, for a comparison
# The values and the warps of a program of _affine_kernel. In loops at the power limit of the B200, a 528 MB map of 128
# channels: 4096 values on 8 warps 177 us, 2048 on 4 165, 1024 on 2 163; a 264 MB map of 256 channels: 93, 84, 80 us.
AFFINE_ELEMENTS = 1024
AFFINE_WARPS = 2


def _nhwc_ok(*ts: Tensor) -> bool:
    t = ts[0]
    return (triton is not None and not _nhwc_off and t.dim() == 4 and t.shape[0] == 1 and t.shape[1] <= 512 and not (t.shape[1] & (t.shape[1] - 1))
            and all(u.shape == t.shape and u.permute(0, 2, 3, 1).is_contiguous() for u in ts))


def _affine_nhwc(x: Tensor, a: Tensor, b: Tensor, swish_after: bool, bias: Tensor | None) -> Tensor | None:
    if not _nhwc_ok(x):
        return None
    _, c, h, w = x.shape
    y = torch.empty_like(x)
    bp = max(1, AFFINE_ELEMENTS // c)
    _affine_kernel[(-(-h * w // bp),)](x, bias if bias is not None else a, a, b, y, h * w, C=c, BP=bp,
                                       HAS_BIAS=bias is not None, SWISH=swish_after, num_warps=AFFINE_WARPS)
    return y


def _residual_nhwc(x: Tensor, bx: Tensor | None, h: Tensor, bh: Tensor, groups: int = 0) -> Tensor | None:
    """groups: of the group norm that reads the result next, whose partial sums are then left on it as `.stats`."""
    if not _nhwc_ok(x, h):
        return None
    _, c, hh, w = x.shape
    y = torch.empty_like(x)
    if groups and not _producer_off and c % groups == 0:
        pixels = hh * w
        bp = max(1, 8192 // c)  # the partition of _group_stats_nhwc
        nblk = -(-pixels // bp)
        pm = torch.empty(nblk * groups, device=x.device, dtype=torch.float32)
        pm2 = torch.empty_like(pm)
        _residual_stats_kernel[(nblk,)](x, bx if bx is not None else bh, h, bh, y, pm, pm2, pixels, nblk, C=c, G=groups, BP=bp,
                                        HAS_BX=bx is not None, num_warps=8)
        y.stats = (pm, pm2, (pixels, bp, groups))
        return y
    bp = max(1, 4096 // c)
    _residual_kernel[(-(-hh * w // bp),)](x, bx if bx is not None else bh, h, bh, y, hh * w, C=c, BP=bp,
                                          HAS_BX=bx is not None, num_warps=8)
    return y


def _upsample_nhwc(x: Tensor) -> Tensor | None:
    """F.interpolate(x, scale_factor=2.0, mode="nearest") of a batch-1 channels_last fp32 map, or None when the kernel
    does not apply."""
    n, c, h, w = x.shape
    nhwc = x.permute(0, 2, 3, 1)
    if triton is None or n != 1 or not nhwc.is_contiguous() or c > 512 or (c & (c - 1)):
        return None
    out = torch.empty(1, c, 2 * h, 2 * w, device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    bp = max(1, 8192 // c)
    _upsample2x_nhwc[(-(-h * w // bp),)](nhwc, out, h * w, w, C=c, BP=bp, num_warps=4)
    return out


_coefficients_off = False  # True: the scale and the offset of a group norm by torch kernels, for a comparison


def _group_stats_nhwc(x: Tensor, groups: int, bias: Tensor | None = None, norm: tuple | None = None) -> tuple[Tensor, Tensor] | None:
    """(var, mean) of shape (1, groups, 1) of a batch-1 channels_last fp32 map (plus bias per channel), or None when the
    kernels do not apply. With norm = (weight, bias, eps) of a group norm: the scale a and the offset b of its affine
    form a * x + b, each of shape (channels,), from the kernel that merges the partial sums."""
    n, c, h, w = x.shape
    nhwc = x.permute(0, 2, 3, 1)
    if triton is None or n != 1 or not nhwc.is_contiguous() or c % groups or c > 512 or (c & (c - 1)):
        return None
    pixels = h * w
    bp = max(1, 8192 // c)
    nblk = -(-pixels // bp)
    given = getattr(x, "stats", None)  # left by the residual kernel that made x
    if given is not None and bias is None and given[2] == (pixels, bp, groups):
        pm, pm2 = given[:2]
    else:
        pm = torch.empty(nblk * groups, device=x.device, dtype=torch.float32)
        pm2 = torch.empty_like(pm)
        _gn_partial[(nblk,)](nhwc, bias if bias is not None else nhwc, pm, pm2, pixels, nblk, C=c, G=groups, BP=bp,
                             HAS_BIAS=bias is not None, num_warps=8)
    if norm is not None:
        a = torch.empty(c, device=x.device, dtype=torch.float32)
        b = torch.empty_like(a)
        _gn_coefficients[(groups,)](pm, pm2, norm[0], norm[1], a, b, nblk, pixels, norm[2], CG=c // groups, G=groups, BP=bp,
                                    BLOCK=1024, num_warps=4)
        return a, b
    mean = torch.empty(1, groups, 1, device=x.device, dtype=torch.float32)
    var = torch.empty_like(mean)
    _gn_combine[(groups,)](pm, pm2, mean, var, nblk, pixels, CG=c // groups, G=groups, BP=bp, BLOCK=1024, num_warps=4)
    return var, mean


class GroupNorm(nn.GroupNorm):
    """On the GPU the group statistics come from one var_mean reduction instead of the slower moments kernel of
    native_group_norm, and the normalization is one pass with the swish that follows it. The values agree with
    F.group_norm to fp32 rounding."""

    def forward(self, x: Tensor, swish_after: bool = False, bias: Tensor | None = None) -> Tensor:
        """bias: a per-channel bias that the input has not had added yet (the normalized values are those of x + bias)."""
        if not x.is_cuda or x.dtype != torch.float32 or x.numel() == 0:
            if bias is not None:
                x = x + bias.view(1, -1, *(1,) * (x.dim() - 2))
            out = super().forward(x)
            return swish(out) if swish_after else out
        n, c = x.shape[:2]
        shape = (n, c) + (1,) * (x.dim() - 2)
        stats = None
        if x.dim() == 4 and not x.is_contiguous() and x.is_contiguous(memory_format=torch.channels_last):
            if (not _coefficients_off and n == 1 and _nhwc_ok(x) and self.weight.dtype == torch.float32
                    and self.weight.is_contiguous() and self.bias.is_contiguous()):
                made = _group_stats_nhwc(x, self.num_groups, bias, (self.weight, self.bias, self.eps))
                if made is not None:  # the statistics and the affine form of the norm, then the pass over the map
                    return _affine_nhwc(x, made[0], made[1], swish_after, bias.reshape(-1) if bias is not None else None)
            stats = _group_stats_nhwc(x, self.num_groups, bias)
            if stats is not None:
                var, mean = stats
        if stats is None:
            if bias is not None:
                x, bias = x + bias.view(shape), None
            if x.dim() == 4 and not x.is_contiguous() and x.is_contiguous(memory_format=torch.channels_last):
                grouped = x.permute(0, 2, 3, 1).reshape(n, -1, self.num_groups, c // self.num_groups)
                var, mean = torch.var_mean(grouped, dim=(1, 3), correction=0, keepdim=True)
                var, mean = var.reshape(n, self.num_groups, 1), mean.reshape(n, self.num_groups, 1)
            else:
                var, mean = torch.var_mean(x.reshape(n, self.num_groups, -1), dim=-1, correction=0, keepdim=True)
        per_channel = lambda t: t.expand(n, self.num_groups, c // self.num_groups).reshape(n, c)
        a = per_channel((var + self.eps).rsqrt()) * self.weight
        b = self.bias - per_channel(mean) * a
        y = _affine_nhwc(x, a.reshape(-1).contiguous(), b.reshape(-1).contiguous(), swish_after, bias.reshape(-1) if bias is not None else None) \
            if x.dim() == 4 and n == 1 else None
        if y is not None:
            return y
        if bias is not None:
            return _affine_swish_bias(x, bias.view(shape), a.view(shape), b.view(shape))
        return (_affine_swish if swish_after else _affine)(x, a.view(shape), b.view(shape))


def normalize(channels: int) -> GroupNorm:
    return GroupNorm(num_groups=32, num_channels=channels, eps=1e-6, affine=True)


if triton is not None:
    # The four channel blocks of a (H + 1, W + 1, 4, C) map to the (2H, 2W, C) map that they are the phases of, plus a
    # bias per channel: pixel (y, x) of block 2a + b is output pixel (2y - a, 2x - b). Each program moves BP input pixels.
    @triton.jit(do_not_specialize=["P", "H", "W"])
    def _interleave_bias(x_ptr, bias_ptr, y_ptr, P, H, W, C: tl.constexpr, BP: tl.constexpr):
        rows = tl.program_id(0).to(tl.int64) * BP + tl.arange(0, BP)
        valid = rows < P
        py = rows // (W + 1)
        px = rows - py * (W + 1)
        cols = tl.arange(0, C)
        bias = tl.load(bias_ptr + cols)[None, :]
        for k in tl.static_range(4):
            a = k // 2
            b = k % 2
            ok = (valid & (py >= a) & (py < H + a) & (px >= b) & (px < W + b))[:, None]
            v = tl.load(x_ptr + (rows[:, None] * 4 + k) * C + cols[None, :], mask=ok, other=0.0)
            tl.store(y_ptr + ((2 * py - a) * (2 * W) + (2 * px - b))[:, None] * C + cols[None, :], v + bias, mask=ok)


_subpixel_off = False  # True: nearest upsample, 3x3 convolution and bias add, for a comparison


class Upsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, padding=1)

    def phase_weight(self) -> Tensor:
        """The 3x3 convolution of the nearest 2x upsampled map as a 2x2 convolution (padding 1) of the map itself with
        4 x C channels: output pixel (2i + a, 2j + b) is pixel (i + a, j + b) of channel block 2a + b. The 3x3 taps that
        read the same input pixel are summed (in fp64, rounded once), so a block has 4 taps instead of 9."""
        weight = self.conv.weight
        cached = self.__dict__.get("_phase")
        if cached is None or cached[0] is not weight or cached[1] != weight.data_ptr():
            c_out, c_in = weight.shape[:2]
            fold = torch.tensor([[[1, 0, 0], [0, 1, 1]], [[1, 1, 0], [0, 0, 1]]], dtype=torch.float64, device=weight.device)
            phases = torch.einsum("aud,ocde,bve->abocuv", fold, weight.double(), fold).reshape(4 * c_out, c_in, 2, 2)
            cached = self._phase = (weight, weight.data_ptr(), phases.float().contiguous(memory_format=torch.channels_last))
        return cached[2]

    def forward(self, x: Tensor) -> Tensor:
        nhwc = x.is_cuda and x.dtype == torch.float32 and x.dim() == 4 and not x.is_contiguous() \
            and x.is_contiguous(memory_format=torch.channels_last)
        n, c, h, w = x.shape if x.dim() == 4 else (0, 0, 0, 0)
        if nhwc and triton is not None and not _subpixel_off and n == 1 and c <= 512 and not (c & (c - 1)):
            blocks = F.conv2d(x, self.phase_weight(), None, padding=1)  # (1, 4c, h + 1, w + 1)
            if blocks.permute(0, 2, 3, 1).is_contiguous():
                out = torch.empty(1, c, 2 * h, 2 * w, device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
                bp = max(1, 8192 // c)
                pixels = (h + 1) * (w + 1)
                _interleave_bias[(-(-pixels // bp),)](blocks, self.conv.bias, out, pixels, h, w, C=c, BP=bp, num_warps=4)
                return out
        up = _upsample_nhwc(x) if nhwc else None
        return self.conv(up if up is not None else F.interpolate(x, scale_factor=2.0, mode="nearest"))


_bands_off = False  # True: every 3x3 convolution of a map as one call, for a comparison
# (channels in, channels out, height, width) of a 3x3 convolution of the decoder -> the count of bands of its rows that
# _conv_bands runs it on. cuDNN picks the kernel of a convolution by its shape, and a slow one for some maps: the 256
# to 256 channel convolutions of the half-size maps of every image near 1 MP take 720-920 us in one call, where the
# same count of products takes 410-470 us on the other maps of the decoder and on bands of these maps. Measured on the
# B200 for the decoder maps of 17 image sizes (256 x 256 to 2048 x 2048), one call against 2, 4 and 8 bands with the
# seam rows, the least of 5 loops each: the shapes where bands take at least 6% less, with the two times.
BANDS = {
    (256, 256, 608, 416): 8,  # 921 -> 430 us
    (256, 256, 416, 608): 2,  # 909 -> 410 us
    (256, 256, 672, 384): 8,  # 877 -> 435 us
    (256, 128, 1344, 768): 2,  # 973 -> 805 us
    (128, 128, 1344, 768): 2,  # 544 -> 436 us
    (256, 256, 576, 448): 2,  # 817 -> 425 us
    (256, 256, 384, 672): 2,  # 839 -> 436 us
    (256, 256, 624, 416): 8,  # 878 -> 468 us
    (256, 256, 512, 512): 2,  # 719 -> 417 us
    (256, 256, 688, 384): 8,  # 851 -> 431 us
    (256, 128, 1376, 768): 2,  # 998 -> 829 us
    (128, 128, 1376, 768): 2,  # 548 -> 438 us
    (256, 256, 592, 448): 2,  # 884 -> 421 us
    (256, 256, 576, 464): 2,  # 875 -> 470 us
    (256, 256, 768, 512): 8,  # 1074 -> 643 us
    (256, 256, 544, 960): 2,  # 1235 -> 832 us
    (256, 256, 1024, 1024): 8,  # 2312 -> 1634 us
    (128, 128, 2048, 2048): 2,  # 1732 -> 1600 us
    (256, 256, 512, 2048): 2,  # 1907 -> 1680 us
    (512, 256, 1256, 840): 4,  # 3296 -> 3020 us
    (256, 256, 1256, 840): 8,  # 2759 -> 1605 us
    (128, 128, 2512, 1680): 2,  # 2036 -> 1813 us
    (128, 3, 2512, 1680): 2,  # 982 -> 873 us
}


def _conv_bands(x: Tensor, weight: Tensor, bias: Tensor | None, bands: int) -> Tensor:
    """F.conv2d(x, weight, bias, padding=1) of a batch-1 channels_last map by a call on its rows as a batch of `bands`
    bands (a view: the bands lie end to end in memory). The padding of a band is wrong for the two rows at each seam:
    these come from a second call on the four rows around each seam, with no padding along the height."""
    _, c, h, w = x.shape
    rows = h // bands
    xb = x.permute(0, 2, 3, 1).reshape(bands, rows, w, c)
    yb = F.conv2d(xb.permute(0, 3, 1, 2), weight, bias, padding=1).permute(0, 2, 3, 1)
    seams = torch.cat((xb[:-1, -2:], xb[1:, :2]), dim=1)  # (bands - 1, 4, w, c)
    ys = F.conv2d(seams.permute(0, 3, 1, 2), weight, bias, padding=(0, 1)).permute(0, 2, 3, 1)  # (bands - 1, 2, w, c_out)
    yb[:-1, -1] = ys[:, 0]
    yb[1:, 0] = ys[:, 1]
    return yb.reshape(1, h, w, -1).permute(0, 3, 1, 2)


def _conv3x3(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
    """F.conv2d(x, weight, bias, padding=1), on the bands of BANDS for the shapes it lists."""
    bands = 1
    if (not _bands_off and x.is_cuda and x.dim() == 4 and x.shape[0] == 1 and x.dtype == torch.float32
            and tuple(weight.shape[2:]) == (3, 3) and x.permute(0, 2, 3, 1).is_contiguous()):
        bands = BANDS.get((x.shape[1], weight.shape[0], x.shape[2], x.shape[3]), 1)
    if bands == 1 or x.shape[2] % bands or x.shape[2] // bands < 4:
        return F.conv2d(x, weight, bias, padding=1)
    return _conv_bands(x, weight, bias, bands)


# The 3x3 convolutions of a ResNet block as FP16 tensor-core GEMMs with an fp32 accumulator and an fp32 result (quack):
# a TF32 kernel rounds its inputs to nearest at 11 significant bits, which is the cast to a half, so the products are
# those of the cuDNN TF32 convolution, summed in another order (equal to 2-7e-6), at 1.1-1.2 PFLOP/s in place of
# 0.65-0.74 (512 to 512 channels on 256 x 256: 436 -> 254 us; 256 to 256 on 512 x 512: 615, or 417-431 in bands,
# -> 279 us; 128 to 128 on 1024 x 1024 with 256 x 128 tiles: 486 -> 385 us). The whole decode in 1 s loops on the B200:
# 20.4 -> 18.4 ms at 1024 x 1024, 31.1 -> 27.9 at 1024 x 1536, 97.4 -> 90.4 at 2048 x 2048, 5.17 -> 4.70 at 512 x 512;
# 1.90 -> 2.10 ms at 256 x 256 with every map, so maps under GEMM_PIXELS keep cuDNN.
GEMM_CONV = True
GEMM_PIXELS = 16384  # the least count of pixels of a map for it
GEMM_BYTES = 2 << 30  # the most bytes of a buffer R: a larger map keeps the cuDNN convolution (peak memory at 4 MP)
_gemm = None  # (gemm_tuned.fn, config of wide tiles, config of narrow tiles), or False when quack cannot be imported


def _gemm_kernels():
    global _gemm
    if _gemm is None:
        try:
            from quack.gemm_config import GemmConfig
            from quack.gemm_interface import gemm_tuned
            config = lambda n: GemmConfig(tile_m=256, tile_n=n, cluster_m=2, cluster_n=1, pingpong=False, device_capacity=10)
            _gemm = (gemm_tuned.fn, config(256), config(128))
        except Exception as error:
            _gemm = False
            print(f"autoencoder: FP16 GEMM convolutions disabled: {error!r}", flush=True)
    return _gemm


def _rows3(x: Tensor, a: Tensor, b: Tensor, bias: Tensor | None, padded: bool, h: int, w: int, c: int) -> Tensor:
    """The buffer R of the swish of a * (x + bias) + b, for x a (h, w, c) map in memory (padded: h rows of w + 2)."""
    r = torch.empty(h * (w + 2) + 2, 3, c, device=x.device, dtype=torch.float16)
    grid = r[:h * (w + 2)].view(h, w + 2, 3, c)  # what no pixel of the map is written to stays zero
    grid[:, 0] = 0
    grid[:, w + 1] = 0
    grid[0, :, 0] = 0
    grid[h - 1, :, 2] = 0
    r[h * (w + 2):] = 0
    bp = max(1, AFFINE_ELEMENTS // c)
    _affine_rows3_kernel[(-(-h * w // bp),)](x, bias if bias is not None else a, a, b, r, h * w, w, h, C=c, BP=bp,
                                             HAS_BIAS=bias is not None, PADDED=padded, num_warps=AFFINE_WARPS)
    return r


def _conv_gemm(r: Tensor, conv: nn.Conv2d, h: int, w: int) -> Tensor:
    """The 3x3 convolution (padding 1, no bias) of the map in the buffer R, as a padded (h (w + 2), c_out) fp32 map."""
    run, wide, narrow = _gemm_kernels()
    weight = conv.weight
    c_out, c = weight.shape[:2]
    cached = conv.__dict__.get("_rows3_weight")
    if cached is None or cached[0] is not weight or cached[1] != weight.data_ptr():  # (c_out, 9 c) in the order (kx, ky, c_in)
        cached = conv._rows3_weight = (weight, weight.data_ptr(), weight.permute(0, 3, 2, 1).reshape(c_out, 9 * c).half().contiguous())
    out = torch.empty(h * (w + 2), c_out, device=r.device, dtype=torch.float32)
    run(r.view(-1).as_strided((h * (w + 2), 9 * c), (3 * c, 1)), cached[2].T, out, config=wide if c_out >= 256 else narrow)
    return out


def _resnet_gemm(block: "ResnetBlock", x: Tensor, groups: int) -> Tensor | None:
    """ResnetBlock.forward with its two 3x3 convolutions as FP16 GEMMs, or None when it does not apply."""
    if (not GEMM_CONV or triton is None or not _nhwc_ok(x) or _coefficients_off or x.shape[1] < 128
            or x.shape[2] * x.shape[3] < GEMM_PIXELS or not _gemm_kernels()):
        return None
    _, c, h, w = x.shape
    c_out, pixels, norm1, norm2 = block.out_channels, h * w, block.norm1, block.norm2
    if 6 * h * (w + 2) * max(c, c_out) > GEMM_BYTES:
        return None
    made = _group_stats_nhwc(x, norm1.num_groups, None, (norm1.weight, norm1.bias, norm1.eps))
    if made is None:
        return None
    hidden = _conv_gemm(_rows3(x, made[0], made[1], None, False, h, w, c), block.conv1, h, w)
    g = norm2.num_groups
    bp = max(1, 8192 // c_out)
    nblk = -(-pixels // bp)
    pm = torch.empty(nblk * g, device=x.device, dtype=torch.float32)
    pm2 = torch.empty_like(pm)
    _gn_partial_padded[(nblk,)](hidden, block.conv1.bias, pm, pm2, pixels, nblk, w, C=c_out, G=g, BP=bp, num_warps=8)
    a = torch.empty(c_out, device=x.device, dtype=torch.float32)
    b = torch.empty_like(a)
    _gn_coefficients[(g,)](pm, pm2, norm2.weight, norm2.bias, a, b, nblk, pixels, norm2.eps, CG=c_out // g, G=g, BP=bp,
                           BLOCK=1024, num_warps=4)
    hidden = _conv_gemm(_rows3(hidden, a, b, block.conv1.bias, True, h, w, c_out), block.conv2, h, w)
    bx = None
    if block.in_channels != c_out:
        x, bx = block.nin_shortcut._conv_forward(x, block.nin_shortcut.weight, None), block.nin_shortcut.bias
    y = torch.empty(1, c_out, h, w, device=x.device, dtype=x.dtype, memory_format=torch.channels_last)
    stats = bool(groups) and not _producer_off and c_out % groups == 0
    bp = max(1, (8192 if stats else 4096) // c_out)
    nblk = -(-pixels // bp)
    if stats:
        pm = torch.empty(nblk * groups, device=x.device, dtype=torch.float32)
        pm2 = torch.empty_like(pm)
    _residual_padded_kernel[(nblk,)](x, bx if bx is not None else block.conv2.bias, hidden, block.conv2.bias, y, pm, pm2, pixels,
                                     nblk, w, C=c_out, G=groups if stats else 1, BP=bp, HAS_BX=bx is not None, STATS=stats,
                                     num_warps=8)
    if stats:
        y.stats = (pm, pm2, (pixels, bp, groups))
    return y


class Downsample(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.conv = nn.Conv2d(channels, channels, 3, stride=2, padding=0)

    def forward(self, x: Tensor) -> Tensor:
        return self.conv(F.pad(x, (0, 1, 0, 1)))


class ResnetBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int):
        super().__init__()
        self.in_channels, self.out_channels = in_channels, out_channels
        self.norm1 = normalize(in_channels)
        self.conv1 = nn.Conv2d(in_channels, out_channels, 3, padding=1)
        self.norm2 = normalize(out_channels)
        self.dropout = nn.Dropout(0.0)
        self.conv2 = nn.Conv2d(out_channels, out_channels, 3, padding=1)
        if in_channels != out_channels:
            self.nin_shortcut = nn.Conv2d(in_channels, out_channels, 1)

    def forward(self, x: Tensor, groups: int = 0) -> Tensor:
        """groups: of the group norm that reads the result next, when one does (see _residual_nhwc)."""
        if x.is_cuda and x.dtype == torch.float32 and x.numel() > 0:
            y = _resnet_gemm(self, x, groups)
            if y is not None:
                return y
            h = _conv3x3(self.norm1(x, True), self.conv1.weight)
            h = _conv3x3(self.norm2(h, True, self.conv1.bias), self.conv2.weight)
            bias = lambda conv: conv.bias.view(1, -1, 1, 1)
            if self.in_channels != self.out_channels:
                x = self.nin_shortcut._conv_forward(x, self.nin_shortcut.weight, None)
                y = _residual_nhwc(x, self.nin_shortcut.bias, h, self.conv2.bias, groups)
                return y if y is not None else _residual_bias2(x, bias(self.nin_shortcut), h, bias(self.conv2))
            y = _residual_nhwc(x, None, h, self.conv2.bias, groups)
            if y is not None:
                return y
            return _residual_bias(x, h, bias(self.conv2))
        h = self.conv1(self.norm1(x, True))
        h = self.conv2(self.norm2(h, True))
        if self.in_channels != self.out_channels:
            x = self.nin_shortcut(x)
        return x + h


def _split_tf32(x: Tensor) -> tuple[Tensor, Tensor]:
    """x = hi + lo with hi holding the 10 leading mantissa bits (exact in TF32) and lo the remainder."""
    hi = (x.contiguous().view(torch.int32) & -8192).view(torch.float32).view(x.shape)
    return hi, x - hi


def _attention_separate(q: Tensor, k: Tensor, v: Tensor, chunk: int = 4096) -> Tensor:
    """Single-head attention over (1, C, H, W) maps, as three TF32 tensor-core products per matmul (about fp32
    accuracy), in blocks of query rows so the score matrix stays small; returns (1, C, H, W)."""
    _, c, height, width = q.shape
    flat = lambda t: t.permute(0, 2, 3, 1).reshape(height * width, c).t() if t.is_contiguous(memory_format=torch.channels_last) and not t.is_contiguous() else t.reshape(c, height * width)
    q, k, v = (flat(t) for t in (q, k, v))
    kh, kl = _split_tf32(k)
    vh, vl = _split_tf32(v.t())
    out = torch.empty(height * width, c, device=q.device, dtype=torch.float32)
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        for start in range(0, height * width, chunk):
            qh, ql = _split_tf32(q[:, start:start + chunk].t())
            scores = torch.addmm(qh @ kh, qh, kl)
            scores = torch.addmm(scores, ql, kh).mul_(1.0 / math.sqrt(c))
            ph, pl = _split_tf32(torch.softmax(scores, dim=-1))
            o = torch.addmm(ph @ vh, ph, vl)
            out[start:start + chunk] = torch.addmm(o, pl, vh)
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    return out.t().reshape(1, c, height, width)


if triton is not None:
    # One row of attention scores per program: p = softmax(scale * s), written over s, in three passes over the row.
    # The exponentials are not stored: the third pass computes them again from the scores.
    @triton.jit(do_not_specialize=["N"])
    def _softmax_rows(s_ptr, N, scale, BN: tl.constexpr):
        base = tl.program_id(0).to(tl.int64) * N
        offs = tl.arange(0, BN)
        best = tl.full([BN], float("-inf"), tl.float32)
        for start in range(0, N, BN):
            idx = start + offs
            best = tl.maximum(best, tl.load(s_ptr + base + idx, mask=idx < N, other=float("-inf")) * scale)
        top = tl.max(best, axis=0)
        acc = tl.zeros([BN], tl.float32)
        for start in range(0, N, BN):
            idx = start + offs
            acc += tl.exp(tl.load(s_ptr + base + idx, mask=idx < N, other=float("-inf")) * scale - top)
        total = tl.sum(acc, axis=0)
        for start in range(0, N, BN):
            idx = start + offs
            ok = idx < N
            p = tl.exp(tl.load(s_ptr + base + idx, mask=ok, other=float("-inf")) * scale - top) / total
            tl.store(s_ptr + base + idx, p, mask=ok)


_attn_off = False  # True: the hi/lo products and torch.softmax, for a comparison


def _attention_tf32(q: Tensor, k: Tensor, v: Tensor, chunk: int = 4096) -> Tensor:
    """Single-head attention over (1, C, H, W) maps in blocks of query rows: the scores are one TF32 tensor-core
    product, the softmax kernel writes p over them, and p x v is one TF32 product; returns (1, C, H, W). A TF32 product
    rounds its inputs to 11 bits, as every 3x3 convolution of the decoder does. Over the thousands of positions that a
    row attends to, the output is as close to an fp64 attention as that of the hi/lo products of _attention_separate
    (mean error 1e-5 at 1 MP and 4e-5 at 4 MP for both, on values of 0.2)."""
    if triton is None or _attn_off:
        return _attention_separate(q, k, v, chunk)
    _, c, height, width = q.shape
    n = height * width
    flat = lambda t: t.permute(0, 2, 3, 1).reshape(n, c) if t.is_contiguous(memory_format=torch.channels_last) else t.reshape(c, n).t()
    q, kt, v = flat(q).contiguous(), flat(k).t(), flat(v).contiguous()
    rows = min(chunk, n)
    out = torch.empty(n, c, device=q.device, dtype=torch.float32)
    s = torch.empty(rows, n, device=q.device, dtype=torch.float32)
    previous = torch.backends.cuda.matmul.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = True
    try:
        for start in range(0, n, rows):
            m = min(rows, n - start)
            torch.mm(q[start:start + m], kt, out=s[:m])
            _softmax_rows[(m,)](s, n, 1.0 / math.sqrt(c), BN=2048, num_warps=8)
            torch.mm(s[:m], v, out=out[start:start + m])
    finally:
        torch.backends.cuda.matmul.allow_tf32 = previous
    return out.t().reshape(1, c, height, width)


class AttnBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.norm = normalize(channels)
        self.q = nn.Conv2d(channels, channels, 1)
        self.k = nn.Conv2d(channels, channels, 1)
        self.v = nn.Conv2d(channels, channels, 1)
        self.proj_out = nn.Conv2d(channels, channels, 1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.norm(x)
        b, c, height, width = h.shape
        if x.is_cuda and b == 1 and x.dtype == torch.float32 and height * width > 1024:
            return x + self.proj_out(_attention_tf32(self.q(h), self.k(h), self.v(h)).reshape(b, c, height, width))
        flat = lambda t: t.reshape(b, c, height * width).permute(0, 2, 1).unsqueeze(1).contiguous()
        h = F.scaled_dot_product_attention(flat(self.q(h)), flat(self.k(h)), flat(self.v(h)))
        return x + self.proj_out(h.squeeze(1).permute(0, 2, 1).reshape(b, c, height, width))


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.quant_conv = nn.Conv2d(2 * EMBED_DIM, 2 * EMBED_DIM, 1)
        self.conv_in = nn.Conv2d(3, CH, 3, padding=1)
        self.down = nn.ModuleList()
        block_in = CH
        for level, mult in enumerate(CH_MULT):
            down = nn.Module()
            down.block = nn.ModuleList()
            down.attn = nn.ModuleList()
            for _ in range(NUM_RES_BLOCKS):
                down.block.append(ResnetBlock(block_in, CH * mult))
                block_in = CH * mult
            if level != len(CH_MULT) - 1:
                down.downsample = Downsample(block_in)
            self.down.append(down)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(block_in, block_in)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(block_in, block_in)
        self.norm_out = normalize(block_in)
        self.conv_out = nn.Conv2d(block_in, 2 * EMBED_DIM, 3, padding=1)

    def forward(self, x: Tensor) -> Tensor:
        h = self.conv_in(x)
        for level, down in enumerate(self.down):
            for block in down.block:
                h = block(h)
            if level != len(CH_MULT) - 1:
                h = down.downsample(h)
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h)))
        return self.quant_conv(self.conv_out(self.norm_out(h, True)))


class Decoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.post_quant_conv = nn.Conv2d(EMBED_DIM, EMBED_DIM, 1)
        block_in = CH * CH_MULT[-1]
        self.conv_in = nn.Conv2d(EMBED_DIM, block_in, 3, padding=1)
        self.mid = nn.Module()
        self.mid.block_1 = ResnetBlock(block_in, block_in)
        self.mid.attn_1 = AttnBlock(block_in)
        self.mid.block_2 = ResnetBlock(block_in, block_in)
        self.up = nn.ModuleList()
        for level in reversed(range(len(CH_MULT))):
            up = nn.Module()
            up.block = nn.ModuleList()
            up.attn = nn.ModuleList()
            for _ in range(NUM_RES_BLOCKS + 1):
                up.block.append(ResnetBlock(block_in, CH * CH_MULT[level]))
                block_in = CH * CH_MULT[level]
            if level != 0:
                up.upsample = Upsample(block_in)
            self.up.insert(0, up)
        self.norm_out = normalize(block_in)
        self.conv_out = nn.Conv2d(block_in, 3, 3, padding=1)

    def forward(self, z: Tensor) -> Tensor:
        h = self.conv_in(self.post_quant_conv(z))
        groups = self.norm_out.num_groups  # every norm of the decoder has as many
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h, groups)), groups)
        for level in reversed(range(len(CH_MULT))):
            blocks = self.up[level].block
            for i, block in enumerate(blocks):  # the last block of a level goes to the upsampling, or to norm_out
                h = block(h, groups if i + 1 < len(blocks) or level == 0 else 0)
            if level != 0:
                h = self.up[level].upsample(h)
        return _conv3x3(self.norm_out(h, True), self.conv_out.weight, self.conv_out.bias)


class AutoEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.encoder = Encoder()
        self.decoder = Decoder()
        self.bn_eps = 1e-4
        self.bn = nn.BatchNorm2d(LATENT_CHANNELS, eps=self.bn_eps, affine=False, track_running_stats=True)

    @torch.inference_mode()
    def encode(self, image: Tensor) -> tuple[Tensor, Tensor]:
        """image (3, H, W) in [-1, 1] -> tokens (h*w, 128) and ids (h*w, 4) = (0, row, col, 0)."""
        mean, _ = self.encoder(image.unsqueeze(0)).chunk(2, dim=1)
        z = mean.reshape(1, EMBED_DIM, mean.shape[2] // 2, 2, mean.shape[3] // 2, 2).permute(0, 1, 3, 5, 2, 4)
        z = self.bn(z.reshape(1, LATENT_CHANNELS, mean.shape[2] // 2, mean.shape[3] // 2))
        h, w = z.shape[2:]
        return z[0].permute(1, 2, 0).reshape(h * w, LATENT_CHANNELS), latent_ids(h, w, z.device)

    @torch.inference_mode()
    def decode(self, tokens: Tensor, ids: Tensor, shape: tuple[int, int] | None = None) -> Tensor:
        """tokens (h*w, 128) in id order -> image (3, H, W) in [-1, 1]. shape: (h, w) when the caller knows it; reading it
        from the ids waits for the kernels that make the tokens, and the kernels of the decoder are then launched late."""
        h, w = shape or (int(ids[:, 1].max()) + 1, int(ids[:, 2].max()) + 1)
        z = tokens.float().reshape(h, w, LATENT_CHANNELS).permute(2, 0, 1).unsqueeze(0)
        z = z * torch.sqrt(self.bn.running_var.view(1, -1, 1, 1) + self.bn_eps) + self.bn.running_mean.view(1, -1, 1, 1)
        z = z.reshape(1, EMBED_DIM, 2, 2, h, w).permute(0, 1, 4, 2, 5, 3).reshape(1, EMBED_DIM, 2 * h, 2 * w)
        if z.is_cuda:
            if not getattr(self, "_channels_last", False):
                self.decoder.to(memory_format=torch.channels_last)
                self._channels_last = True
            z = z.contiguous(memory_format=torch.channels_last)
            if h * w <= GRAPH_MAX_TOKENS and not _graph_off:
                return self._replay(z)
        return self.decoder(z)[0]

    def _replay(self, z: Tensor) -> Tensor:
        """The decoder on a small map as a CUDA graph per shape: the kernels of the eager call without the CPU work
        between them, which is most of the time of such a decode. The first call of a shape runs eagerly (it warms the
        kernels up) and records the graph, which is kept only if its replay gives the bits of the eager call."""
        graphs = self.__dict__.setdefault("_decode_graphs", {})
        key = tuple(z.shape)
        if key not in graphs:
            out = self.decoder(z)[0]
            try:
                static = z.clone(memory_format=torch.channels_last)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    result = self.decoder(static)[0]
                graph.replay()
                graphs[key] = (graph, static, result) if torch.equal(result, out) else None
                if graphs[key] is None:
                    print(f"autoencoder: the CUDA graph of {key} gives other values, running eagerly", flush=True)
            except Exception as error:  # this shape stays eager
                graphs[key] = None
                print(f"autoencoder CUDA graph capture failed, running eagerly: {error!r}", flush=True)
            return out
        if graphs[key] is None:
            return self.decoder(z)[0]
        graph, static, result = graphs[key]
        static.copy_(z)
        graph.replay()
        return result.clone()


def latent_ids(h: int, w: int, device: torch.device | str = "cpu") -> Tensor:
    rows, cols = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    zeros = torch.zeros_like(rows)
    return torch.stack([zeros, rows, cols, zeros], dim=-1).reshape(h * w, 4)


def latent_shape(height: int, width: int) -> tuple[int, int]:
    if height % DOWNSAMPLING_RATIO or width % DOWNSAMPLING_RATIO:
        raise ValueError(f"width and height must be multiples of {DOWNSAMPLING_RATIO}")
    return height // DOWNSAMPLING_RATIO, width // DOWNSAMPLING_RATIO
