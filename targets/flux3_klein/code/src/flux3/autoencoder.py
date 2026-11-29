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


_nhwc_off = False  # True: the jiterator kernels, for a comparison


def _nhwc_ok(*ts: Tensor) -> bool:
    t = ts[0]
    return (triton is not None and not _nhwc_off and t.dim() == 4 and t.shape[0] == 1 and t.shape[1] <= 512 and not (t.shape[1] & (t.shape[1] - 1))
            and all(u.shape == t.shape and u.permute(0, 2, 3, 1).is_contiguous() for u in ts))


def _affine_nhwc(x: Tensor, a: Tensor, b: Tensor, swish_after: bool, bias: Tensor | None) -> Tensor | None:
    if not _nhwc_ok(x):
        return None
    _, c, h, w = x.shape
    y = torch.empty_like(x)
    bp = max(1, 4096 // c)
    _affine_kernel[(-(-h * w // bp),)](x, bias if bias is not None else a, a, b, y, h * w, C=c, BP=bp,
                                       HAS_BIAS=bias is not None, SWISH=swish_after, num_warps=8)
    return y


def _residual_nhwc(x: Tensor, bx: Tensor | None, h: Tensor, bh: Tensor) -> Tensor | None:
    if not _nhwc_ok(x, h):
        return None
    _, c, hh, w = x.shape
    y = torch.empty_like(x)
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


def _group_stats_nhwc(x: Tensor, groups: int, bias: Tensor | None = None) -> tuple[Tensor, Tensor] | None:
    """(var, mean) of shape (1, groups, 1) of a batch-1 channels_last fp32 map (plus bias per channel), or None when the
    kernels do not apply."""
    n, c, h, w = x.shape
    nhwc = x.permute(0, 2, 3, 1)
    if triton is None or n != 1 or not nhwc.is_contiguous() or c % groups or c > 512 or (c & (c - 1)):
        return None
    pixels = h * w
    bp = max(1, 8192 // c)
    nblk = -(-pixels // bp)
    pm = torch.empty(nblk * groups, device=x.device, dtype=torch.float32)
    pm2 = torch.empty_like(pm)
    mean = torch.empty(1, groups, 1, device=x.device, dtype=torch.float32)
    var = torch.empty_like(mean)
    _gn_partial[(nblk,)](nhwc, bias if bias is not None else nhwc, pm, pm2, pixels, nblk, C=c, G=groups, BP=bp,
                         HAS_BIAS=bias is not None, num_warps=8)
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

    def forward(self, x: Tensor) -> Tensor:
        if x.is_cuda and x.dtype == torch.float32 and x.numel() > 0:
            h = self.conv1._conv_forward(self.norm1(x, True), self.conv1.weight, None)
            h = self.conv2._conv_forward(self.norm2(h, True, self.conv1.bias), self.conv2.weight, None)
            bias = lambda conv: conv.bias.view(1, -1, 1, 1)
            if self.in_channels != self.out_channels:
                x = self.nin_shortcut._conv_forward(x, self.nin_shortcut.weight, None)
                y = _residual_nhwc(x, self.nin_shortcut.bias, h, self.conv2.bias)
                return y if y is not None else _residual_bias2(x, bias(self.nin_shortcut), h, bias(self.conv2))
            y = _residual_nhwc(x, None, h, self.conv2.bias)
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
        h = self.mid.block_2(self.mid.attn_1(self.mid.block_1(h)))
        for level in reversed(range(len(CH_MULT))):
            for block in self.up[level].block:
                h = block(h)
            if level != 0:
                h = self.up[level].upsample(h)
        return self.conv_out(self.norm_out(h, True))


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
