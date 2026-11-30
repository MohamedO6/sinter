"""CUDA C++ kernels for the quantizers of a block: the layer-norm quantizer, the row quantizer of the MLP hidden and the
head quantizer of the attention output. Each gives the bits of the Triton kernel that it replaces
(fp8._layernorm_quantize_kernel, fp8._quantize_rows_kernel, fp8._quantize_heads_kernel): the same operations in the
same order, with 16-byte loads and the row kept in registers between the passes. And the layer norm with its modulation
written as bf16, for the linears that are not quantized."""

import torch

_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cstdint>

__device__ __forceinline__ uint32_t e4m3x2(float low, float high) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(high), "f"(low));
    return out;
}
// fp8._encode_e4m3: the correctly rounded xb / scale (Markstein) with neg = -scale, then the conversion, which saturates
// at +-448 as the clamp before it does there
__device__ __forceinline__ float quotient(float xb, float neg, float rcp) {
    float q0 = __fmul_rn(xb, rcp);
    return __fmaf_rn(__fmaf_rn(q0, neg, xb), rcp, q0);
}
__device__ __forceinline__ uint32_t encode2(uint32_t w, float neg, float rcp) {  // two bf16 values -> two bytes
    return e4m3x2(quotient(__uint_as_float(w << 16), neg, rcp), quotient(__uint_as_float(w & 0xFFFF0000u), neg, rcp));
}
__device__ __forceinline__ uint2 encode8(uint4 v, float neg, float rcp) {
    return make_uint2(encode2(v.x, neg, rcp) | (encode2(v.y, neg, rcp) << 16),
                      encode2(v.z, neg, rcp) | (encode2(v.w, neg, rcp) << 16));
}
__device__ __forceinline__ uint32_t peak2(uint32_t w) { return max(w & 0x7FFFu, (w >> 16) & 0x7FFFu); }
__device__ __forceinline__ uint32_t peak8(uint4 v) { return max(max(peak2(v.x), peak2(v.y)), max(peak2(v.z), peak2(v.w))); }
// the row scale of a peak given as the bits of a bf16 value in the upper half
__device__ __forceinline__ float scale_of(uint32_t bits) {
    return fmaxf(__fmul_rn(__uint_as_float(bits), 0.002232142857142857f), 1e-12f);
}
__device__ __forceinline__ uint32_t bf16_bits(float v) { return __bfloat16_as_ushort(__float2bfloat16_rn(v)); }
__device__ __forceinline__ float bf16_round(float v) { return __uint_as_float(bf16_bits(v) << 16); }

// ---- rows of NL * 1024 bf16 values: one block of 128 threads per row, the row read once
template <int NL>
__global__ void __launch_bounds__(128) quantize_rows_kernel(const uint4* __restrict__ x, uint2* __restrict__ q,
                                                            float* __restrict__ qs) {
    __shared__ uint32_t part[4];
    int t = threadIdx.x;
    size_t base = (size_t)blockIdx.x * (NL * 128) + t;
    uint4 v[NL];
    uint32_t p = 0;
    #pragma unroll
    for (int n = 0; n < NL; n++) {
        v[n] = x[base + n * 128];
        p = max(p, peak8(v[n]));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) p = max(p, __shfl_xor_sync(0xffffffffu, p, o));
    if ((t & 31) == 0) part[t >> 5] = p;
    __syncthreads();
    p = max(max(part[0], part[1]), max(part[2], part[3]));
    float scale = scale_of(p << 16);
    if (t == 0) qs[blockIdx.x] = scale;
    float rcp = __fdiv_rn(1.0f, scale);
    #pragma unroll
    for (int n = 0; n < NL; n++) q[base + n * 128] = encode8(v[n], -scale, rcp);
}

// ---- the (1, H, valid, 128) bf16 attention output as rows of H * 128 values: one warp per row, half a warp per head
template <int H>
__global__ void __launch_bounds__(128) quantize_heads_kernel(const uint4* __restrict__ c, uint2* __restrict__ q,
        float* __restrict__ qs, int length, int valid, int64_t sh, int64_t sl) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= length) return;
    int l16 = lane & 15, half = lane >> 4;
    uint2* qr = q + (size_t)row * (H * 16) + l16;
    if (row >= valid) {
        #pragma unroll
        for (int n = 0; n < H / 2; n++) qr[(half + 2 * n) * 16] = make_uint2(0u, 0u);
        if (lane == 0) qs[row] = 1e-12f;
        return;
    }
    const uint4* cr = c + (size_t)row * sl + l16;
    uint4 v[H / 2];
    uint32_t p = 0;
    #pragma unroll
    for (int n = 0; n < H / 2; n++) {
        v[n] = cr[(size_t)(half + 2 * n) * sh];
        p = max(p, peak8(v[n]));
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) p = max(p, __shfl_xor_sync(0xffffffffu, p, o));
    float scale = scale_of(p << 16);
    if (lane == 0) qs[row] = scale;
    float rcp = __fdiv_rn(1.0f, scale);
    #pragma unroll
    for (int n = 0; n < H / 2; n++) qr[(half + 2 * n) * 16] = encode8(v[n], -scale, rcp);
}

// ---- layer norm, modulation and row quantization of rows of J * 512 bf16 values: one warp per row.
// The Triton kernel has 128 lanes of 4-element vectors: lane t = 32 * (2 * a + b) + 2 * i + e here is state [a][e] of
// thread 16 * b + i, which reads the vectors of that lane with its loads 2 * j + a.
__device__ __forceinline__ void welford_step(float val, float inv, float& mean, float& m2) {
    float delta = __fsub_rn(val, mean);
    float next = __fmaf_rn(delta, inv, mean);
    m2 = __fmaf_rn(delta, __fsub_rn(val, next), m2);
    mean = next;
}
__device__ __forceinline__ void welford_combine(float& m1, float& s1, float m2, float s2, float count) {
    float d = __fsub_rn(m1, m2);
    m1 = __fadd_rn(__fmul_rn(0.5f, m2), __fmul_rn(0.5f, m1));
    s1 = __fadd_rn(__fadd_rn(s2, s1), __fmul_rn(__fmul_rn(__fmul_rn(d, d), count), 0.5f));
}
__device__ __forceinline__ uint32_t modulate2(uint32_t w, uint32_t g, uint32_t sh, float mu, float rstd, float& peak) {
    float y0 = __fmul_rn(rstd, __fsub_rn(__uint_as_float(w << 16), mu));
    float y1 = __fmul_rn(rstd, __fsub_rn(__uint_as_float(w & 0xFFFF0000u), mu));
    float z0 = __fadd_rn(__fmul_rn(__uint_as_float(g << 16), y0), __uint_as_float(sh << 16));
    float z1 = __fadd_rn(__fmul_rn(__uint_as_float(g & 0xFFFF0000u), y1), __uint_as_float(sh & 0xFFFF0000u));
    peak = fmaxf(peak, fmaxf(fabsf(z0), fabsf(z1)));
    return bf16_bits(z0) | (bf16_bits(z1) << 16);
}
// The loads v of a lane of the warp of a row, and the mean and the reciprocal standard deviation of the row.
template <int J>
__device__ __forceinline__ void ln_stats(const uint4* __restrict__ x, size_t base, int lane, float eps, uint4* v,
                                         float& mu, float& rstd) {
    float mean[2][2] = {{0.f, 0.f}, {0.f, 0.f}}, m2[2][2] = {{0.f, 0.f}, {0.f, 0.f}};
    #pragma unroll
    for (int j = 0; j < J; j++) {
        v[2 * j] = x[base + (2 * j) * 32];
        v[2 * j + 1] = x[base + (2 * j + 1) * 32];
        #pragma unroll
        for (int ii = 0; ii < 4; ii++) {
            float inv = 1.0f / (float)(4 * j + ii + 1);
            #pragma unroll
            for (int a = 0; a < 2; a++) {
                uint4 w = v[2 * j + a];
                uint32_t lo = ii < 2 ? w.x : w.y, hi = ii < 2 ? w.z : w.w;
                float v0 = __uint_as_float((ii & 1) ? (lo & 0xFFFF0000u) : (lo << 16));
                float v1 = __uint_as_float((ii & 1) ? (hi & 0xFFFF0000u) : (hi << 16));
                welford_step(v0, inv, mean[a][0], m2[a][0]);
                welford_step(v1, inv, mean[a][1], m2[a][1]);
            }
        }
    }
    float count = 4.0f * J;
    #pragma unroll
    for (int o = 8; o > 0; o >>= 1) {
        bool upper = (lane & o) != 0;
        #pragma unroll
        for (int k = 0; k < 4; k++) {
            float m = mean[k >> 1][k & 1], s = m2[k >> 1][k & 1];
            float pm = __shfl_xor_sync(0xffffffffu, m, o), ps = __shfl_xor_sync(0xffffffffu, s, o);
            float lm = upper ? pm : m, ls = upper ? ps : s;
            welford_combine(lm, ls, upper ? m : pm, upper ? s : ps, count);
            mean[k >> 1][k & 1] = lm;
            m2[k >> 1][k & 1] = ls;
        }
        count *= 2.0f;
    }
    welford_combine(mean[0][0], m2[0][0], mean[0][1], m2[0][1], count);
    welford_combine(mean[1][0], m2[1][0], mean[1][1], m2[1][1], count);
    welford_combine(mean[0][0], m2[0][0], mean[1][0], m2[1][0], count * 2.0f);
    float m = __fadd_rn(mean[0][0], 0.0f), s = __fadd_rn(m2[0][0], 0.0f);
    float pm = __shfl_xor_sync(0xffffffffu, m, 16), ps = __shfl_xor_sync(0xffffffffu, s, 16);
    bool upper = (lane & 16) != 0;
    float sigma2 = upper ? ps : s;
    mu = upper ? pm : m;
    welford_combine(mu, sigma2, upper ? m : pm, upper ? s : ps, count * 4.0f);
    rstd = rsqrtf(__fadd_rn(__fdiv_rn(sigma2, (float)(J * 512)), eps));
}
// At least 4 blocks on an SM (128 registers a thread at most; the compiler takes 167 when free, which leaves room for
// 3): 14.5 -> 13.9 us at 4224 rows, 55 -> 49 us at 16512.
template <int J>
__global__ void __launch_bounds__(128, 4) ln_quantize_kernel(const uint4* __restrict__ x, const uint4* __restrict__ shift,
        const uint4* __restrict__ gain, uint2* __restrict__ q, float* __restrict__ qs, int64_t shift_stride,
        int64_t gain_stride, float eps, int rows, int b1, int b2, int b3) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    size_t base = (size_t)row * (J * 64) + lane;
    uint4 v[2 * J];
    float mu, rstd;
    ln_stats<J>(x, base, lane, eps, v, mu, rstd);

    int mrow = (row >= b1) + (row >= b2) + (row >= b3);
    const uint4* sc = (const uint4*)((const uint16_t*)gain + (size_t)mrow * gain_stride) + lane;
    const uint4* sh = (const uint4*)((const uint16_t*)shift + (size_t)mrow * shift_stride) + lane;
    float peak = 0.f;
    #pragma unroll
    for (int n = 0; n < 2 * J; n++) {
        uint4 c = sc[n * 32], h = sh[n * 32], w = v[n];
        w.x = modulate2(w.x, c.x, h.x, mu, rstd, peak);
        w.y = modulate2(w.y, c.y, h.y, mu, rstd, peak);
        w.z = modulate2(w.z, c.z, h.z, mu, rstd, peak);
        w.w = modulate2(w.w, c.w, h.w, mu, rstd, peak);
        v[n] = w;
    }
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, o));
    uint32_t p = __float_as_uint(peak);
    p = ((p + 0x7FFFu + ((p >> 16) & 1u)) >> 16) << 16;
    float qscale = scale_of(p);
    if (lane == 0) qs[row] = qscale;
    float rcp = __fdiv_rn(1.0f, qscale);
    #pragma unroll
    for (int n = 0; n < 2 * J; n++) q[base + n * 32] = encode8(v[n], -qscale, rcp);
}

// ---- layer norm and modulation of rows of J * 512 bf16 values, written as bf16: the statistics and the operations of
// ln_quantize_kernel, the gain made here as the bf16 1 + scale, one row of shift and scale for each row of x.
__device__ __forceinline__ uint32_t gain2(uint32_t c) {
    return bf16_bits(__fadd_rn(1.0f, __uint_as_float(c << 16))) | (bf16_bits(__fadd_rn(1.0f, __uint_as_float(c & 0xFFFF0000u))) << 16);
}
template <int J>
__global__ void __launch_bounds__(128) ln_modulate_kernel(const uint4* __restrict__ x, const uint4* __restrict__ shift,
        const uint4* __restrict__ scale, uint4* __restrict__ out, int64_t shift_stride, int64_t scale_stride, float eps,
        int rows) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= rows) return;
    size_t base = (size_t)row * (J * 64) + lane;
    uint4 v[2 * J];
    float mu, rstd;
    ln_stats<J>(x, base, lane, eps, v, mu, rstd);
    const uint4* sc = (const uint4*)((const uint16_t*)scale + (size_t)row * scale_stride) + lane;
    const uint4* sh = (const uint4*)((const uint16_t*)shift + (size_t)row * shift_stride) + lane;
    float peak = 0.f;
    #pragma unroll
    for (int n = 0; n < 2 * J; n++) {
        uint4 c = sc[n * 32], h = sh[n * 32], w = v[n];
        w.x = modulate2(w.x, gain2(c.x), h.x, mu, rstd, peak);
        w.y = modulate2(w.y, gain2(c.y), h.y, mu, rstd, peak);
        w.z = modulate2(w.z, gain2(c.z), h.z, mu, rstd, peak);
        w.w = modulate2(w.w, gain2(c.w), h.w, mu, rstd, peak);
        out[base + n * 32] = w;
    }
}

// ---- the text encoder (Qwen3-VL layers in bf16): each kernel gives the bits of the torch operations that it replaces ----
__device__ __forceinline__ float lo16(uint32_t w) { return __uint_as_float(w << 16); }
__device__ __forceinline__ float hi16(uint32_t w) { return __uint_as_float(w & 0xFFFF0000u); }
__device__ __forceinline__ uint32_t pack2(float low, float high) { return bf16_bits(low) | (bf16_bits(high) << 16); }
__device__ __forceinline__ uint32_t add2(uint32_t a, uint32_t b) {  // the bf16 sum of torch
    return pack2(__fadd_rn(lo16(a), lo16(b)), __fadd_rn(hi16(a), hi16(b)));
}
// weight * (x * r).to(bf16), the tail of the RMS norm of transformers
__device__ __forceinline__ uint32_t rms2(uint32_t x, uint32_t w, float r) {
    return pack2(__fmul_rn(lo16(w), bf16_round(__fmul_rn(lo16(x), r))), __fmul_rn(hi16(w), bf16_round(__fmul_rn(hi16(x), r))));
}
// the sum of torch's mean over the last dimension (Reduce.cuh with a vectorized input): t is the sum of this lane's
// four accumulators, ((a0 + a1) + a2) + a3; the warp adds with the offsets 16, 8, 4, 2, 1 and lane 0 holds the result
__device__ __forceinline__ float warp_sum(float t) {
    #pragma unroll
    for (int o = 16; o > 0; o >>= 1) t = __fadd_rn(t, __shfl_down_sync(0xffffffffu, t, o));
    return __shfl_sync(0xffffffffu, t, 0);
}
// h = a + b (when add) and y = weight * (h * rsqrt(mean(h^2) + eps)).to(bf16) on rows of J * 128 values, one warp per
// row: lane l sums the squares of the 4-value vectors l, l + 32, ... in the order of torch's mean
template <int J>
__global__ void __launch_bounds__(128) te_rms_norm_kernel(const uint2* __restrict__ a, const uint2* __restrict__ b,
        const uint2* __restrict__ weight, uint2* __restrict__ sum, uint2* __restrict__ out, float factor, float eps,
        int rows, int add) {
    int row = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (row >= rows) return;
    size_t base = (size_t)row * (J * 32) + lane;
    uint2 v[J];
    float acc[4] = {0.f, 0.f, 0.f, 0.f};
    #pragma unroll
    for (int j = 0; j < J; j++) {
        uint2 x = a[base + j * 32];
        if (add) {
            uint2 y = b[base + j * 32];
            x = make_uint2(add2(x.x, y.x), add2(x.y, y.y));
            sum[base + j * 32] = x;
        }
        v[j] = x;
        float f[4] = {lo16(x.x), hi16(x.x), lo16(x.y), hi16(x.y)};
        #pragma unroll
        for (int i = 0; i < 4; i++) acc[i] = __fadd_rn(acc[i], __fmul_rn(f[i], f[i]));
    }
    float t = warp_sum(__fadd_rn(__fadd_rn(__fadd_rn(acc[0], acc[1]), acc[2]), acc[3]));
    float r = rsqrtf(__fadd_rn(__fmul_rn(t, factor), eps));
    #pragma unroll
    for (int j = 0; j < J; j++) {
        uint2 w = weight[lane + j * 32];
        out[base + j * 32] = make_uint2(rms2(v[j].x, w.x, r), rms2(v[j].y, w.y, r));
    }
}
// (q * cos + rotate_half(q) * sin) of two bf16 values; p holds the partners of rotate_half with their signs
__device__ __forceinline__ uint32_t rope2(uint32_t z, uint32_t p, uint32_t c, uint32_t s) {
    return pack2(__fadd_rn(bf16_round(__fmul_rn(lo16(z), lo16(c))), bf16_round(__fmul_rn(lo16(p), lo16(s)))),
                 __fadd_rn(bf16_round(__fmul_rn(hi16(z), hi16(c))), bf16_round(__fmul_rn(hi16(p), hi16(s)))));
}
// one warp per position and head of q (HQ heads), k and v (HK heads each; rows of 128 values, row strides in 4-value
// units): the RMS norm of q and k over the head, their rotation, and the layout of the attention call, (heads, L, 128),
// with each head of k and v written REP times (repeat_kv)
template <int HQ, int HK, int REP>
__global__ void __launch_bounds__(128) te_qkv_kernel(const uint2* __restrict__ q, const uint2* __restrict__ k,
        const uint2* __restrict__ v, int64_t qs, int64_t ks, int64_t vs, const uint2* __restrict__ qw,
        const uint2* __restrict__ kw, const uint2* __restrict__ cs, const uint2* __restrict__ sn,
        uint2* __restrict__ qo, uint2* __restrict__ ko, uint2* __restrict__ vo, float factor, float eps, int L) {
    int unit = blockIdx.x * 4 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    int pos = unit / (HQ + 2 * HK), u = unit % (HQ + 2 * HK);
    if (pos >= L) return;
    if (u >= HQ + HK) {
        int g = u - HQ - HK;
        uint2 x = v[(size_t)pos * vs + g * 32 + lane];
        #pragma unroll
        for (int r = 0; r < REP; r++) vo[((size_t)(g * REP + r) * L + pos) * 32 + lane] = x;
        return;
    }
    bool isq = u < HQ;
    int h = isq ? u : u - HQ;
    uint2 x = isq ? q[(size_t)pos * qs + h * 32 + lane] : k[(size_t)pos * ks + h * 32 + lane];
    uint2 w = isq ? qw[lane] : kw[lane];
    float f[4] = {lo16(x.x), hi16(x.x), lo16(x.y), hi16(x.y)};
    float t = __fadd_rn(__fadd_rn(__fadd_rn(__fmul_rn(f[0], f[0]), __fmul_rn(f[1], f[1])), __fmul_rn(f[2], f[2])),
                        __fmul_rn(f[3], f[3]));
    float r = rsqrtf(__fadd_rn(__fmul_rn(warp_sum(t), factor), eps));
    uint2 z = make_uint2(rms2(x.x, w.x, r), rms2(x.y, w.y, r));
    uint2 p = make_uint2(__shfl_xor_sync(0xffffffffu, z.x, 16), __shfl_xor_sync(0xffffffffu, z.y, 16));
    if (lane < 16) p = make_uint2(p.x ^ 0x80008000u, p.y ^ 0x80008000u);  // -x2 in the first half
    uint2 c = cs[(size_t)pos * 32 + lane], s = sn[(size_t)pos * 32 + lane];
    uint2 e = make_uint2(rope2(z.x, p.x, c.x, s.x), rope2(z.y, p.y, c.y, s.y));
    if (isq) {
        qo[((size_t)h * L + pos) * 32 + lane] = e;
    } else {
        #pragma unroll
        for (int r = 0; r < REP; r++) ko[((size_t)(h * REP + r) * L + pos) * 32 + lane] = e;
    }
}
// silu(gate).to(bf16) * up with torch's SiLU, x / (1 + exp(-x)) in fp32
__device__ __forceinline__ float silu_mul(float x, float y) {
    return __fmul_rn(bf16_round(__fdiv_rn(x, __fadd_rn(1.0f, expf(-x)))), y);
}
__device__ __forceinline__ uint32_t silu_mul2(uint32_t g, uint32_t u) {
    return pack2(silu_mul(lo16(g), lo16(u)), silu_mul(hi16(g), hi16(u)));
}
// 8 values per thread; row strides in 8-value units
__global__ void te_silu_mul_kernel(const uint4* __restrict__ gate, const uint4* __restrict__ up, uint4* __restrict__ out,
                                   int64_t gs, int64_t us, int cols, int rows) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t row = i / cols;
    int c = (int)(i % cols);
    if (row >= (size_t)rows) return;
    uint4 g = gate[row * gs + c], u = up[row * us + c];
    out[i] = make_uint4(silu_mul2(g.x, u.x), silu_mul2(g.y, u.y), silu_mul2(g.z, u.z), silu_mul2(g.w, u.w));
}

// ---- the modulation chain of a step (dit.py): each kernel gives the bits of the torch operations that it replaces ----
// timestep_embedding: t (rows) bf16, or fp32 that is first cast to bf16 -> out (rows, 2 * half) bf16, cos | sin
__global__ void time_embed_kernel(const void* __restrict__ t, const float* __restrict__ freqs, uint16_t* __restrict__ out,
                                  int rows, int half, int f32) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = i / half, j = i % half;
    if (row >= rows) return;
    float v = f32 ? bf16_round(((const float*)t)[row]) : __uint_as_float((uint32_t)((const uint16_t*)t)[row] << 16);
    float arg = __fmul_rn(bf16_round(__fmul_rn(1000.0f, v)), freqs[j]);
    out[(size_t)row * (2 * half) + j] = (uint16_t)bf16_bits(cosf(arg));
    out[(size_t)row * (2 * half) + half + j] = (uint16_t)bf16_bits(sinf(arg));
}
// silu(a + b) on bf16 values: the bf16 sum, then torch's SiLU, x / (1 + exp(-x)) in fp32
__device__ __forceinline__ float silu_sum(float a, float b) {
    float x = bf16_round(__fadd_rn(a, b));
    return __fdiv_rn(x, __fadd_rn(1.0f, expf(-x)));
}
__device__ __forceinline__ uint32_t silu_sum2(uint32_t a, uint32_t b) {
    return pack2(silu_sum(lo16(a), lo16(b)), silu_sum(hi16(a), hi16(b)));
}
// a (rows, 8 * cols) and the one row b; 8 values per thread
__global__ void add_silu_kernel(const uint4* __restrict__ a, const uint4* __restrict__ b, uint4* __restrict__ out,
                                int cols, int rows) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t)rows * cols) return;
    uint4 x = a[i], y = b[i % cols];
    out[i] = make_uint4(silu_sum2(x.x, y.x), silu_sum2(x.y, y.y), silu_sum2(x.z, y.z), silu_sum2(x.w, y.w));
}
// the rows (shift | scale | gate) of the segments, 3 * 8 * k8 values each (a null row is zeros) -> out (4, count, 8 * k8):
// the rows of shift, of scale, of gate and of the bf16 1 + scale
__global__ void mod_compact_kernel(const uint4* __restrict__ r0, const uint4* __restrict__ r1, const uint4* __restrict__ r2,
                                   const uint4* __restrict__ r3, uint4* __restrict__ out, int count, int k8) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int s = i / k8, c = i % k8;
    if (s >= count) return;
    const uint4* r = s == 0 ? r0 : s == 1 ? r1 : s == 2 ? r2 : r3;
    uint4 sh = make_uint4(0u, 0u, 0u, 0u), sc = sh, g = sh;
    if (r != nullptr) {
        sh = r[c];
        sc = r[k8 + c];
        g = r[2 * k8 + c];
    }
    size_t plane = (size_t)count * k8;
    out[i] = sh;
    out[plane + i] = sc;
    out[2 * plane + i] = g;
    out[3 * plane + i] = make_uint4(gain2(sc.x), gain2(sc.y), gain2(sc.z), gain2(sc.w));
}

// ---- few rows (dit.Block._forward_few): kernels on the unit-scale bf16 product of the one GEMM for q, k, v and mlp_in
// q and k (the row and column scales, the RMS norm of each head of 128 values with eps 1e-6, the norm weight, the
// rotation of each pair) and v (the scales) of the 3 * H heads of a row at w. One block of 12 warps per row, a warp
// takes every twelfth head and a lane 4 values of it (a block of 4 warps is bound by its 18 heads in turn: 7.8 us at
// any row count). out (rows, 3 H, 64): each pair as two bf16 in an int32.
template <int H>
__global__ void __launch_bounds__(384) qkv_raw_kernel(const uint2* __restrict__ w, const float* __restrict__ rs,
        const float4* __restrict__ sw, const float4* __restrict__ norm, const float4* __restrict__ freqs,
        uint2* __restrict__ out, int64_t stride) {
    int row = blockIdx.x, lane = threadIdx.x & 31;
    float r = rs[row];
    float4 fa = freqs[(size_t)row * 64 + 2 * lane], fb = freqs[(size_t)row * 64 + 2 * lane + 1];
    const uint2* wr = (const uint2*)((const uint16_t*)w + (size_t)row * stride) + lane;
    uint2* orow = out + (size_t)row * (3 * H * 32) + lane;
    for (int head = threadIdx.x >> 5; head < 3 * H; head += 12) {
        uint2 v = wr[head * 32];
        float4 c = sw[head * 32 + lane];
        float x0 = __fmul_rn(lo16(v.x), __fmul_rn(c.x, r)), x1 = __fmul_rn(hi16(v.x), __fmul_rn(c.y, r));
        float x2 = __fmul_rn(lo16(v.y), __fmul_rn(c.z, r)), x3 = __fmul_rn(hi16(v.y), __fmul_rn(c.w, r));
        if (head < 2 * H) {
            float t = __fadd_rn(__fadd_rn(__fmul_rn(x0, x0), __fmul_rn(x1, x1)), __fadd_rn(__fmul_rn(x2, x2), __fmul_rn(x3, x3)));
            #pragma unroll
            for (int o = 16; o > 0; o >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xffffffffu, t, o));
            float n = rsqrtf(__fadd_rn(__fmul_rn(t, 0.0078125f), 1e-6f));
            float4 s = norm[(head < H ? 0 : H * 32) + lane];
            float a0 = __fmul_rn(__fmul_rn(x0, n), s.x), b0 = __fmul_rn(__fmul_rn(x1, n), s.y);
            float a1 = __fmul_rn(__fmul_rn(x2, n), s.z), b1 = __fmul_rn(__fmul_rn(x3, n), s.w);
            x0 = __fadd_rn(__fmul_rn(fa.x, a0), __fmul_rn(fa.y, b0));
            x1 = __fadd_rn(__fmul_rn(fa.z, a0), __fmul_rn(fa.w, b0));
            x2 = __fadd_rn(__fmul_rn(fb.x, a1), __fmul_rn(fb.y, b1));
            x3 = __fadd_rn(__fmul_rn(fb.z, a1), __fmul_rn(fb.w, b1));
        }
        orow[head * 32] = make_uint2(pack2(x0, x1), pack2(x2, x3));
    }
}
static bool aligned(const torch::Tensor& t) { return ((uintptr_t)t.data_ptr() & 15) == 0; }
#define STREAM c10::cuda::getCurrentCUDAStream().stream()

// x (M, 9216) bf16 -> q (M, 9216) bytes, qs (M) fp32
void quantize_rows(torch::Tensor x, torch::Tensor q, torch::Tensor qs) {
    TORCH_CHECK(x.size(1) == 9216 && aligned(x) && aligned(q));
    quantize_rows_kernel<9><<<x.size(0), 128, 0, STREAM>>>((const uint4*)x.data_ptr(), (uint2*)q.data_ptr(), qs.data_ptr<float>());
}

// c (1, 24, valid, 128) bf16 with strides sh, sl in values -> q (length, 3072) bytes, qs (length) fp32
void quantize_heads(torch::Tensor c, torch::Tensor q, torch::Tensor qs, int64_t valid, int64_t sh, int64_t sl) {
    TORCH_CHECK(q.size(1) == 3072 && aligned(c) && aligned(q) && sh % 8 == 0 && sl % 8 == 0);
    int64_t length = q.size(0);
    quantize_heads_kernel<24><<<(length + 3) / 4, 128, 0, STREAM>>>((const uint4*)c.data_ptr(), (uint2*)q.data_ptr(),
        qs.data_ptr<float>(), (int)length, (int)valid, sh / 8, sl / 8);
}

// x (M, 3072) bf16; shift and gain = bf16(1 + scale): bf16 rows of 3072 values, one per segment of rows ([0, b1),
// [b1, b2), [b2, b3), [b3, M)), with row strides in values -> q (M, 3072) bytes, qs (M) fp32
void ln_quantize(torch::Tensor x, torch::Tensor shift, torch::Tensor gain, torch::Tensor q, torch::Tensor qs,
                 int64_t shift_stride, int64_t gain_stride, double eps, int64_t b1, int64_t b2, int64_t b3) {
    TORCH_CHECK(x.size(1) == 3072 && aligned(x) && aligned(q) && aligned(shift) && aligned(gain)
                && shift_stride % 8 == 0 && gain_stride % 8 == 0);
    int64_t rows = x.size(0);
    ln_quantize_kernel<6><<<(rows + 3) / 4, 128, 0, STREAM>>>((const uint4*)x.data_ptr(), (const uint4*)shift.data_ptr(),
        (const uint4*)gain.data_ptr(), (uint2*)q.data_ptr(), qs.data_ptr<float>(), shift_stride, gain_stride, (float)eps,
        (int)rows, (int)b1, (int)b2, (int)b3);
}

// x (M, 3072) bf16; shift and scale: bf16 rows of 3072 values with row strides in values (0: one row for all rows of
// x) -> out (M, 3072) bf16
void ln_modulate(torch::Tensor x, torch::Tensor shift, torch::Tensor scale, torch::Tensor out, int64_t shift_stride,
                 int64_t scale_stride, double eps) {
    TORCH_CHECK(x.size(1) == 3072 && aligned(x) && aligned(out) && aligned(shift) && aligned(scale)
                && shift_stride % 8 == 0 && scale_stride % 8 == 0);
    int64_t rows = x.size(0);
    ln_modulate_kernel<6><<<(rows + 3) / 4, 128, 0, STREAM>>>((const uint4*)x.data_ptr(), (const uint4*)shift.data_ptr(),
        (const uint4*)scale.data_ptr(), (uint4*)out.data_ptr(), shift_stride, scale_stride, (float)eps, (int)rows);
}

static bool aligned8(const torch::Tensor& t) { return ((uintptr_t)t.data_ptr() & 7) == 0; }

// a, b (rows, 2560) bf16 contiguous, weight (2560): sum = a + b when add (else a is the input and sum is not written),
// out = the RMS norm of transformers of the sum
void te_rms_norm(torch::Tensor a, torch::Tensor b, torch::Tensor weight, torch::Tensor sum, torch::Tensor out,
                 int64_t rows, int64_t add, double eps) {
    TORCH_CHECK(a.numel() == rows * 2560 && b.numel() == rows * 2560 && sum.numel() == rows * 2560
                && out.numel() == rows * 2560 && weight.numel() == 2560 && aligned8(a) && aligned8(b)
                && aligned8(weight) && aligned8(sum) && aligned8(out));
    float factor = (float)rows / (float)(rows * 2560);  // as torch's mean makes it
    te_rms_norm_kernel<20><<<(rows + 3) / 4, 128, 0, STREAM>>>((const uint2*)a.data_ptr(), (const uint2*)b.data_ptr(),
        (const uint2*)weight.data_ptr(), (uint2*)sum.data_ptr(), (uint2*)out.data_ptr(), factor, (float)eps, (int)rows,
        (int)add);
}

// q (L, 32 * 128), k and v (L, 8 * 128) bf16 with row strides in values; qw, kw (128); cs, sn (L, 128) bf16 ->
// qo, ko, vo (32, L, 128) bf16
void te_qkv(torch::Tensor q, torch::Tensor k, torch::Tensor v, int64_t qs, int64_t ks, int64_t vs, torch::Tensor qw,
            torch::Tensor kw, torch::Tensor cs, torch::Tensor sn, torch::Tensor qo, torch::Tensor ko, torch::Tensor vo,
            int64_t L, double eps) {
    TORCH_CHECK(qs % 4 == 0 && ks % 4 == 0 && vs % 4 == 0 && aligned8(q) && aligned8(k) && aligned8(v) && aligned8(qw)
                && aligned8(kw) && aligned8(cs) && aligned8(sn) && aligned8(qo) && aligned8(ko) && aligned8(vo)
                && qw.numel() == 128 && kw.numel() == 128 && cs.numel() == L * 128 && sn.numel() == L * 128
                && qo.numel() == L * 4096 && ko.numel() == L * 4096 && vo.numel() == L * 4096);
    float factor = (float)(L * 32) / (float)(L * 4096);
    te_qkv_kernel<32, 8, 4><<<(L * 48 + 3) / 4, 128, 0, STREAM>>>((const uint2*)q.data_ptr(), (const uint2*)k.data_ptr(),
        (const uint2*)v.data_ptr(), qs / 4, ks / 4, vs / 4, (const uint2*)qw.data_ptr(), (const uint2*)kw.data_ptr(),
        (const uint2*)cs.data_ptr(), (const uint2*)sn.data_ptr(), (uint2*)qo.data_ptr(), (uint2*)ko.data_ptr(),
        (uint2*)vo.data_ptr(), factor, (float)eps, (int)L);
}

// gate, up (rows, cols) bf16 with row strides in values -> out (rows, cols) bf16 contiguous
void te_silu_mul(torch::Tensor gate, torch::Tensor up, torch::Tensor out, int64_t gs, int64_t us, int64_t rows,
                 int64_t cols) {
    TORCH_CHECK(cols % 8 == 0 && gs % 8 == 0 && us % 8 == 0 && aligned(gate) && aligned(up) && aligned(out)
                && out.numel() == rows * cols);
    int64_t n = rows * (cols / 8);
    te_silu_mul_kernel<<<(n + 255) / 256, 256, 0, STREAM>>>((const uint4*)gate.data_ptr(), (const uint4*)up.data_ptr(),
        (uint4*)out.data_ptr(), gs / 8, us / 8, (int)(cols / 8), (int)rows);
}

// t (rows) bf16 or fp32, contiguous; freqs (half) fp32 -> out (rows, 2 * half) bf16
void time_embed(torch::Tensor t, torch::Tensor freqs, torch::Tensor out) {
    int64_t rows = t.numel(), half = freqs.numel();
    bool f32 = t.scalar_type() == torch::kFloat32;
    TORCH_CHECK(rows > 0 && half > 0 && out.numel() == rows * 2 * half && (f32 || t.scalar_type() == torch::kBFloat16)
                && freqs.scalar_type() == torch::kFloat32 && out.scalar_type() == torch::kBFloat16);
    time_embed_kernel<<<(rows * half + 255) / 256, 256, 0, STREAM>>>(t.data_ptr(), freqs.data_ptr<float>(),
        (uint16_t*)out.data_ptr(), (int)rows, (int)half, (int)f32);
}

// a (rows, cols) bf16 contiguous, b (cols) bf16 -> out (rows, cols) bf16 contiguous
void add_silu(torch::Tensor a, torch::Tensor b, torch::Tensor out) {
    int64_t rows = a.size(0), cols = a.size(1);
    TORCH_CHECK(rows > 0 && cols % 8 == 0 && b.numel() == cols && out.numel() == rows * cols && aligned(a) && aligned(b)
                && aligned(out));
    int64_t n = rows * (cols / 8);
    add_silu_kernel<<<(n + 255) / 256, 256, 0, STREAM>>>((const uint4*)a.data_ptr(), (const uint4*)b.data_ptr(),
        (uint4*)out.data_ptr(), (int)(cols / 8), (int)rows);
}

// r0..r3: the row (3 * K bf16 values: shift | scale | gate) of each of the first `count` segments whose bit of mask is
// set (the others are zero rows and their tensor is not read) -> out (4, count, K) bf16
void mod_compact(torch::Tensor r0, torch::Tensor r1, torch::Tensor r2, torch::Tensor r3, int64_t mask, int64_t count,
                 torch::Tensor out) {
    TORCH_CHECK(out.dim() == 3 && count >= 1 && count <= 4 && out.size(0) == 4 && out.size(1) == count
                && out.size(2) % 8 == 0 && aligned(out));
    int64_t k = out.size(2);
    const torch::Tensor* rows[4] = {&r0, &r1, &r2, &r3};
    const uint4* p[4];
    for (int j = 0; j < 4; j++) {
        bool has = j < count && ((mask >> j) & 1);
        TORCH_CHECK(!has || (rows[j]->numel() == 3 * k && aligned(*rows[j])));
        p[j] = has ? (const uint4*)rows[j]->data_ptr() : nullptr;
    }
    mod_compact_kernel<<<(count * (k / 8) + 255) / 256, 256, 0, STREAM>>>(p[0], p[1], p[2], p[3], (uint4*)out.data_ptr(),
        (int)count, (int)(k / 8));
}

// w: rows of bf16 values, `stride` values apart, that start with 72 heads of 128 (q, k, v); rs (rows) fp32; sw (9216)
// fp32 column scales; norm: the QK-norm weight of q at 0 and of k at 3072 (fp32); freqs (rows, 64, 2, 2) fp32
// -> out (rows, 72, 64) int32
void qkv_raw(torch::Tensor w, torch::Tensor rs, torch::Tensor sw, torch::Tensor norm, torch::Tensor freqs,
             torch::Tensor out, int64_t stride) {
    int64_t rows = out.size(0);
    TORCH_CHECK(rows > 0 && out.dim() == 3 && out.size(1) == 72 && out.size(2) == 64 && aligned8(w) && stride % 4 == 0
                && aligned(sw) && aligned(norm) && aligned(freqs) && aligned8(out) && rs.numel() == rows
                && freqs.numel() == rows * 256);
    qkv_raw_kernel<24><<<rows, 384, 0, STREAM>>>((const uint2*)w.data_ptr(), rs.data_ptr<float>(),
        (const float4*)sw.data_ptr(), (const float4*)norm.data_ptr(), (const float4*)freqs.data_ptr(),
        (uint2*)out.data_ptr(), stride);
}

"""
_PROTOTYPES = """
void quantize_rows(torch::Tensor x, torch::Tensor q, torch::Tensor qs);
void quantize_heads(torch::Tensor c, torch::Tensor q, torch::Tensor qs, int64_t valid, int64_t sh, int64_t sl);
void ln_quantize(torch::Tensor x, torch::Tensor shift, torch::Tensor gain, torch::Tensor q, torch::Tensor qs,
                 int64_t shift_stride, int64_t gain_stride, double eps, int64_t b1, int64_t b2, int64_t b3);
void ln_modulate(torch::Tensor x, torch::Tensor shift, torch::Tensor scale, torch::Tensor out, int64_t shift_stride,
                 int64_t scale_stride, double eps);
void te_rms_norm(torch::Tensor a, torch::Tensor b, torch::Tensor weight, torch::Tensor sum, torch::Tensor out,
                 int64_t rows, int64_t add, double eps);
void te_qkv(torch::Tensor q, torch::Tensor k, torch::Tensor v, int64_t qs, int64_t ks, int64_t vs, torch::Tensor qw,
            torch::Tensor kw, torch::Tensor cs, torch::Tensor sn, torch::Tensor qo, torch::Tensor ko, torch::Tensor vo,
            int64_t L, double eps);
void te_silu_mul(torch::Tensor gate, torch::Tensor up, torch::Tensor out, int64_t gs, int64_t us, int64_t rows,
                 int64_t cols);
void time_embed(torch::Tensor t, torch::Tensor freqs, torch::Tensor out);
void add_silu(torch::Tensor a, torch::Tensor b, torch::Tensor out);
void mod_compact(torch::Tensor r0, torch::Tensor r1, torch::Tensor r2, torch::Tensor r3, int64_t mask, int64_t count,
                 torch::Tensor out);
void qkv_raw(torch::Tensor w, torch::Tensor rs, torch::Tensor sw, torch::Tensor norm, torch::Tensor freqs,
             torch::Tensor out, int64_t stride);
"""
_mod = None


def get():
    global _mod
    if _mod is None:
        from torch.utils.cpp_extension import load_inline
        _mod = load_inline("quant_cuda", cpp_sources=_PROTOTYPES, cuda_sources=_SRC,
                           functions=["quantize_rows", "quantize_heads", "ln_quantize", "ln_modulate", "te_rms_norm",
                                      "te_qkv", "te_silu_mul", "time_embed", "add_silu", "mod_compact", "qkv_raw"],
                           extra_cuda_cflags=["-O3", "-fmad=false"], extra_include_paths=[], verbose=False)
    return _mod
