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
template <int J>
__global__ void __launch_bounds__(128) ln_quantize_kernel(const uint4* __restrict__ x, const uint4* __restrict__ shift,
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

"""
_PROTOTYPES = """
void quantize_rows(torch::Tensor x, torch::Tensor q, torch::Tensor qs);
void quantize_heads(torch::Tensor c, torch::Tensor q, torch::Tensor qs, int64_t valid, int64_t sh, int64_t sl);
void ln_quantize(torch::Tensor x, torch::Tensor shift, torch::Tensor gain, torch::Tensor q, torch::Tensor qs,
                 int64_t shift_stride, int64_t gain_stride, double eps, int64_t b1, int64_t b2, int64_t b3);
void ln_modulate(torch::Tensor x, torch::Tensor shift, torch::Tensor scale, torch::Tensor out, int64_t shift_stride,
                 int64_t scale_stride, double eps);
"""
_mod = None


def get():
    global _mod
    if _mod is None:
        from torch.utils.cpp_extension import load_inline
        _mod = load_inline("quant_cuda", cpp_sources=_PROTOTYPES, cuda_sources=_SRC,
                           functions=["quantize_rows", "quantize_heads", "ln_quantize", "ln_modulate"],
                           extra_cuda_cflags=["-O3", "-fmad=false"], extra_include_paths=[], verbose=False)
    return _mod
