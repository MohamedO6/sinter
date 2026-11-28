import torch

_SRC = r"""
#include <torch/extension.h>
#include <c10/cuda/CUDAStream.h>
#include <cuda_bf16.h>
#include <cstdint>
// one warp per position; a half warp handles one head (4 pairs per lane, 16-byte loads), two heads at a time
__global__ void __launch_bounds__(128) norm_rope_kernel(const uint32_t* __restrict__ w, const float* __restrict__ sa,
        const float* __restrict__ sw, const float* __restrict__ s, const float* __restrict__ f,
        uint32_t* __restrict__ out, int L, int H) {
    int pos = blockIdx.x * 4 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (pos >= L) return;
    int l16 = lane & 15, half = lane >> 4;
    float row = sa[pos];
    float4 sv[2], fv[4];
    #pragma unroll
    for (int j = 0; j < 2; j++) sv[j] = reinterpret_cast<const float4*>(s)[l16 * 2 + j];
    #pragma unroll
    for (int j = 0; j < 4; j++) fv[j] = reinterpret_cast<const float4*>(f + (size_t)pos * 256)[l16 * 4 + j];
    const uint32_t* wp = w + (size_t)pos * H * 64;
    uint32_t* op = out + (size_t)pos * H * 64;
    for (int h = half; h < H; h += 2) {
        uint4 wv = reinterpret_cast<const uint4*>(wp + h * 64)[l16];
        float4 c0 = reinterpret_cast<const float4*>(sw + h * 128)[l16 * 2];
        float4 c1 = reinterpret_cast<const float4*>(sw + h * 128)[l16 * 2 + 1];
        uint32_t wa[4] = {wv.x, wv.y, wv.z, wv.w};
        float cx[4] = {c0.x, c0.z, c1.x, c1.z}, cy[4] = {c0.y, c0.w, c1.y, c1.w};
        float x0[4], x1[4], t = 0.f;
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            x0[j] = __uint_as_float(wa[j] << 16) * __fmul_rn(cx[j], row);
            x1[j] = __uint_as_float(wa[j] & 0xFFFF0000u) * __fmul_rn(cy[j], row);
            t = __fadd_rn(t, __fadd_rn(__fmul_rn(x0[j], x0[j]), __fmul_rn(x1[j], x1[j])));
        }
        #pragma unroll
        for (int o = 8; o > 0; o >>= 1) t = __fadd_rn(t, __shfl_xor_sync(0xffffffffu, t, o));
        float r = rsqrtf(__fadd_rn(__fmul_rn(t, 0.0078125f), 1e-6f));
        float scx[4] = {sv[0].x, sv[0].z, sv[1].x, sv[1].z}, scy[4] = {sv[0].y, sv[0].w, sv[1].y, sv[1].w};
        uint32_t res[4];
        #pragma unroll
        for (int j = 0; j < 4; j++) {
            float a = __fmul_rn(__fmul_rn(x0[j], r), scx[j]);
            float b = __fmul_rn(__fmul_rn(x1[j], r), scy[j]);
            float o0 = __fadd_rn(__fmul_rn(fv[j].x, a), __fmul_rn(fv[j].y, b));
            float o1 = __fadd_rn(__fmul_rn(fv[j].z, a), __fmul_rn(fv[j].w, b));
            uint32_t lo = __bfloat16_as_ushort(__float2bfloat16_rn(o0));
            uint32_t hi = __bfloat16_as_ushort(__float2bfloat16_rn(o1));
            res[j] = lo | (hi << 16);
        }
        reinterpret_cast<uint4*>(op + h * 64)[l16] = make_uint4(res[0], res[1], res[2], res[3]);
    }
}
void norm_rope(torch::Tensor w, torch::Tensor sa, torch::Tensor sw, torch::Tensor s, torch::Tensor f, torch::Tensor out,
               int64_t L, int64_t H) {
    norm_rope_kernel<<<(L + 3) / 4, 128, 0, c10::cuda::getCurrentCUDAStream().stream()>>>(
        (const uint32_t*)w.data_ptr(), sa.data_ptr<float>(), sw.data_ptr<float>(), s.data_ptr<float>(),
        f.data_ptr<float>(), (uint32_t*)out.data_ptr(), (int)L, (int)H);
}
"""
_mod = None


def get():
    global _mod
    if _mod is None:
        from torch.utils.cpp_extension import load_inline
        _mod = load_inline("norm_rope_cuda", cpp_sources="void norm_rope(torch::Tensor w, torch::Tensor sa, torch::Tensor sw, torch::Tensor s, torch::Tensor f, torch::Tensor out, int64_t L, int64_t H);",
                           cuda_sources=_SRC, functions=["norm_rope"], extra_cuda_cflags=["-O3", "-fmad=false"],
                           extra_include_paths=[], verbose=False)
    return _mod
