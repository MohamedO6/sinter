# CUDA C++ kernels from PyTorch

Sources read 2026-11-28: the source of `torch==2.11.0` (`torch/utils/cpp_extension.py`, `torch/cuda/__init__.py`,
`aten/src/ATen/native/cuda/ActivationSiluKernel.cu`) and the
[PTX ISA](https://docs.nvidia.com/cuda/parallel-thread-execution/). The examples ran on an L40S and a B200 in a
scratch run on 2026-11-28, with the packages of `targets/flux3_klein/runtime.json`.

## What the image has

- `nvcc` 13.0.88 and the CUDA 13.0 headers and libraries, from the pip wheels that match the CUDA of torch
  (`nvidia-cuda-nvcc`, `nvidia-cuda-crt`, `nvidia-nvvm`, `nvidia-cuda-cccl`). `/usr/local/cuda` points at them, and
  `torch.utils.cpp_extension` finds them there.
- `g++` 12.2 (Debian 12) and `ninja` 1.13.2.
- `nvcc` compiles for `sm_100a` (B200), so kernels can use the Blackwell-only instructions (`tcgen05.*`, TMA) in
  inline PTX.

## Compile and cache

- `torch.utils.cpp_extension.load_inline` compiles C++ and CUDA source with `nvcc` and `g++`, and imports it as a
  module. The kernel works on the memory of torch tensors (`data_ptr()`), with no copy.
- It compiles for the GPU that runs it, unless `TORCH_CUDA_ARCH_LIST` is set. For `sm_100a` features set
  `os.environ["TORCH_CUDA_ARCH_LIST"] = "10.0a"` before the call.
- Measured: the first compile of the SiLU example took 17 to 33 s in sandboxes with 8 CPU cores, most of it
  compiling the torch headers. A second call with the same source loaded the cached module in 0.1 s.
- The cache is `~/.cache/torch_extensions/py312_cu130/<name>/`: the `.so`, the object files and the `build.ninja`,
  about 4 MB for one small module. The harness stores `~/.cache` of an arm with its compile cache (at most 32 MB in
  all) and keeps `/scratch/home` between the scratch runs of one sandbox. Compile in the code's load, not in the
  first image. A changed source, name or flag compiles again.
- Launch on `at::cuda::getCurrentCUDAStream()`, so the kernel is ordered with the torch operations around it.

## Example: SiLU on bf16, bit-equal to `torch.nn.functional.silu`

PyTorch computes bf16 SiLU in float32 as `x / (1 + exp(-x))` and rounds once to bf16
(`ActivationSiluKernel.cu`). `nvcc` without `--use_fast_math` compiles `expf` and `/` to the same accurate
functions, so the result is the same bit for bit. Each thread handles 8 values with one 16-byte load and one
16-byte store; with one value per thread the same kernel took 230 us on a B200, against 67 us for torch.

```python
import time
import torch
from torch.utils.cpp_extension import load_inline

CUDA = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

__global__ void silu_kernel(const uint4* __restrict__ x, uint4* __restrict__ y, int64_t n8) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 v = x[i];
    __nv_bfloat162* pairs = reinterpret_cast<__nv_bfloat162*>(&v);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(pairs[k]);
        pairs[k] = __floats2bfloat162_rn(f.x / (1.0f + expf(-f.x)), f.y / (1.0f + expf(-f.y)));
    }
    y[i] = v;
}

torch::Tensor silu(torch::Tensor x) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && x.numel() % 8 == 0);
    auto y = torch::empty_like(x);
    int64_t n8 = x.numel() / 8;
    silu_kernel<<<(n8 + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<uint4*>(y.data_ptr()), n8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

start = time.time()
module = load_inline("silu_bf16", cpp_sources="torch::Tensor silu(torch::Tensor x);", cuda_sources=CUDA,
                     functions=["silu"], extra_cuda_cflags=["-O3"])
print(f"compile or load: {time.time() - start:.1f} s")

x = torch.randn(4224, 18432, device="cuda", dtype=torch.bfloat16)
y, reference = module.silu(x), torch.nn.functional.silu(x)
torch.cuda.synchronize()
print("bit-equal:", torch.equal(y.view(torch.int16), reference.view(torch.int16)))


def gpu_us(function, repeats=50):
    function()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        function()
    end.record()
    torch.cuda.synchronize()
    return begin.elapsed_time(end) * 1000 / repeats


print(f"cuda {gpu_us(lambda: module.silu(x)):.1f} us, torch {gpu_us(lambda: torch.nn.functional.silu(x)):.1f} us")
```

Measured on a B200: bit-equal, 67.6 us against 67.0 us for torch, for 4224 x 18432 values.

## Example: inline PTX, 16-byte loads with a cache hint, FP8 conversion

One thread reads 8 bf16 values with one `ld.global.nc.L1::no_allocate.v4` (16 bytes, read-only path, no L1
allocation), scales them, and converts pairs to FP8 E4M3 with `cvt.rn.satfinite.e4m3x2.f32` (PTX ISA 7.8, `sm_89` and
later). Its first operand goes to the upper byte of the result. The result is bit-equal to
`(x.float() * scale).clamp(-448, 448).to(torch.float8_e4m3fn)` for inputs without NaN. The tensor length must be a
multiple of 8 and the pointers 16-byte aligned.

```python
import torch
from torch.utils.cpp_extension import load_inline

CUDA = r"""
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cuda_bf16.h>

__device__ __forceinline__ uint32_t e4m3x2(float low, float high) {
    uint16_t out;
    asm("cvt.rn.satfinite.e4m3x2.f32 %0, %1, %2;" : "=h"(out) : "f"(high), "f"(low));
    return out;
}

__global__ void quantize_kernel(const uint4* __restrict__ x, uint2* __restrict__ y, float scale, int64_t n8) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n8) return;
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(x + i));
    const __nv_bfloat162* pairs = reinterpret_cast<const __nv_bfloat162*>(&v);
    uint32_t q[4];
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        float2 f = __bfloat1622float2(pairs[k]);
        q[k] = e4m3x2(fminf(fmaxf(f.x * scale, -448.f), 448.f), fminf(fmaxf(f.y * scale, -448.f), 448.f));
    }
    y[i] = make_uint2(q[0] | (q[1] << 16), q[2] | (q[3] << 16));
}

torch::Tensor quantize(torch::Tensor x, double scale) {
    TORCH_CHECK(x.is_cuda() && x.is_contiguous() && x.scalar_type() == torch::kBFloat16 && x.numel() % 8 == 0);
    auto y = torch::empty(x.sizes(), x.options().dtype(torch::kFloat8_e4m3fn));
    int64_t n8 = x.numel() / 8;
    quantize_kernel<<<(n8 + 255) / 256, 256, 0, at::cuda::getCurrentCUDAStream()>>>(
        reinterpret_cast<const uint4*>(x.data_ptr()), reinterpret_cast<uint2*>(y.data_ptr()), (float)scale, n8);
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return y;
}
"""

module = load_inline("quantize_e4m3", cpp_sources="torch::Tensor quantize(torch::Tensor x, double scale);",
                     cuda_sources=CUDA, functions=["quantize"], extra_cuda_cflags=["-O3"])
x = torch.randn(4224, 18432, device="cuda", dtype=torch.bfloat16) * 100
scale = 1.7
y = module.quantize(x, scale)
reference = (x.float() * scale).clamp(-448, 448).to(torch.float8_e4m3fn)
torch.cuda.synchronize()
print("bit-equal:", torch.equal(y.view(torch.uint8), reference.view(torch.uint8)))
begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
module.quantize(x, scale)
begin.record()
for _ in range(50):
    module.quantize(x, scale)
end.record()
torch.cuda.synchronize()
us = begin.elapsed_time(end) * 1000 / 50
print(f"{us:.1f} us, {3 * x.numel() / us / 1e6:.2f} TB/s of reads and writes")
```

Measured on a B200: bit-equal, 42.4 us for 4224 x 18432 values, 5.5 TB/s of reads and writes.

## Seeing what a kernel does

Measured in scratch runs on 2026-11-28, as the unprivileged user of a scratch run.

- `ncu --clock-control none --section SpeedOfLight --section MemoryWorkloadAnalysis -k regex:<kernel name> -c 1
  python <script>` profiles the first matching kernel of the script. It took 9 s for one kernel on a B200. Without
  `--clock-control none` the B200 fails with "Failed to lock GPU clock frequencies". On torch's bf16 SiLU over
  2^26 values it reported 62.6 us, 3.61 TB/s, DRAM throughput 47% and compute (SM) throughput 77% of peak.
  `ncu --list-sections` lists the other sections; `--metrics <names>` picks single counters.
- `cuobjdump -sass <cubin or .so>` prints the machine code of a kernel; `nvcc -cubin -arch=sm_100a k.cu` makes a
  cubin. A `load_inline` module is at `~/.cache/torch_extensions/py312_cu130/<name>/<name>.so`.
- `torch.profiler` works in a scratch run as in an arm.

## CUTLASS C++ in a module

`/opt/cutlass` is the CUTLASS 4.8.1 release, with `include/`, `tools/util/include/` and `examples/`. Pass
`extra_include_paths=["/opt/cutlass/include", "/opt/cutlass/tools/util/include"]` and
`extra_cuda_cflags=["-std=c++17"]` to `load_inline`. A program that includes `cute/tensor.hpp` and
`cutlass/gemm/collective/collective_builder.hpp` compiled for `sm_100a` in 7 s.

## NVRTC without a C++ compiler

`torch.cuda._compile_kernel(source, name)` compiles one `extern "C"` kernel with NVRTC to PTX and returns a callable:
`kernel(grid=(...), block=(...), args=[tensors and numbers], shared_mem=bytes)`. It is a private function of torch
2.11 and has no disk cache: each process compiles again, which takes well under a second for a small kernel. It has
no access to the torch headers, so it cannot return new tensors by itself or use `getCurrentCUDAStream`; allocate the
outputs in Python.

```python
import torch

SOURCE = r"""
#include <cuda_bf16.h>
extern "C" __global__ void silu(const __nv_bfloat16* x, __nv_bfloat16* y, long long n) {
    long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) { float v = __bfloat162float(x[i]); y[i] = __float2bfloat16_rn(v / (1.0f + expf(-v))); }
}
"""
kernel = torch.cuda._compile_kernel(SOURCE, "silu", cuda_include_dirs=["/usr/local/cuda/include"])
x = torch.randn(1 << 24, device="cuda", dtype=torch.bfloat16)
y = torch.empty_like(x)
kernel(grid=((x.numel() + 255) // 256, 1, 1), block=(256, 1, 1), args=[x, y, x.numel()])
torch.cuda.synchronize()
print("bit-equal:", torch.equal(y.view(torch.int16), torch.nn.functional.silu(x).view(torch.int16)))
```
