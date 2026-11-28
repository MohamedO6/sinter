# CuTe DSL kernels

Sources read 2026-11-28: the source of `nvidia-cutlass-dsl==4.8.1` (`cutlass/cute/`, `cutlass/base_dsl/`) and of
`quack-kernels==0.6.5` (`quack/gemm_interface.py`, `quack/gemm_sm100.py`), and the
[CuTe DSL documentation](https://docs.nvidia.com/cutlass/media/docs/pythonDSL/overview.html). The examples ran on an
L40S and a B200 in a scratch run on 2026-11-28, with the packages of `targets/flux3_klein/runtime.json`.

## What the image has

- `nvidia-cutlass-dsl[cu13]` 4.8.1: `import cutlass, cutlass.cute as cute`. It is the Python DSL of CUTLASS. It
  compiles in the Python process (MLIR to PTX to SASS) and needs no C++ compiler.
- `quack-kernels` 0.6.5: kernels written in the CuTe DSL, among them a GEMM for `sm_100` (`quack.gemm_interface.gemm`)
  with fused epilogues (bias, activation, add) and FP8 inputs.
- `flash-attn-4` 4.0.0b41 (`flash_attn.cute`), see `kernels/flash-attention-4.md`.
- Blackwell entry points in the DSL: `cute.nvgpu.tcgen05` (the 5th-generation tensor-core MMA, tensor memory,
  2-CTA MMA through `CtaGroup.TWO`), `cute.nvgpu.cpasync` (TMA copies, `make_tiled_tma_atom`, multicast),
  `cutlass.pipeline` (the producer-consumer pipelines between TMA, MMA and the epilogue) and
  `cutlass.utils.blackwell_helpers`. `quack/gemm_sm100.py` is a full GEMM that uses all of them; read it from the
  installed package. The CUTLASS repository has smaller ones under
  [`examples/python/CuTeDSL/blackwell/`](https://github.com/NVIDIA/cutlass/tree/main/examples/python/CuTeDSL/blackwell)
  (`dense_gemm.py`, `dense_gemm_persistent.py`, `fmha.py`).

## Compile and cache

- `@cute.kernel` marks the device function and `@cute.jit` the host function that launches it.
  `cute.compile(host_function, *arguments)` compiles once for the types, shapes and alignment of the arguments and
  returns a callable. Calling a `@cute.jit` function without `cute.compile` compiles on every call.
- `cutlass.cute.runtime.from_dlpack(tensor)` wraps a torch tensor without a copy.
- The kernel runs on the stream that the host function gets; with no stream argument it runs on the default stream.
- `cute.compile` keeps its result in memory only (`base_dsl/dsl.py` turns the file cache off for it), so each
  process compiles again: 0.1 s for the SiLU example below. A `@cute.jit` function called directly caches in
  memory and in `CUTE_DSL_CACHE_DIR`, which the harness sets to `~/.cache/cute_dsl`.
- quack and FlashAttention 4 keep compiled kernels as object files in `~/.cache/quack` and
  `~/.cache/flash_attn_cute`; the harness sets their folders. The arm's compile cache (`~/.triton` and `~/.cache`)
  is stored only when it holds at most 32 MB in all. Compile in the load, not in the first image.

## Example: SiLU on bf16, bit-equal to `torch.nn.functional.silu`

`cute.math.exp` and `/` without `fastmath=True` compile to the accurate float32 functions, as `expf` does in CUDA.
`cute.zipped_divide` splits the tensor into tiles of 8 values, one tile for each thread, and `.load()` reads a tile
as one vector (16 bytes, with `assumed_align=16`).

```python
import time
import torch
import cutlass
import cutlass.cute as cute
from cutlass.cute.runtime import from_dlpack

THREADS, VALUES = 256, 8


@cute.kernel
def silu_kernel(x: cute.Tensor, y: cute.Tensor):
    thread, _, _ = cute.arch.thread_idx()
    block, _, _ = cute.arch.block_idx()
    tile = block * THREADS + thread
    if tile < cute.size(x, mode=[1]):
        v = x[(None, tile)].load().to(cutlass.Float32)
        y[(None, tile)] = (v / (1.0 + cute.math.exp(-v))).to(cutlass.BFloat16)


@cute.jit
def silu(x: cute.Tensor, y: cute.Tensor):
    x_tiles, y_tiles = cute.zipped_divide(x, (VALUES,)), cute.zipped_divide(y, (VALUES,))
    tiles = cute.size(x_tiles, mode=[1])
    silu_kernel(x_tiles, y_tiles).launch(grid=((tiles + THREADS - 1) // THREADS, 1, 1), block=(THREADS, 1, 1))


x = torch.randn(4224 * 18432, device="cuda", dtype=torch.bfloat16)  # a multiple of VALUES
y = torch.empty_like(x)
x_cute, y_cute = from_dlpack(x, assumed_align=16), from_dlpack(y, assumed_align=16)
start = time.time()
compiled = cute.compile(silu, x_cute, y_cute)
print(f"compile: {time.time() - start:.1f} s")
compiled(x_cute, y_cute)
torch.cuda.synchronize()
print("bit-equal:", torch.equal(y.view(torch.int16), torch.nn.functional.silu(x).view(torch.int16)))
begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
begin.record()
for _ in range(50):
    compiled(x_cute, y_cute)
end.record()
torch.cuda.synchronize()
print(f"cute {begin.elapsed_time(end) * 1000 / 50:.1f} us")
```

Measured on a B200: bit-equal, 68.9 us (torch: 67.0 us), compile 0.1 s.

## Example: FP8 GEMM on Blackwell tensor cores (B200 only)

`quack.gemm_interface.gemm(A, B, out_dtype=..., alpha=...)` runs the `sm_100` GEMM of quack: TMA loads,
`tcgen05` MMA with the accumulator in tensor memory, and a fused epilogue. `A` is `(M, K)` and `B` is `(K, N)`.
For FP8, `A` is row-major and `B` column-major, as for `torch._scaled_mm`. With `tuned=True` (the default) it tries
several tile configurations on the first call of a shape: 67 s, and 17 MB in `~/.cache/quack`, for the shape
below. `tuned=False` uses one default configuration. Measured on a B200: 2.81 PFLOP/s against 2.86 for
`torch._scaled_mm` (cuBLASLt), and the outputs were the same bit for bit.

```python
import time
import torch
from quack.gemm_interface import gemm

M, N, K = 4224, 18432, 3072
a = (torch.randn(M, K, device="cuda") / 4).to(torch.float8_e4m3fn)
b = (torch.randn(N, K, device="cuda") / 4).to(torch.float8_e4m3fn).t()  # (K, N), column-major
one = torch.ones((), device="cuda")


def flops(function, repeats=20):
    function()
    torch.cuda.synchronize()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        function()
    end.record()
    torch.cuda.synchronize()
    return 2 * M * N * K / (begin.elapsed_time(end) / 1000 / repeats) / 1e15


start = time.time()
out = gemm(a, b, out_dtype=torch.bfloat16)
torch.cuda.synchronize()
print(f"first call (compile and tune): {time.time() - start:.1f} s")
reference = torch._scaled_mm(a, b, one, one, out_dtype=torch.bfloat16)
print("largest difference from torch._scaled_mm:", (out.float() - reference.float()).abs().max().item())
print(f"quack {flops(lambda: gemm(a, b, out_dtype=torch.bfloat16)):.2f} PFLOP/s, "
      f"torch._scaled_mm {flops(lambda: torch._scaled_mm(a, b, one, one, out_dtype=torch.bfloat16)):.2f} PFLOP/s")
```
