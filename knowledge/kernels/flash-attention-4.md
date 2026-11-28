# FlashAttention 4

Sources read 2026-11-28: the source of `flash-attn-4==4.0.0b41` (`flash_attn/cute/interface.py`,
`flash_attn/cute/cache_utils.py`) and of `torch==2.11.0` (`torch/nn/attention/_fa4.py`,
`torch/nn/attention/_registry.py`). Measured on a B200 in a scratch run on 2026-11-28.

## What the image has

- `flash-attn-4` 4.0.0b41, written in the CuTe DSL (`kernels/cute-dsl.md`), with forward kernels for `sm_90` and
  `sm_100`. `from flash_attn.cute import flash_attn_func`; it returns a tuple whose first item is the output. Its tensors are `(batch, tokens, heads, head_dim)`;
  `q.transpose(1, 2)` of a `(batch, heads, tokens, head_dim)` tensor is a view that it takes with no copy.
- It compiles a kernel on the first call of each new set of shapes and options, and keeps it in
  `~/.cache/flash_attn_cute` (the harness turns this cache on). Compile in the load, not in the first image.
- `torch.nn.attention.activate_flash_attention_impl("FA4")` registers FA4 as the kernel of the flash backend of
  `scaled_dot_product_attention`. In torch 2.11 it expects `_flash_attn_fwd` to return `(out, lse)`. flash-attn-4
  returns two values up to 4.0.0b19 and five in 4.0.0b41, so the call fails with `ValueError: too many values to
  unpack`. The adapter below gives torch the two values it expects.
- FA4 does not compute the same result as cuDNN's SDPA kernel: the order of the sums differs, so the images of a
  model differ by rounding.

## Measured on a B200

One attention of 24 heads, head dimension 128, bf16, no mask, batch 1, with the example below:

| Tokens | cuDNN SDPA | FA4 `flash_attn_func` | FA4 in SDPA (flash backend) |
| --- | --- | --- | --- |
| 4176 | 0.167 ms, 1.28 PFLOP/s | 0.167 ms, 1.28 PFLOP/s | 0.169 ms |
| 16464 | 2.23 ms, 1.49 PFLOP/s | 2.42 ms, 1.38 PFLOP/s | 2.40 ms |

- FA4 minus cuDNN: largest 9.8e-4 and mean 4.7e-5 at 4176 tokens, largest 4.9e-4 and mean 2.4e-5 at 16464 tokens.
  FA4 inside SDPA gives the same bits as `flash_attn_func`.
- The first call of a shape took 2.3 s, with the compile. In a second process, with the cache, it took under 0.1 s.
  The cache held one file of 127 KB for one kernel.

## Example: FA4 against cuDNN, and FA4 inside `scaled_dot_product_attention`

```python
import sys
import time
import types
import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.nn.attention._fa4 import register_flash_attention_fa4
from flash_attn.cute import flash_attn_func
from flash_attn.cute import interface

# torch 2.11 expects (out, lse) from _flash_attn_fwd; flash-attn-4 4.0.0b41 returns more.
adapter = types.ModuleType("fa4_for_torch")
adapter._flash_attn_fwd = lambda *args, **kwargs: interface._flash_attn_fwd(*args, **kwargs)[:2]
adapter._flash_attn_bwd = interface._flash_attn_bwd
sys.modules["fa4_for_torch"] = adapter
fa4_in_torch = register_flash_attention_fa4("fa4_for_torch")  # keep the handle while FA4 is wanted


def ms(function, repeats=20):
    function()
    torch.cuda.synchronize()
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    begin.record()
    for _ in range(repeats):
        function()
    end.record()
    torch.cuda.synchronize()
    return begin.elapsed_time(end) / repeats


heads, head_dim = 24, 128
for tokens in (4176, 16464):
    q, k, v = (torch.randn(1, heads, tokens, head_dim, device="cuda", dtype=torch.bfloat16) for _ in range(3))
    flop = 4 * tokens * tokens * heads * head_dim
    with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
        cudnn = F.scaled_dot_product_attention(q, k, v)
        cudnn_ms = ms(lambda: F.scaled_dot_product_attention(q, k, v))
    start = time.time()
    fa4 = flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2))[0].transpose(1, 2)
    torch.cuda.synchronize()
    first = time.time() - start
    fa4_ms = ms(lambda: flash_attn_func(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)))
    with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
        in_torch = F.scaled_dot_product_attention(q, k, v)
        in_torch_ms = ms(lambda: F.scaled_dot_product_attention(q, k, v))
    difference = (fa4.float() - cudnn.float()).abs()
    print(f"{tokens} tokens: cuDNN {cudnn_ms:.3f} ms ({flop / cudnn_ms / 1e12:.2f} PFLOP/s), "
          f"FA4 {fa4_ms:.3f} ms ({flop / fa4_ms / 1e12:.2f} PFLOP/s, first call {first:.1f} s), "
          f"FA4 in SDPA {in_torch_ms:.3f} ms; FA4 - cuDNN: largest {difference.max().item():.1e}, "
          f"mean {difference.mean().item():.1e}; SDPA result equals FA4: {torch.equal(in_torch, fa4)}")
```
