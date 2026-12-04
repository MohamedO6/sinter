# Ergo

Sources read 2026-11-28 to 2026-12-02. Code facts are from the starting code in `targets/ergo/code/` and from transformers 5.25.0, with the weights at Hub commit `5700ec7` of the MXFP4 repository.

- [card](https://huggingface.co/Amazon-FMR/Ergo): the model card on the Hugging Face Hub.
- [config](https://huggingface.co/Amazon-FMR/Ergo/blob/5700ec7df58ec686f71aff5705e640c03aa530f9/config.json): `config.json` at the pinned commit.
- [transformers](https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/ergo): `modeling_ergo.py` of transformers 5.25.0, and `integrations/mxfp4.py` of the same release.
- [cookbook](https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo): the SGLang cookbook page for Ergo.

## Model

- Made by Amazon. A mixture of experts with 1.1T parameters, 55B of them active per token, and a context of 1M tokens, for software engineering and agentic work. [card](https://huggingface.co/Amazon-FMR/Ergo)
- Released in MXFP4 (626 GB), MXFP8 (1.17 TB) and BF16 (2.22 TB), under the Amazon Ergo Open-Weights License. The Hub repository is not gated. [card](https://huggingface.co/Amazon-FMR/Ergo)
- The card gives over 400 output tokens per second on Amazon Bedrock. [card](https://huggingface.co/Amazon-FMR/Ergo)
- 64 layers, hidden size 8,192, 64 query heads and 8 key-value heads of 128 dimensions, a vocabulary of 262,144 tokens, RMS norm epsilon 1e-12, rotary base 1e6. [config](https://huggingface.co/Amazon-FMR/Ergo/blob/5700ec7df58ec686f71aff5705e640c03aa530f9/config.json)
- Layer 0 is dense, with an MLP of 32,768. Each other layer has 256 routed experts of 4,096, 8 per token, chosen by sigmoid scores plus a bias, weighted by the scores scaled by 2.83, and a shared expert of 8,192. The MLPs use the square of ReLU. [config](https://huggingface.co/Amazon-FMR/Ergo/blob/5700ec7df58ec686f71aff5705e640c03aa530f9/config.json) [transformers](https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/ergo)
- Layers 3, 7, 11, ... attend to all earlier tokens, with no rotary codes. The other layers attend to the last 512 tokens, with rotary codes. q and k are RMS-normed per head. [transformers](https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/ergo)
- The residual stream is float32. Each branch runs in bfloat16 and joins the stream through a norm and a learned gate per dimension. The norms, the router scores and the output scores are computed in float32. [transformers](https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/ergo)
- The checkpoint stores the routed experts in MXFP4: blocks `[experts, out, in / 2]` of two 4-bit values per byte, the even value in the low half, and scales `[experts, out, in / 32]`, as powers of two with a bias of 127. The embeddings are float32 (8.6 GB); the attention, the shared expert and the dense MLP are bfloat16. [config](https://huggingface.co/Amazon-FMR/Ergo/blob/5700ec7df58ec686f71aff5705e640c03aa530f9/config.json) and the headers of the weight files (`targets/ergo/check_headers.py`)
- transformers 5.25.0 cannot load the MXFP4 checkpoint: its MXFP4 loader knows only the tensor names of GPT-OSS (`integrations/mxfp4.py`, lines 515 to 526, and `quantizers/quantizer_mxfp4.py`, line 202). [transformers](https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/ergo)

## Serving numbers from others

- The cookbook gives 8 B200s with MXFP4 (TP8, EP8) as the setting for the lowest latency, with about 74 GiB of weights per GPU. [cookbook](https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo)
- 292 tokens per second for one stream on 8 B200s, as the owner read it from the cookbook. The cookbook page loads its benchmark table from data that was not in the page as fetched on 2026-12-02, so this number was not checked here. [cookbook](https://docs.sglang.io/cookbook/autoregressive/Amazon/Ergo)

## Measured by the harness

### The unpacking

`targets/ergo/check_unpacking.py` compares the unpacked experts 0 and 137 of layer 2 (up and down) with the same experts of the BF16 release (Hub commit `f47e685` of Ergo-bf16), read over HTTP ranges. The BF16 release stores them as `[experts, in, out]`.

- The relative error of the unpacked weights against the BF16 weights is 0.116 to 0.124, with a correlation of 0.993 to 0.994. 99.5 % to 99.6 % of the values equal the BF16 weight rounded to the nearest MXFP4 value with the same scale.
- Swapped half-bytes give a relative error of 1.41, scales off by one 1.01, and the BF16 layout read the wrong way 1.41.

### The GPU check, on the B200

`targets/ergo/gpu_check.py` compares layers 0 to 3 of the starting code with transformers' `ErgoDecoderLayer` on the same weights, the experts unpacked with transformers' own `convert_moe_packed_tensors`: 2 prompts of 1,024 and 1,000 tokens, then 32 decode steps of each. The error is |ours − theirs| / |theirs| over all real tokens.

- Each row alone, with the same shapes as transformers, eager experts and the same mask: 0 for each of layers 0 to 3.
- Both rows in one padded prefill: 0 to 1.3e-4 per layer. The decode steps: 1.6e-3 to 4.2e-3 per layer. Matrix products of other shapes round differently in bfloat16.
- Each side's own chain from the embeddings through the 4 layers: 5.9e-3 after layer 3, with the same top token at 99.23 % of positions.

### Calibration on the B200

Run `20261202-070000-first`, against the originals `originals/ergo/B200/584f901772dd` (14 cases, 1.03 to 8.21 s per output, median 3.03 s; two runs of a case were identical). The difference is the mean and the worst over the output's positions of |output − original| / |original| (see `targets/ergo/README.md`).

| Change | Mean | Worst |
| --- | --- | --- |
| The starting code again; `inference_mode`; experts in another order; the window mask written another way; stored outputs of seen inputs | 0 | 0 |
| The RMS norm written out in float32 operations (a reordering) | 0.0019 | 0.0283 |
| The routed experts as batched matrix products (a reordering) | 0.0012 | 0.0156 |
| Attention written out by hand instead of SDPA (a reordering) | 0.0025 | 0.0373 |
| Each prefill in two halves, the second through the cache (a reordering) | 0.0021 | 0.0263 |
| Router scores in bfloat16 | 0.0026 | 0.0365 |
| The residual stream rounded to bfloat16 as it enters each layer | 0.0033 | 0.0564 |
| 7 routed experts per token instead of 8 | 0.0157 | 0.3582 |
| A window of 256 tokens instead of 512 | 0.0351 | 0.3570 |
| No shared expert | 0.4823 | 2.6920 |

The limits in `targets/ergo/limits.json` are mean 0.0040 and worst 0.060: above the four reorderings and the two changes of precision, and below 7 experts per token.

In the GPU check, the reference's own paths differ by as much as the two changes of precision: decode against a full pass by 1.6e-3 to 4.2e-3 per layer, and transformers' default grouped experts against its eager experts by 3.5e-3 at layer 3 (an error over all tokens, not per position).

### Timings of the starting code, on the B200

Layers 2 and 3 alone, fed the hidden states that layers 0 and 1 make from random tokens.

| Work | Batch 1 | Batch 8 | Batch 32 |
| --- | --- | --- | --- |
| Prefill of 1,024 tokens per request | 0.63 s | 0.78 s | not measured |
| Prefill of 4,096 tokens per request | 0.71 s | 0.83 s, peak 55.8 GiB | not measured |
| Decode after a 1,024-token prompt | 8.6 tokens/s | 37.1 tokens/s | 83.6 tokens/s |

The decode peaks were about 25 GiB. Through the adapter, kind 1 (one request of 256 tokens, then 48 decode steps) took 1.49 s per output, the median of the originals run on the B200 on 2026-12-02. The peak of a case through the adapter, with the frozen layers 0 and 1, is not measured.

### Two GPUs

On two L40S on 2026-12-02 (`--gpu L40S:2`, torch 2.11.0, kind 1), with layer 2 on the first GPU and layer 3 on the second, the output is equal to the bit to the output of one L40S.

`torch.ldexp` stops with a CUDA illegal memory access when its tensors are on a GPU after the first; `torch.mul(x, torch.pow(2.0, exponents))` gives the same bits on every GPU.

### The whole model on 8 B200

`targets/ergo/full_check.py` on 2026-12-02 (`--gpu B200:8`, all 64 layers, 8 layers on each GPU), with the final code of campaign `ergo-20261202-075808-65d1` (17 kept changes, made on layers 2 and 3) as the candidate. The run took 1,113 s.

The starting code loads in 545 s and the candidate in 108 s. The candidate against the starting code, at the positions that a test compares:

| Case | Kind | Mean error | Median | Worst | Same top token | Prefill | Decode | Case |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| p01 | 1 | 0.0566 | 0.0420 | 0.778 | 97.37% | 101× | 127× | 121× |
| p04 | 4 | 0.0883 | 0.0581 | 0.744 | 98.46% | 32× | 335× | 130× |

The starting code takes 15.73 s for the prefill and 1,391 ms for a decode step of kind 1, and 22.30 s and 4,685 ms of kind 4.

The same candidate on 4 layers on 2 B200 (`--layers 0-3`): mean error 0.0022, worst 0.013, same top token 99.67% (kind 1) and 99.56% (kind 4). The first 6 kept changes on 4 layers on 2 L40S: mean error 0.0001, same top token 100%. The candidate's routed experts run on the tensor cores with each input rounded to a sum of three E4M3 terms, which does not keep the bits, and the difference grows through the layers. No limits exist for the whole model, so this run has no verdict.

The candidate's timing:

| Kind | Batch | Prompt | New | Prefill s | ms per step | Tokens per s | Peak GiB per GPU |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 1 | 256 | 48 | 0.16 | 10.9 | 91.6 | 81.5 to 85.8 |
| 2 | 1 | 2048 | 32 | 0.43 | 11.5 | 87.2 | 81.9 to 86.3 |
| 3 | 1 | 8192 | 16 | 1.27 | 11.7 | 85.7 | 83.6 to 87.9 |
| 4 | 8 | 512 | 24 | 0.70 | 14.0 | 572.8 | 82.4 to 86.8 |
| 5 | 8 | 2048 | 16 | 2.13 | 14.3 | 559.0 | 85.5 to 89.8 |
| 6 | 8 | 4096 | 16 | 3.69 | 14.5 | 552.3 | 90.6 to 94.8 |
| 7 | 32 | 512 | 16 | 2.07 | 16.8 | 1,901.9 | 85.5 to 89.8 |

The candidate needs a B200: its expert product is CUTLASS's kernel for Blackwell tensor cores.
