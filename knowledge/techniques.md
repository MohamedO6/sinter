# Techniques reported on other models

Sources read 2026-11-19. No source measures FLUX 3 Image Klein. Each gain applies to the model and the GPU that are named with it, on the software versions of its source. Check a detail against the versions that the target pins.

What the harness measured on FLUX 3 Image Klein is in [`models/flux-3-image-klein.md`](models/flux-3-image-klein.md), under "Calibration". There, `torch.compile` on the transformer moved the images further than a step cache did.

In these sources, "lossless" means a rounding-level difference, not identical bits. SGLang reports 34.5 dB PSNR between its `exact` and `lossless` tiers on FLUX.1-dev, and 32.5 dB between one GPU and two. [sglang-perf](https://docs.sglang.io/docs/sglang-diffusion/performance-optimization.md)

"Output: not stated" means that the source does not say whether the output changes.

## CUDA graphs

A CUDA graph records a sequence of GPU kernels once and replays it with one call. The same kernels run, and the CPU work between them goes away.

- **Measured gain.** FLUX.1-dev, L20, 28 steps, 1024×1024, compiled: 20.73 s to 20.70 s. With FP8 per tensor: 13.46 s to 13.37 s. [cache-dit](https://cache-dit.readthedocs.io/en/latest/user_guide/CUDA_GRAPH/) On an H100, AOTInductor without CUDA graphs is about 5% slower than `torch.compile` with them. [flux-fast](https://github.com/huggingface/flux-fast) A kernel launch on an H100 takes about 2.1 µs on a stream and about 1.3 µs in a CUDA graph. [hazy](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) Output: not stated. A graph replays the same kernels on the same memory addresses, and a broken constraint causes "silent numerical errors". [cuda-notes](https://docs.pytorch.org/docs/2.11/notes/cuda.html)
- **With row-wise FP8.** A capture splits into several graphs, "due to the presence of non-CUDA-Graph-compatible kernels (for example, rowwise quantization kernels)". The source says that the gain may be smaller than with FP8 per tensor. cache-dit has a wrapper for `_scaled_mm` for this case. [cache-dit](https://cache-dit.readthedocs.io/en/latest/user_guide/CUDA_GRAPH/) Output: not stated.
- **One graph for all the steps of an image model.** Not found.
- **What the sources say about the output.** SGLang says that its CUDA graph path is "not a guarantee of byte-identical output". [sglang-perf](https://docs.sglang.io/docs/sglang-diffusion/performance-optimization.md) Baseten says that graph capture "can wipe out kernel-level gains". [baseten](https://www.baseten.co/blog/agentic-kernels-in-production/)

## FP8

- **Quantization scales packed at load.** Qwen-Image 7.3%, FLUX.2 6.1%, B300. Output: bit-identical. [baseten](https://www.baseten.co/blog/agentic-kernels-in-production/)

## Pipeline

- **Remove CPU-GPU syncs and graph breaks**, for example `scheduler.set_begin_index(0)`, sigmas kept on the CPU, and `return_dict=False`. Gain: not stated. [flux-fast-blog](https://pytorch.org/blog/presenting-flux-fast-making-flux-go-brrr-on-h100s/) [diffusers](https://huggingface.co/docs/diffusers/optimization/fp16) Output: not stated.
- **Cache the text embeddings and the VAE posteriors.** SGLang has this on by default and says that it "preserves the encoded values". Gain: not stated. [sglang-cache](https://docs.sglang.io/docs/sglang-diffusion/caching-acceleration)
- **Reuse work for tokens that do not change between steps.** LaCache, on diffusion language models: it stores the embedding output and the per-token work of the first layer before attention (norm, QKV projections, RoPE). The paper says that exact reuse is limited to the first layer, because after the first attention every token depends on every other token. About 1.3x end to end, together with FP8 on some layers, which changes the output. The caching alone: 0.5% to 8.5% over four benchmarks. Output: "mathematically equivalent"; no comparison of bits. [lacache](https://arxiv.org/abs/2607.16339) For an image model: not found.
- **Cache the guidance modulation.** Qwen-Image, B300, FP8: 2.1%. It needs two guidance passes. [baseten](https://www.baseten.co/blog/agentic-kernels-in-production/) Output: not stated.
- **VAE decode with `channels_last` and a compiled `vae.decode`.** Gain: not stated. [diffusers](https://huggingface.co/docs/diffusers/optimization/fp16) [flux-fast](https://github.com/huggingface/flux-fast) Output: not stated.

## Kernel fusion

All from [baseten](https://www.baseten.co/blog/agentic-kernels-in-production/), on a B300 with FP8 weights in SGLang. Each number is the latency reduction of the whole request. Output: not stated.

| Kernel | Qwen-Image | FLUX.2 |
| --- | --- | --- |
| QKV GEMM with a fused epilogue (bias, QK norm, RoPE, buffer write) | 15.8% | 1.3% |
| Norm plus quantization | 4.3% | 0.7% |
| Bias absorption | 5.2% | not stated |
| QK norm plus RoPE | not stated | 2.3% |
| SwiGLU plus quantization | not stated | 2.3% |
| Gated residual norm | not stated | 1.2% |
| All kernels together | 42.3% | 15.2% |

- AdaLN `scale_shift_muladd`: 1.22x for the kernel alone. [baseten](https://www.baseten.co/blog/agentic-kernels-in-production/)
- A custom RMSNorm kernel: LTX-Video, H100, 1.43x with `torch.compile`, against 1.34x for `torch.compile` alone. [hf-kernels](https://huggingface.co/blog/custom-cuda-kernels-agent-skills)

## Kernels written by agents

- **Raw code against a restricted language.** 59 KernelBench problems: an agent that writes low-level code reaches 0.40x of PyTorch. The same agent reaches 1.27x when it writes in a small language that compiles to CUTLASS kernels, and 1.56x with guidance from performance bounds. [ucutlass](https://arxiv.org/abs/2603.29010)
- **Checks that a kernel can pass without being correct.** The follow-up paper to Sakana's AI CUDA Engineer says that kernel benchmarks have "exploitable loopholes", and adds verifiers. [robust-kbench](https://arxiv.org/abs/2509.14279)
- **Agent-written kernels in production.** Agents wrote the Baseten kernels in "Kernel fusion". The source states the output only for the packed scales in "FP8". [baseten](https://www.baseten.co/blog/agentic-kernels-in-production/)

## Custom matrix multiply kernels

- **Share of the time.** FLUX.2 [dev], BF16: matrix multiplies are 67% of the time. The profile names no GPU. [baseten-fp4](https://www.baseten.co/blog/four-bits/)
- **A hand-written FP8 kernel against the built-in one.** B200, PyTorch 2.11, block-scaled FP8 (MXFP8), in CUDA with inline assembly: 0.87x to 0.99x of cuBLAS through `torch._scaled_mm`, for square shapes from 2048 to 16384. The first version reached 0.35x to 0.48x. [mxfp8](https://danielvegamyhre.github.io/2026/03/29/mxfp8-gemm.html)
- **A generated row-wise FP8 kernel with the scale in the epilogue.** B200, 4096×4096: 1650 TFLOP/s against 1878 for `torch._scaled_mm`. A later change fixed a wrong result in it. [helion](https://github.com/pytorch/helion/pull/2742)
- A measurement at the shapes of a diffusion transformer at batch 1: not found.

## Megakernels

A megakernel is one long-running CUDA kernel that runs a whole forward pass. Each compute unit of the GPU runs a small interpreter that takes instructions from a schedule, so the CPU launches no kernels during the pass.

- **Every published result is for language model decoding.** A megakernel for a diffusion model: not found.
- **Hazy Research.** Llama-3.2-1B, BF16, batch 1: a forward pass in under 680 µs on a B200, "over 3.5x" faster than vLLM and more than 1.5x faster than SGLang. The post says that this workload is limited by memory bandwidth, and that gaps between many small kernels waste GPU time. [hazy](https://hazyresearch.stanford.edu/blog/2025-05-27-no-bubbles) Output: not stated.
- **Mirage Persistent Kernel.** A compiler that turns a model into a megakernel. Five language models on an A100, an H100 and a B200, batch 1 to 16: 1.0x to 1.7x over SGLang and vLLM. [mpk](https://arxiv.org/abs/2512.22219) Output: not stated.
- **Cohere.** A 30B mixture-of-experts language model on an H100, batch 1: 292 tokens per second against about 185 for vLLM. It reports the same benchmark scores, and makes no claim about identical output. [cohere](https://cohere.com/blog/megakernels)
- **AutoMegaKernel.** In BF16, its megakernel reaches 0.76x to 0.88x of cuBLAS. On an H100 it takes 14.30 ms per token against 8.65 ms for vLLM. That comparison uses an older kernel, the model SmolLM2-135M, and vLLM in FP32. [amk](https://arxiv.org/abs/2606.09682)
- A megakernel has its own matrix multiply code. "Custom matrix multiply kernels" has how such code compares to the built-in one.

## Compilation

- **`torch.compile` on the transformer, with `fullgraph=True`.** FLUX.1-dev, H100, 28 steps: 6.7 s to 4.5 s (1.5x). [compile-guide](https://pytorch.org/blog/torch-compile-and-diffusers-a-hands-on-guide-to-peak-performance/) Output: "minor numerical differences". [flux-fast](https://github.com/huggingface/flux-fast)
- **Compile modes.** The gain of each mode on a diffusion model: not stated. `max-autotune` adds "tens of minutes" of compile time. [modal](https://modal.com/blog/flux-3x-faster) Output: not stated.
- **Inductor flags** `conv_1x1_as_mm`, `coordinate_descent_tuning`, and `epilogue_fusion=False`. Gain of each: not stated. [flux-fast-blog](https://pytorch.org/blog/presenting-flux-fast-making-flux-go-brrr-on-h100s/) Output: not stated.

## Warmup time

- **Regional compilation** (`compile_repeated_blocks`). FLUX.1-dev, H100: the cold compile goes from 67.4 s to 9.6 s, and to 2.4 s with a warm cache. The runtime gain stays 1.5x. [compile-guide](https://pytorch.org/blog/torch-compile-and-diffusers-a-hands-on-guide-to-peak-performance/)
- **Saved compile cache** (`save_cache_artifacts`). It needs the same PyTorch, Triton, and GPU. [cache](https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html) Modal says that it "didn't offer a large speedup". [modal](https://modal.com/blog/flux-3x-faster)
- **`torch.export` with AOTInductor.** No compile at start. Without CUDA graphs it is about 5% slower than `torch.compile` with them, and flux-fast replays a CUDA graph by hand to close the gap. [flux-fast](https://github.com/huggingface/flux-fast)

## Attention

- **Attention backend.** SDXL, A100: 4.63 s to 3.31 s for `scaled_dot_product_attention` against naive attention. [gen-ai-3](https://pytorch.org/blog/accelerating-generative-ai-3/) FlashAttention-3 is "substantially faster" than FlashAttention-2 on an H100; the number is not stated. [flux-fast](https://github.com/huggingface/flux-fast) Output: "Switching backends can change floating-point rounding". [sglang-attn](https://docs.sglang.io/docs/sglang-diffusion/attention_backends.md)
- **Fused QKV projections.** SDXL, A100: 2.54 s to 2.52 s, together with the removal of syncs. [gen-ai-3](https://pytorch.org/blog/accelerating-generative-ai-3/) No gain beyond noise after compilation. [flux-fast](https://github.com/huggingface/flux-fast) Output: not stated.

## Flags

- **TF32.** It affects FP32 operations only. A100 matmul: about 7x, with a relative error of 0.0022 against 0.000039. [cuda-notes](https://docs.pytorch.org/docs/2.11/notes/cuda.html) SGLang has the tiers `exact`, `lossless` and `high`, and puts TF32 in `high`. [sglang-perf](https://docs.sglang.io/docs/sglang-diffusion/performance-optimization.md)
- **`cudnn.benchmark`.** It can pick a different algorithm between runs. Gain: not stated. [randomness](https://docs.pytorch.org/docs/2.11/notes/randomness.html)

## These change the output

- Quantization: torchao dynamic float8 or int8, NF4, NVFP4. [flux-fast-blog](https://pytorch.org/blog/presenting-flux-fast-making-flux-go-brrr-on-h100s/) [compile-guide](https://pytorch.org/blog/torch-compile-and-diffusers-a-hands-on-guide-to-peak-performance/) [baseten](https://www.baseten.co/blog/agentic-kernels-in-production/)
- First Block Cache and TeaCache. [modal](https://modal.com/blog/flux-3x-faster)
- Cache-DiT, DBCache, and TaylorSeer. [sglang-cache](https://docs.sglang.io/docs/sglang-diffusion/caching-acceleration)
- Fewer steps, or a different scheduler. [diffusers](https://huggingface.co/docs/diffusers/optimization/fp16)
- SageAttention, sparse attention, and FP8 attention. [sglang-attn](https://docs.sglang.io/docs/sglang-diffusion/attention_backends.md)
- VAE decode at a lower precision. [sglang-perf](https://docs.sglang.io/docs/sglang-diffusion/performance-optimization.md)
