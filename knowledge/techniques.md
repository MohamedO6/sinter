# Techniques that keep the output the same

Sources read 2026-11-19. No source measures FLUX 3 Image Klein, and none measures a B200. Each gain applies to the model and the GPU that are named with it.

In these sources, "lossless" means a rounding-level difference, not identical bits. SGLang reports 34.5 dB PSNR between its `exact` and `lossless` tiers on FLUX.1-dev, and 32.5 dB between one GPU and two. [sglang-perf]

"Output: not stated" means that the source does not say whether the output changes.

## Compilation

See [`software/torch-compile.md`](software/torch-compile.md) for the modes and their limits.

- **`torch.compile` on the transformer, with `fullgraph=True`.** FLUX.1-dev, H100, 28 steps: 6.7 s to 4.5 s (1.5x). [compile-guide] Output: "minor numerical differences". [flux-fast]
- **Compile modes.** The gain of each mode on a diffusion model: not stated. `max-autotune` adds "tens of minutes" of compile time. [modal] Output: not stated.
- **CUDA graphs.** Gain on a diffusion model: not stated. SGLang says that its CUDA graph path is "not a guarantee of byte-identical output". [sglang-perf] Baseten says that graph capture "can wipe out kernel-level gains". [baseten]
- **Inductor flags** `conv_1x1_as_mm`, `coordinate_descent_tuning`, and `epilogue_fusion=False`. Gain of each: not stated. [flux-fast-blog] Output: not stated.

## Warmup time

- **Regional compilation** (`compile_repeated_blocks`). FLUX.1-dev, H100: the cold compile goes from 67.4 s to 9.6 s, and to 2.4 s with a warm cache. The runtime gain stays 1.5x. [compile-guide]
- **Saved compile cache** (`save_cache_artifacts`). It needs the same PyTorch, Triton, and GPU. [cache] Modal says that it "didn't offer a large speedup". [modal]
- **`torch.export` with AOTInductor.** No compile at start, and about 5% slower than `torch.compile`. [flux-fast]

## Attention

- **Attention backend.** SDXL, A100: 4.63 s to 3.31 s for `scaled_dot_product_attention` against naive attention. [gen-ai-3] FlashAttention-3 is "substantially faster" than FlashAttention-2 on an H100; the number is not stated. [flux-fast] Output: "Switching backends can change floating-point rounding". [sglang-attn]
- **Fused QKV projections.** SDXL, A100: 2.54 s to 2.52 s, together with the removal of syncs. [gen-ai-3] No gain beyond noise after compilation. [flux-fast] Output: not stated.

## Pipeline

- **Remove CPU-GPU syncs and graph breaks**, for example `scheduler.set_begin_index(0)`, sigmas kept on the CPU, and `return_dict=False`. Gain: not stated. [flux-fast-blog] [diffusers] Output: not stated.
- **Cache the text embeddings and the VAE posteriors.** SGLang has this on by default and says that it "preserves the encoded values". Gain: not stated. [sglang-cache]
- **Cache the guidance modulation.** Qwen-Image, B300, FP8: 2.1%. It needs two guidance passes. [baseten] Output: not stated.
- **VAE decode with `channels_last` and a compiled `vae.decode`.** Gain: not stated. [diffusers] [flux-fast] Output: not stated.

## Kernel fusion

All from [baseten], on a B300 with FP8 weights in SGLang. Each number is the latency reduction of the whole request. Output: not stated.

| Kernel | Qwen-Image | FLUX.2 |
| --- | --- | --- |
| QKV GEMM with a fused epilogue (bias, QK norm, RoPE, buffer write) | 15.8% | 1.3% |
| Norm plus quantization | 4.3% | 0.7% |
| Bias absorption | 5.2% | not stated |
| QK norm plus RoPE | not stated | 2.3% |
| SwiGLU plus quantization | not stated | 2.3% |
| Gated residual norm | not stated | 1.2% |
| All kernels together | 42.3% | 15.2% |

- AdaLN `scale_shift_muladd`: 1.22x for the kernel alone. [baseten]
- A custom RMSNorm kernel: LTX-Video, H100, 1.43x with `torch.compile`, against 1.34x for `torch.compile` alone. [hf-kernels]

## FP8

- **Quantization scales packed at load.** Qwen-Image 7.3%, FLUX.2 6.1%, B300. Output: bit-identical. [baseten]

## Flags

- **TF32.** It affects FP32 operations only. A100 matmul: about 7x, with a relative error of 0.0022 against 0.000039. [cuda-notes] SGLang puts TF32 in its lossy tier. [sglang-perf]
- **`cudnn.benchmark`.** It can pick a different algorithm between runs. Gain: not stated. [randomness]

## Out of scope: these change the output

- Quantization: torchao dynamic float8 or int8, NF4, NVFP4. [flux-fast-blog] [compile-guide] [baseten]
- First Block Cache and TeaCache. [modal]
- Cache-DiT, DBCache, and TaylorSeer. [sglang-cache]
- Fewer steps, or a different scheduler. [diffusers]
- SageAttention, sparse attention, and FP8 attention. [sglang-attn]
- VAE decode at a lower precision. [sglang-perf]

## Sources

- [flux-fast-blog]: https://pytorch.org/blog/presenting-flux-fast-making-flux-go-brrr-on-h100s/
- [flux-fast]: https://github.com/huggingface/flux-fast
- [compile-guide]: https://pytorch.org/blog/torch-compile-and-diffusers-a-hands-on-guide-to-peak-performance/
- [gen-ai-3]: https://pytorch.org/blog/accelerating-generative-ai-3/
- [modal]: https://modal.com/blog/flux-3x-faster (the GPU is not named)
- [baseten]: https://www.baseten.co/blog/agentic-kernels-in-production/
- [diffusers]: https://huggingface.co/docs/diffusers/optimization/fp16
- [hf-kernels]: https://huggingface.co/blog/custom-cuda-kernels-agent-skills
- [sglang-perf]: https://docs.sglang.io/docs/sglang-diffusion/performance-optimization.md
- [sglang-attn]: https://docs.sglang.io/docs/sglang-diffusion/attention_backends.md
- [sglang-cache]: https://docs.sglang.io/docs/sglang-diffusion/caching-acceleration
- [cache]: https://docs.pytorch.org/tutorials/recipes/torch_compile_caching_tutorial.html
- [cuda-notes]: https://docs.pytorch.org/docs/2.15/notes/cuda.html
- [randomness]: https://docs.pytorch.org/docs/2.15/notes/randomness.html
