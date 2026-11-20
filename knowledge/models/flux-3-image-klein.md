# FLUX 3 Image Klein

Sources read 2026-11-19. Code facts are from the starting code at commit `bfc8889` (2026-10-17).


## Model

- Step-distilled image model with a 5.6B image transformer. [card](https://huggingface.co/black-forest-labs/flux-3-image-klein)
- Text encoder: Qwen3-VL-4B-Instruct. It is not quantized. [card](https://huggingface.co/black-forest-labs/flux-3-image-klein) [repo](https://github.com/black-forest-labs/flux-3-image-klein)
- The autoencoder runs in FP32. All other tensors are BF16. [repo](https://github.com/black-forest-labs/flux-3-image-klein)
- Defaults: 16 steps, no guidance, 1024×1024. [repo](https://github.com/black-forest-labs/flux-3-image-klein)

## FP8 build (`variants/fp8r`)

All from [repo](https://github.com/black-forest-labs/flux-3-image-klein), file `src/flux3/fp8.py` and `checkpoint.py`.

- "fp8r" means row-wise FP8. The build is one `model.safetensors` file of 6.27 GB.
- The weights are stored as `torch.float8_e4m3fn`, with one FP32 scale per output row (`weight_scale`).
- `checkpoint.swap_linears` replaces each `nn.Linear` that has a `weight_scale` with `FP8Linear`.
- The matmul runs in FP8. On each call, `FP8Linear` casts the activations to BF16, quantizes them per row to E4M3, and calls `torch._scaled_mm` with BF16 output and `use_fast_accum=True`.
- `FP8Linear` pads N and K to a multiple of 256, and the rows to a multiple of 128.
- It runs on Ada, Hopper, and Blackwell GPUs. It needs no extra package.
- The files `manifest.json` and `hf_quant_config.json` of the build were not read, because the Hub repo is gated.

## Starting code

All from [repo](https://github.com/black-forest-labs/flux-3-image-klein).

- Seed: the starting noise comes from `torch.randn` on the CPU with `torch.Generator().manual_seed(seed)`. It is cast to BF16, then to FP32, then moved to the GPU. Without a seed, the seed is `sha256(caption) mod 2**32`.
- The repo and the model card state no guarantee of deterministic output.

## What the starting code does and does not do

All from [repo](https://github.com/black-forest-labs/flux-3-image-klein).

- It does not use `torch.compile` or CUDA graphs.
- Attention is `F.scaled_dot_product_attention`, forced to `SDPBackend.CUDNN_ATTENTION`, in a Python loop over the samples.
- Sampling runs under `inference_mode` and BF16 autocast.
- It encodes the text on every call. It does not cache text embeddings.
- It pads the text length to a multiple of 80.
- `denoise_flow_map` calls `.item()` on the schedule and `fill_` on an input tensor in every step. `dit.forward` has Python loops over `mode_indices`. The PyTorch documentation of the pinned version says what these do to a compiled loop.

## Calibration

From the harness's calibration of 2026-11-19, on a B200 except where a row names another GPU. The raw results are in the S3 store, and the spec has the same table under "What calibration found". Each number is the difference from the original images on the 0 to 255 scale, as the largest over 26 images: the average over the image, then the worst 16×16 spot.

| Change | Average | Worst spot | Faster by |
| --- | --- | --- | --- |
| The starting code again | 0 | 0 | 0.2% |
| The autoencoder in another memory layout | 0 | 0 | -2.0% |
| PyTorch chooses the attention backend | 0 | 0 | -0.1% |
| The autoencoder decodes in BF16 | 0.28 | 1.14 | 0.3% |
| `torch.compile` on the transformer | 18.8 | 178.8 | 57.8% |
| The FP8 quantization multiplies by 1/scale where the starting code divides (on an L40S) | 14.5 | 121.7 | not measured |
| 3 of 16 steps reuse the step before | 12.5 | 186.9 | 17.2% |
| 15 steps | 28.5 | 183.2 | 5.5% |

- Three changes moved the images by 0: a rerun, the autoencoder in another memory layout, and the attention backend chosen by PyTorch.
- A change outside the transformer can move the images. The autoencoder in BF16 moved them by 0.28.
- `torch.compile` and the 1/scale change keep the math of the transformer and change where its results are rounded. They moved the average by 18.8 and 14.5. The step cache moved it by 12.5.
