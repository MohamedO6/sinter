# FLUX 3 Image Klein

Sources read 2026-11-19. Code facts are from the starting code at commit `bfc8889` (2026-10-17).

- [repo]: https://github.com/black-forest-labs/flux-3-image-klein
- [card]: https://huggingface.co/black-forest-labs/flux-3-image-klein
- [blog]: https://bfl.ai/blog/flux-3-image-klein

## Model

- Step-distilled image model with a 5.6B image transformer. [card]
- Text encoder: Qwen3-VL-4B-Instruct. It is not quantized. [card] [repo]
- The autoencoder runs in FP32. All other tensors are BF16. [repo]
- Defaults: 16 steps, no guidance, 1024×1024. [repo]
- The weights have the FLUX Kommunity License v1.0, and the Hub repo is gated. The code has the Apache 2.0 license. [card] [repo]

## FP8 build (`variants/fp8r`)

All from [repo], file `src/flux3/fp8.py` and `checkpoint.py`.

- "fp8r" means row-wise FP8. The build is one `model.safetensors` file of 6.27 GB.
- The weights are stored as `torch.float8_e4m3fn`, with one FP32 scale per output row (`weight_scale`).
- `checkpoint.swap_linears` replaces each `nn.Linear` that has a `weight_scale` with `FP8Linear`.
- The matmul runs in FP8. On each call, `FP8Linear` casts the activations to BF16, quantizes them per row to E4M3, and calls `torch._scaled_mm` with BF16 output and `use_fast_accum=True`.
- `FP8Linear` pads N and K to a multiple of 256, and the rows to a multiple of 128.
- It runs on Ada, Hopper, and Blackwell GPUs. It needs no extra package.
- The files `manifest.json` and `hf_quant_config.json` of the build were not read, because the Hub repo is gated.

## Starting code

All from [repo].

- Versions: Python 3.10 to 3.12, `torch==2.11.0`, `torchvision` 0.26.0, `triton` 3.6.0, `transformers` 5.8.1, CUDA 13.0 wheels (`cu130`). The repo says "Tested on B200".
- Install: `pip install -e . --extra-index-url https://download.pytorch.org/whl/cu130`.
- Weights: `hf download black-forest-labs/flux-3-image-klein --local-dir weights/flux-3-image-klein`. The README example adds `--exclude 'variants/*'`, which leaves out the FP8 build.
- One image: `python scripts/cli.py "<prompt>" --model distilled --fp8 --no-pup --seed 7 --out out.png`.
- `--no-pup` turns the prompt upsampler off. The README says that results are weaker without it, unless the prompt is already an upsampler caption.
- The install also downloads an NSFW classifier (`Falconsai/nsfw_image_detection`). How the pipeline uses it was not read.
- Seed: the starting noise comes from `torch.randn` on the CPU with `torch.Generator().manual_seed(seed)`. It is cast to BF16, then to FP32, then moved to the GPU. Without a seed, the seed is `sha256(caption) mod 2**32`.
- The repo and the model card state no guarantee of deterministic output.

## What the starting code does and does not do

All from [repo].

- It does not use `torch.compile` or CUDA graphs.
- Attention is `F.scaled_dot_product_attention`, forced to `SDPBackend.CUDNN_ATTENTION`, in a Python loop over the samples.
- Sampling runs under `inference_mode` and BF16 autocast.
- It encodes the text on every call. It does not cache text embeddings.
- It pads the text length to a multiple of 80.
- `denoise_flow_map` calls `.item()` on the schedule and `fill_` on an input tensor in every step. `dit.forward` has Python loops over `mode_indices`. See [`software/torch-compile.md`](../software/torch-compile.md) for what these do to a compiled loop.

## Published numbers

- 0.55 s per image on a GB300, at 16 steps and 1024×1024, with the fastest build for that GPU. NVIDIA measured it. [blog] [card]
- Peak GPU memory on a B200 at 1024×1024 with the upsampler off: 31 GB for BF16, 26 GB for FP8, 25 GB for NVFP4. [blog] [card]
- About 3 s per image on an H200 for the distilled model. The precision is not stated. [repo]
- FP8 latency on a B200: not stated.
