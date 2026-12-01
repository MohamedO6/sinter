# Ming-Image-0.2-Design

Sources read 2026-11-30. Code facts are from the starting code at commit `d561511` (2026-11-26) of the maker's repository, with the weights at Hub commit `3538f4c` (2026-11-26).

- [card](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design): the model card on the Hugging Face Hub.
- [files](https://huggingface.co/api/models/inclusionAI/Ming-Image-0.2-Design?blobs=true): the file list and sizes of the Hub repository.
- [repo](https://github.com/inclusionAI/Ming-Image): the maker's inference code, with its README and `requirements.txt`.
- [recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/inclusionAI/Ming-Image.md): the vLLM-Omni recipe for Ming-Image, which the card recommends for serving.

## Model

- Made by inclusionAI (Ant Group). Released on the Hub on 2026-11-25. MIT license; the Hub repository is not gated. [card](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design)
- Text to image for visual design: e-commerce hero images, UI design drafts, web pages, spatial renderings, text-rich layouts and images with a transparent background. 0.2 Design uses the same inference code as 0.1 Design. [card](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design) [repo](https://github.com/inclusionAI/Ming-Image)
- The card gives a 6B diffusion transformer. [card](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design)
- The weights are 53 GB in BF16, except the connector, which is stored in FP32: `mllm/` 34 GB, `connector/` 6.2 GB, `transformer/` 12.3 GB, `vae/` 0.25 GB, `mlp/` 0.12 GB. [files](https://huggingface.co/api/models/inclusionAI/Ming-Image-0.2-Design?blobs=true)
- Recommended: 2048×2048 by default; 2560×1440, 2432×1824 and 1664×2496 as 2K examples; 1024×1024 for faster square images. 12 steps, guidance 1.0, BF16, one CUDA GPU with 80 GiB as the validated configuration. [card](https://huggingface.co/inclusionAI/Ming-Image-0.2-Design)
- Community builds on the Hub, not from the maker: FP8, INT8, W4A8, GGUF and MLX files. [files of the search](https://huggingface.co/api/models?search=Ming-Image-0.2)

## Parts

All from the configs of the weights and the [repo](https://github.com/inclusionAI/Ming-Image).

- Language model (`mllm/`): a BailingMoeV2 mixture of experts, 20 layers, hidden size 2048, 256 experts with 8 per token and 1 shared expert, 16 attention heads and 4 key-value heads of 128 dimensions. A Qwen2.5-ViT vision tower comes with it; text to image does not run it.
- The prompt goes through a chat template, and 258 tokens follow it: a start token, 256 query tokens (a 16×16 grid of learned embeddings) and an end token. The language model runs once per image on all of them.
- Connector (`connector/`): the last hidden states of the 256 query tokens go through a linear layer (2048 to 1536), a 28-layer Qwen2 model with its causal masks turned off, and a linear layer (1536 to 2560). They are the first 256 tokens of the caption.
- The hidden states 5, 12 and 20 of the language model (0 is the embeddings) at the prompt's tokens, concatenated (6144 dimensions), go through an RMSNorm and a linear layer to 3840 dimensions. They are the rest of the caption: one token for each token of the prompt in the chat template.
- Transformer (`transformer/`): one stream of image and caption tokens, 30 blocks of dimension 3840 with 30 heads of 128 dimensions, RMSNorm on q and k, a SwiGLU MLP of 10240, and adaLN from the timestep. Before the 30 blocks, 2 blocks refine the image tokens and 2 refine the caption tokens. Patches of 2×2 latent pixels; rotary codes on three axes of 32, 48 and 48 dimensions, computed in FP32 complex numbers.
- The transformer pads the image tokens and the caption tokens each to a multiple of 32 and masks the padding out of attention with a boolean mask. Attention goes through `diffusers.models.attention_dispatch.dispatch_attention_fn`, which calls `F.scaled_dot_product_attention` with that mask.
- Autoencoder (`vae/`): `AutoencoderKLQwenImage` with 4 input and output channels (RGBA), 16 latent channels and 8× smaller latents, with 3D causal convolutions. The code decodes with it in BF16.
- Sampler: flow matching with Euler steps (`FlowMatchEulerDiscreteScheduler`, shift 6), the schedule shifted by the count of image tokens. Guidance 1.0 runs one pass of the transformer per step and no negative pass.

## Starting code

All from the [repo](https://github.com/inclusionAI/Ming-Image).

- Sizes: the code makes an image at the nearest size of a fixed list of aspect ratios, at the 1024 or the 2048 level (the nearer to the square root of width × height), and resizes it with Lanczos to the size asked for when they differ. Ratios from 1:4 to 4:1.
- Seed: the noise comes from `torch.randn` on the CPU with the default generator after `torch.manual_seed(seed)`, in FP32, then moves to the GPU. The latents stay in FP32 between steps.
- The language model runs with eager attention by default; the code refuses `sdpa` for it. FlashAttention 2 is optional (`flash-attn==2.7.3` in the maker's validation).
- The maker pins `torch==2.4.0`, `transformers==4.57.1`, `diffusers==0.36.0` and `transformer-engine[pytorch]==1.11.0`. The code imports Transformer Engine only for an RMSNorm of the vision tower and works without it.
- It does not use `torch.compile` or CUDA graphs. It runs the language model and the connector on every image; it does not cache them.
- The maker's smoke test makes fixed-seed images of one text-to-image case and one layer case on one GPU. The repo states no guarantee of deterministic output.

## Serving numbers from others

From the [recipe](https://github.com/vllm-project/vllm-omni/blob/main/recipes/inclusionAI/Ming-Image.md), for Ming-Image-0.1-Design (the same architecture) on 2 H100 80GB with vLLM 0.30.0, 1024×1024, 12 steps, one request at a time:

| Setting | Seconds per request | Seconds in the diffusion stage | SSIM / PSNR / LPIPS against no cache |
| --- | --- | --- | --- |
| No cache | 2.219 | 1.596 | not applicable |
| TeaCache, threshold 0.30 | 2.068 | 1.465 | 0.948 / 24.51 dB / 0.021 |
| Cache-DiT, threshold 0.16 | 1.698 | 1.289 | 0.853 / 19.11 dB / 0.095 |

- The recipe runs the language model eagerly and compiles the repeated blocks of the transformer with CUDA graphs. It names FlashAttention as the default backend on the H100, and states that SageAttention 2.2.0 can give black or corrupted images.

## Measured by the harness

Two runs on 2026-11-30 of the starting code in the harness's image (torch 2.11, `transformers==4.57.1`, `diffusers==0.36.0`), BF16, eager attention in the language model, on the practice case of each kind. Modal ran the request for an H100 on an NVIDIA H200. Times are for the second image of a case, in seconds; peak memory is `torch.cuda.max_memory_allocated`, weights included.

| Kind | Size | Made at | Caption tokens | Image | Language model and connector | Steps | Decode | Peak memory |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | 2048×2048 | 2048×2048 | 512 | 11.16 | 0.43 | 10.30 | 0.42 | 63.0 GiB |
| 2 | 1024×1024 | 1024×1024 | 512 | 2.62 | 0.44 | 2.08 | 0.09 | 50.6 GiB |
| 3 | 2560×1440 | 2560×1440 | 512 | 9.66 | 0.39 | 8.90 | 0.36 | 61.0 GiB |
| 4 | 1440×2560 | 1440×2560 | 512 | 9.69 | 0.40 | 8.92 | 0.36 | 61.0 GiB |
| 5 | 2432×1824 | 2432×1824 | 512 | 12.33 | 0.39 | 11.49 | 0.45 | 63.9 GiB |
| 6 | 1664×2496 | 1664×2496 | 512 | 11.25 | 0.38 | 10.44 | 0.42 | 62.8 GiB |
| 7 | 1280×720 | 1280×720 | 512 | 2.31 | 0.38 | 1.84 | 0.09 | 50.1 GiB |
| 8 | 1920×1080 | 1280×720 | 512 | 2.39 | 0.44 | 1.86 | 0.08 | 50.1 GiB |
| 9 | 1152×3456 | 1152×3456 | 512 | 10.73 | 0.37 | 9.95 | 0.40 | 62.1 GiB |
| 10 | 2048×2048 | 2048×2048 | 320 | 11.12 | 0.40 | 10.29 | 0.43 | 63.0 GiB |
| 11 | 2048×2048 | 2048×2048 | 1664 | 12.40 | 0.49 | 11.48 | 0.43 | 63.0 GiB |
| 12 | 1024×1024 | 1024×1024 | 1664 | 3.22 | 0.46 | 2.67 | 0.09 | 50.6 GiB |

- Kinds 4, 5, 6, 9 and 11 are not in the target's set of kinds; their rows hold for their sizes and caption lengths.
- A load took 46 to 50 s. The first image of a shape took up to 2.4 s longer than the second.
- Two runs of each case gave the same image bit for bit, and the decode of the chain of single steps gave the original image. The step checks of the original code against its own stored states gave an error of 0 on every step.
- In a profile of one 2048×2048 image (kind 1), the 12 steps took 10.25 s of 11.39 s. The largest kernels were cuDNN's fused attention (`cudnn_generated_fort_native_sdpa_sm90_flash_fprop_wgmma_f16`, 4.21 s in 408 calls), the matrix products (2.81 s) and FP32 elementwise multiplies (0.66 s).

### On the B200

The originals and the calibration run `20261201-070000-full` of 2026-12-01, on the 24 practice and hidden cases of 12 kinds: the 7 kinds of the target's set and kinds 4, 5, 6, 9 and 11 of the table above.

- An image of the starting code took 1.5 to 24.1 s, with a median of 6.25 s. Two arms fit on the GPU. Two runs of each case gave the same image bit for bit.
- A reordering of the transformer's arithmetic moves the final image as much as a harmful change does. `torch.compile` on each block and rotary position codes in real numbers gave a mean difference of 10.9 and 12.2 and a worst spot of 174 and 183, of 255. Their largest single-step error was 0.055. The harmful candidates had single-step errors of 0.23 to 0.68. So the pixel limits pass only changes outside the transformer, and the single-step check judges the rest.
- `torch.compile` on each block of the transformer took 25.6% less time over the kinds.
- With compiled blocks, the first image of a process differed from the chain of its own single steps (mean 2.08, worst spot 143.9), and every later image matched it bit for bit. One 2-step image at load removed the difference.

