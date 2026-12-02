# Qwen 3.8 27B

Sources read 2026-12-02. Code facts are from the starting code in `targets/qwen/code/` and from transformers 5.25.0, with the weights at Hub commit `3756181` of `Qwen/Qwen3.8-27B`.

- [card](https://huggingface.co/Qwen/Qwen3.8-27B): the model card on the Hugging Face Hub.
- [config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json): `config.json` at the pinned commit.
- [transformers](https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/qwen3_5): `modeling_qwen3_5.py` and `configuration_qwen3_5.py` of transformers 5.25.0.
- [cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B): the SGLang cookbook page for Qwen3.8-27B.

## Model

- Made by the Qwen team (Alibaba). A dense model of 27B parameters, a native vision-language model, "built on the architectural foundation of Qwen3.5", for coding and agentic work. Thinking mode is on by default. [card](https://huggingface.co/Qwen/Qwen3.8-27B)
- Apache 2.0, not gated. Created on the Hub 2026-08-05; the pinned commit is of 2026-11-07. [card](https://huggingface.co/Qwen/Qwen3.8-27B)
- The context is 262,144 tokens natively, and up to 1M with YaRN set in the config. [card](https://huggingface.co/Qwen/Qwen3.8-27B)
- The architecture is `Qwen3_5ForConditionalGeneration` (model type `qwen3_5`, the config written by transformers 5.8.0.dev0). transformers 5.25.0 has it, and its `Qwen3_5ForCausalLM` loads the language model from the released files, skipping the vision and MTP tensors. [config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json) [transformers](https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/qwen3_5)
- The language model: 64 layers of hidden size 5,120, laid out as 16 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN)): layers 3, 7, ..., 63 are attention, the other 48 are linear attention. The FFN is SiLU-gated, 17,408 wide. The vocabulary is 248,320, the embeddings and the output head are not tied, and the RMS norm epsilon is 1e-6. [card](https://huggingface.co/Qwen/Qwen3.8-27B) [config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json)
- Gated attention: 24 query heads and 4 key-value heads of 256. `q_proj` gives a query and a gate per head; the attention output is multiplied by sigmoid(gate) before `o_proj`. q and k are RMS-normed per head. The rotary embeddings turn the first 64 dimensions of each head (partial rotary factor 0.25, base 1e7), with `rotate_half` over the halves of those 64. The config has interleaved multimodal rotary sections [11, 11, 10]; for text the three position ids are equal, so it is plain rotary. [config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json) [transformers](https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/qwen3_5)
- Gated DeltaNet: `in_proj_qkv` gives 16 query and 16 key heads of 128 and 48 value heads of 128 (10,240 channels), which go through a causal depthwise convolution over the last 4 tokens and SiLU. q and k are L2-normed and repeated to 48 heads; q is scaled by 128^-0.5. Per token and head, beta = sigmoid(`in_proj_b`) and g = −exp(`A_log`) · softplus(`in_proj_a` + `dt_bias`). A state [128, 128] per head decays by exp(g) and takes the delta-rule update with beta. The output goes through an RMS norm per head, times SiLU(`in_proj_z`), then `out_proj`. [transformers](https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/qwen3_5)
- The reference's dtypes: the residual stream and every branch are bfloat16; the norms are computed in float32 with a zero-centered weight (1 + w); the gated delta rule and its state are float32 (`mamba_ssm_dtype` float32). A prefill runs the rule in chunks of 64 tokens; a decode step runs it one token at a time. [transformers](https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/qwen3_5) [config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json)
- On a GPU, transformers takes the convolution and the delta rule from the `causal-conv1d` and `flash-linear-attention` packages when they are installed, from Hub kernels when the model is kernelized, and from its own PyTorch code otherwise (`integrations/hub_kernels.py`). `from_pretrained` kernelizes by default when the `kernels` package is installed (`use_kernels` is None, then True, unless `USE_HUB_KERNELS` says no; `modeling_utils.py`). The runtime of the target installs `kernels` and neither package, so on a GPU transformers takes from the Hub FLA's `chunk_gated_delta_rule`, `fused_recurrent_gated_delta_rule` and `FusedRMSNormGated`, and mamba-ssm's `causal_conv1d_fn` and `causal_conv1d_update`. The starting code runs the same kernels on a GPU (`code/qwen/kernels.py`). Its PyTorch path convolves a prefill with padding 3, and a decode step over the 4 cached inputs and the new one. Its SDPA call passes `enable_gqa` when there is no mask (a prefill from the first token, and a decode step) and repeats the key-value heads when there is one (`integrations/sdpa_attention.py`). [transformers](https://github.com/huggingface/transformers/tree/v5.25.0/src/transformers/models/qwen3_5)
- What `kernels==0.19.1` loads for transformers 5.25.0 on 2026-12-02. A `version=N` of the mapping is the branch `vN` of the Hub kernel repository; a build is a folder `build/<variant>/`. [hub_kernels.py](https://github.com/huggingface/transformers/blob/v5.25.0/src/transformers/integrations/hub_kernels.py)
  - `kernels-community/fla`, `version=3`: revision `cf71038b46ee0fee3585e3513a23388f7322ac57`, FLA 0.6.0, MIT license, the universal build `build/torch-cuda/` (Python and Triton source). It depends on the Hub kernel `kernels-community/einops`, which the copied files do not use. The starting code holds the files that the three functions need in `code/qwen/fla/`. [repo](https://huggingface.co/kernels-community/fla/tree/cf71038b46ee0fee3585e3513a23388f7322ac57)
  - `kernels-community/mamba-ssm`, `version=5`: revision `6ba19f2c640666852eb9cb21c70f6364c19d5c75`, mamba-ssm 2.2.4, Apache 2.0, the build `build/torch211-cu130-x86_64-linux/` for torch 2.11 and CUDA 13.0. Its CUDA code is one compiled library, `_mamba_ssm_cuda_3069a41.abi3.so` (742 MB, sha256 `8c85d79a…b56d8`, kernel source commit `3069a41`), with the convolution and the rest of mamba-ssm. The image downloads it to `/opt/mamba-ssm/` (`runtime.json`); `code/qwen/kernels.py` loads it and calls its two convolution ops as mamba-ssm's Python wrappers do. [repo](https://huggingface.co/kernels-community/mamba-ssm/tree/6ba19f2c640666852eb9cb21c70f6364c19d5c75)
  - The mapping also names `Qwen3_5GatedDeltaNet` from `Atlas-Inference/gdn`, only for compute capability 12.1 (DGX Spark) and ROCm 11.5, and liger's RMSNorm, which this model's zero-centered norm does not use.
- FLA's Triton kernels choose among several configurations per kernel by timing them at their first call in a process (`triton.autotune`, with `cache_results`, so the choice is kept in `~/.triton`). Some choices change the block sizes of a reduction, such as `BK` of `chunk_fwd_kernel_o` (32, 64 or 128 of the 128 key dimensions), so two processes can round differently if their timings pick differently.
- The weights: 18 safetensors files, 55.6 GB, all bfloat16, 1,199 tensors. The language model's tensors are `model.language_model.*` (48.7 GB of layers, 2.5 GB of embeddings) and `lm_head.weight` (2.5 GB); the vision encoder (`model.visual.*`, 27 blocks, 0.9 GB) and one MTP layer (`mtp.*`, 0.8 GB) are not used here. Read from the headers of every file. [config](https://huggingface.co/Qwen/Qwen3.8-27B/blob/37561816e66b5b9153b1b64c10968c18c1e6f4a0/config.json)
- The tokenizer has no BOS token (`add_bos_token` false). `bos_token_id` in the config is 248044, `<|endoftext|>`, the document separator; the cases start each request with it. [card](https://huggingface.co/Qwen/Qwen3.8-27B)

## Memory

- Per request and token, the 16 attention layers keep 64 KB of keys and values in bfloat16. The 48 linear layers keep a fixed state of 3.1 MB per layer in float32 (48 × 128 × 128 × 4 bytes), 151 MB per request, and 82 KB of convolution input per layer (the last 4 tokens); the state of a request weighs as much as the keys and values of 2,300 tokens.
- The weights that a run of all 64 layers holds, with the embeddings and without the output head, are 51.2 GB (47.7 GiB).

## Serving numbers from others

- The cookbook serves the model on one GPU (H200, RTX PRO 6000, RTX 5090, DGX Spark), in BF16, FP8 and NVFP4, with the MTP head or other draft models for speculative decoding. Its H200 recipes use 32,768-token prefill chunks. The GDN state can be bfloat16 in place of float32, which fits more tokens of cache; the page says to "treat bfloat16 as an accuracy gate and validate it for your workload". The page names no B200 numbers. [cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B)
- On a 32 GB card, a draft model gives 4.92 ms median time per output token at an accept length of 4.29, NVFP4 weights. [cookbook](https://docs.sglang.io/cookbook/autoregressive/Qwen/Qwen3.8-27B)

## Measured by the harness

### On the CPU

`tests/test_qwen.py` compares the starting code with transformers' `Qwen3_5ForCausalLM` on a tiny random checkpoint in bfloat16 (8 layers, the released tensor names): the hidden states after each layer, the scores of a prefill of 150 tokens, and 10 decode steps with the cache are equal to the bit.

### On a GPU

`targets/qwen/diagnose_layer.py` on a B200 (2026-12-02), layer 0, 2 prompts of 2,048 tokens and one decode step: transformers with `use_kernels=False` gave every intermediate equal to the bit to the PyTorch path of the starting code. With `use_kernels=True`, the Hub kernels against that PyTorch path, each fed transformers' own input (relative error over the tensor):

| Step | Prefill | Decode step |
| --- | --- | --- |
| Convolution and SiLU (mamba-ssm) | 1.066e-3 | 1.044e-3 |
| Delta rule output (FLA) | 2.406e-3 | 1.313e-6 |
| Delta rule final state (FLA) | 3.606e-3 | 6.702e-8 |
| Gated RMS norm (FLA) | 2.850e-3 | 1.676e-3 |

`targets/qwen/gpu_check.py` on a B200 (2026-12-02), all 64 layers, 2 prompts of 2,048 random tokens and 32 decode steps:

- Against transformers as `from_pretrained` loads it (`use_kernels=True`), the starting code is equal to the bit after every layer, at the prompt positions and at the decoded ones, and the scores are equal.
- Against transformers with `use_kernels=False`, the relative error of the hidden states is 2.8e-3 after layer 0 and 8.2e-3 after layer 63, and 1.2e-2 at most. The scores differ by 7.9e-3, and the top token is the same at 97.29% of the prompt positions and 98.44% of the decoded ones.

The starting code on the B200, each kind once after a warm-up of its shape. The model held 54.7 GiB after the load.

| Kind | Batch | Prompt + new tokens | Prefill | Decode step | Peak memory |
| --- | --- | --- | --- | --- | --- |
| 1 | 1 | 512 + 64 | 0.04 s | 23.6 ms | 54.9 GiB |
| 2 | 1 | 4,096 + 32 | 0.23 s | 22.0 ms | 55.3 GiB |
| 3 | 1 | 32,768 + 16 | 2.31 s | 22.1 ms | 61.9 GiB |
| 4 | 8 | 2,048 + 32 | 0.86 s | 23.2 ms | 59.2 GiB |
| 5 | 8 | 4,096 + 16 | 1.77 s | 23.4 ms | 62.9 GiB |
| 6 | 32 | 1,024 + 32 | 1.71 s | 23.0 ms | 66.5 GiB |
| 7 | 64 | 256 + 32 | 0.85 s | 25.1 ms | 67.5 GiB |

A decode step takes 22 to 25 ms at every batch size.

The calibration run `20261202-100300-first` on the B200, the difference of the hidden states that leave layer 63 from the originals (mean and worst over the positions, the largest over the 14 cases):

| Candidate | Group | Mean | Worst |
| --- | --- | --- | --- |
| rerun, inference_mode, state_in_place, rope_table | harmless | 0 | 0 |
| prefill_halves | reorder | 0.0259 | 0.9734 |
| chunk_32 | reorder | 0.0294 | 0.9726 |
| rms_norm_builtin | reorder | 0.0298 | 1.2283 |
| torch_delta_rule | reorder | 0.0306 | 1.2419 |
| attention_by_hand | reorder | 0.0320 | 1.2434 |
| skip_layer_61 | harmful | 0.2989 | 1.2716 |
| conv_3 | harmful | 0.3466 | 2.9406 |
| window_2048 | harmful | 0.7627 | 3.0891 |

The 13 jobs each ran the starting code and one candidate, in separate processes on one GPU. Every harmless candidate gave 0, so the Triton kernels rounded the same in each process.

