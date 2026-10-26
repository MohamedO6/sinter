# inference-testing

Goal: become a frontier inference provider for open-weight LLMs. Start vLLM. Serve models that people want to use. Then measure the performance and make it better, step by step.

## Plan

1. Start vLLM on Modal with a small model. Serve it through an OpenAI-compatible endpoint.
2. Serve a frontier-size model on a node with 8 GPUs.
3. Optimize. Measure the throughput, the latency, and the cost for each token. Then change the quantization, the KV cache, the batching, the speculative decoding, and the kernels. Measure again after each change.

## Models

### Small model: `Qwen/Qwen3.8-27B-FP8`

- A dense model with 27B parameters. The license is Apache 2.0.
- Qwen gives official FP8 weights and official vLLM support.
- The model uses linear attention on 48 of the 64 layers. This makes it a good target for optimization work.
- Hardware: one H100 on Modal.

### Optional middle step: `openai/gpt-oss-120b`

- A MoE model that fits on one H100.
- Use it to learn the expert-parallel and quantization flags of vLLM. This costs much less than a node with 8 GPUs.
- Hardware: one H100 on Modal.

### Large model: `zai-org/GLM-5.3`

- A MoE model with about 750B total parameters and about 40B active parameters.
- It is the open model with the highest rank that fits on one node. The FP8 weights use about 744 GB.
- vLLM has parsers for GLM-5.x tool calls and reasoning.
- The license is a custom license, not MIT.
- Hardware: 8 H200 or 8 B200 on AWS. Use `p5e.48xlarge` or `p6-b200.48xlarge`.

### Alternative for the large model: DeepSeek V4.1 Flash

- 552B total parameters, 8B active for prefill, 16B active for decode. The license is MIT.
- The KV cache is much smaller than for GLM-5.3.
- vLLM support is not confirmed. Examine this again before the large-model step.

## Compute

- Modal ($500 in credits): use only for the small model. One H100 costs about $4 for each hour. This gives more than 100 GPU-hours. A session with 8 H200 costs about $36 for each hour. A few debug sessions at this rate use all the credits.
- AWS (large pool of credits): use for all work with 8 GPUs.

## Next step

1. Install the Modal CLI.
2. Write a `modal serve` app for Qwen3.8-27B-FP8.
3. Send one OpenAI-compatible request to the endpoint. Make sure that the reply is correct.
4. Run a first throughput benchmark. Keep the result as the baseline.
