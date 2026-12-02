# This model

- Qwen 3.8 27B, a dense language model of 27B parameters (the language model of a vision-language model; only text
  runs here), in bfloat16. 64 layers: layers 3, 7, ..., 63 use gated softmax attention over all earlier tokens, with
  24 query and 4 key-value heads of 256 and rotary embeddings on the first 64 dimensions of each head. The other 48
  use a gated delta rule (Gated DeltaNet): a causal convolution over the last 4 tokens, then a float32 state of
  48 × 128 × 128 per request that each token decays and updates. The FFN is SiLU-gated, 17,408 wide.
- On a GPU the linear layers run the kernels that transformers takes from the Hub by default: FLA's Triton kernels,
  whose source is in `qwen/fla/`, and mamba-ssm's compiled causal convolution, loaded from `/opt/mamba-ssm/`
  (`qwen/kernels.py`). The PyTorch code next to them in `qwen/layers.py` runs only on the CPU, for tests.
- A test runs all 64 layers on one GPU, from the token ids through the embeddings. The output head does not run.
- A case is a batch of requests served as an engine serves them: a prefill of each prompt, then `new_tokens` decode
  steps of one token per request, with the cache. The kinds have batches of 1 to 64 and prompts of 256 to 32,768
  tokens, and each counts the same: the batched cases are part of the measured workload, not only the single stream.
- The decode is teacher-forced: each step gets the next token of the text, not a sampled one.
- The output is the hidden states that leave layer 63, before the final norm, in float32, at every decoded position
  and at a sample of prompt positions that depends on the case.
- The harness calls `qwen.Model.load(folder, layers=list(range(64)), devices=[device], embeddings=True, head=False)`
  once, then `model.new_cache(batch, capacity)`, `model.prefill(tokens, cache)` and `model.decode(tokens, cache)` for
  each case, with token ids [batch, tokens] and [batch]. Keep these entry points and their arguments. Everything
  behind them is yours to change.
- Memory rule: after the load and after each output, the model may hold at most 77 GB of GPU memory at rest (1.2 GB
  per layer); the weights are 51.2 GB. The peak of one output may be at most 85 GiB, so that two arms fit on one
  B200. A breach stops the output with an error.
- The short warm-up of a kind is its prefill and 2 decode steps.
- The reference keeps the state of the linear layers in float32. Serving engines offer it in bfloat16, as a trade of
  accuracy that the SGLang cookbook says to validate.
