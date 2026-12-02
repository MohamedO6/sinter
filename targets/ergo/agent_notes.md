# This model

- Amazon Ergo, a language model: 1.1T parameters, a mixture of experts with 55B active parameters, 64 layers,
  weights in MXFP4. Layer 0 is dense. Each other layer has 256 routed experts, 8 per token, and a shared expert.
  Every 4th layer (3, 7, ...) attends to all earlier tokens; the others attend to the last 512 tokens.
- A test runs layers 2 and 3 only, on one GPU. Layer 2 attends to a 512-token window and layer 3 to all tokens, so
  the two stand for all 64 layers. The same code will later run all 64 layers on 8 GPUs, through the same entry
  points, with consecutive layers placed in order across the GPUs.
- A case is a batch of requests served as an engine serves them: a prefill of each prompt, then `new_tokens` decode
  steps of one token per request, with the cache. The kinds have batches of 1, 8 and 32, and each counts the same:
  the batched cases are part of the measured workload, not only the single stream.
- The input of layer 2 comes from the embeddings and layers 0 and 1, with a frozen copy of the starting code that is
  outside your folder. It is made once per case before the timed call, and its time is not counted. The decode is
  teacher-forced: each step gets the hidden state of the next token of the text.
- The output is the hidden states that leave layer 3, in float32, at every decoded position and at a sample of
  prompt positions that depends on the case.
- The harness calls `ergo.Model.load(folder, layers=[2, 3], devices=[device], embeddings=False, head=False)` once,
  then `model.new_cache(batch, capacity)`, `model.prefill(hidden, cache)` and `model.decode(hidden, cache)` for each
  case. Keep these entry points and their arguments. Everything behind them is yours to change.
- Memory rule: after the load and after each output, layers 2 and 3 may hold at most 42 GB of GPU memory (21 GB per
  layer), as each layer of the full model may hold on 8 GPUs with its share of the cache. The peak of one output,
  with the frozen layers and the input, may be at most 80 GiB, so that two arms fit on one B200. A breach stops the
  output with an error.
- The final check runs all 64 layers and compares the scores of the next token with those of the starting code, so a
  loss of precision that is small in two layers and builds up over depth fails there.
- The short warm-up of a kind is its prefill and 2 decode steps.
- The SGLang cookbook gives 292 tokens per second for one stream on 8 B200s, the full model in MXFP4. The starting
  code decodes 8.6 tokens per second through layers 2 and 3 alone at batch 1 on one B200.
