# Qwen 3.8 27B

- `code/`: the starting code, a standalone PyTorch forward pass of the Qwen 3.8 language model over the released checkpoint, derived from `models/qwen3_5/modeling_qwen3_5.py` of transformers 5.25.0. Its license is `code/LICENSE` (Apache 2.0). On a GPU its linear-attention layers run the kernels that transformers takes from the Hub by default (`code/qwen/kernels.py`): FLA's Triton kernels, whose source is in `code/qwen/fla/` (MIT), and mamba-ssm's compiled causal convolution, which the image holds. On the CPU they run transformers' PyTorch code instead, which only the tests use. A campaign edits a copy of this folder, and this folder makes the original outputs, so do not edit it.
- `frozen/`: a copy of `code/qwen/`. It makes the input of a selection that starts after layer 0, and its head gives the top tokens of `targets/shared/top_token.py`. It sits outside `code/`, so a campaign cannot change it; `tests/test_qwen_adapter.py` pins its digest.
- `adapter.py`: the model's numbers for the shared adapter of language models, `targets/shared/llm.py`, which says what a case, its input and its output are, and the memory rule.
- `workload.py`: the tokens of the cases.
- `runtime.json`: the GPU, the Python packages and the weight files of a run, the packages of Ergo. Its last kernel-tool command downloads mamba-ssm's compiled library to `/opt/mamba-ssm/`, pinned by revision and sha256. The weights are pinned to the Hub commit `3756181`; the volume holds all 18 files (55.6 GB).
- `cases/practice.json`: one practice case for each kind of workload. The hidden cases are only in the store, at `targets/qwen/kinds/hidden.json`.
- `cases/text.txt` and `cases/tokens.npy`: the text that the requests are cut from (the text of the Ergo cases), and its token ids.
- `make_cases.py`: the kinds, and the command that writes both sets of cases.
- `agent_notes.md`: what the briefing tells the agent about this model.
- `calibration/`: the candidates of `sinter calibrate`.
- `gpu_check.py`: the check of the starting code against transformers on the real weights, and the time of each kind. `knowledge/models/qwen3.8-27b.md` has the facts and what the checks found.

The weights have the Apache 2.0 license. The Hub repository is not gated.

## The model that runs

A test runs all 64 layers on one GPU, from the token ids through the embeddings, and leaves out the final norm and the output head. The output is the hidden states that leave layer 63, in float32, at some positions of the case (`positions` in `targets/shared/llm.py`): every decoded position, the last prompt position of each request, and 256 other prompt positions over the requests, which a hash of the seed picks. That is 273 to 2,368 positions, 6 to 49 MB per case. The positions are chosen with the input, outside the timed call.

`--option layers=<first>-<last>` runs fewer layers, with the layers before them in `frozen/`; their time is left out. The memory rule counts 1.2 GB per selected layer at rest, the embeddings included. A selection that starts at layer 0 also gets the share of the embeddings of the layers that it leaves out.

The target has no single steps.

Triton compiles FLA's kernels, and times their configurations to pick one, at their first call in a process; the warm-up of a kind (its prefill and 2 decode steps) makes those calls before the timed output. Each arm keeps them in `~/.triton` of its own home folder.

`difference` is, for each position, |output − original| / |original| over the 5,120 values of the hidden state; `mean` is its average over the positions and `worst` its largest. An output of another shape, or with a value that is not finite, gets 1e9.

## The GPU

Two arms of a test share one B200 (178 GiB). Each holds 51.2 GB (47.7 GiB) of weights: the 64 layers (48.7 GB) and the embeddings (2.5 GB). The adapter stops an output whose peak is above 85 GiB, so two arms peak at 170 GiB at most, and each has 37 GiB above its weights for the cache and the activations. At rest, after the load or after an output, the model may hold 77 GB (1.2 GB per layer): the weights and 26 GB more, for a cache that an engine keeps between requests.

The largest cache of the kinds is that of kind 7: 64 requests, 9.7 GB of float32 states in the linear layers and 1.2 GB of keys and values. The largest prefill is 32,768 tokens (kinds 3 and 5).

## Calibration

`limits.json` holds the allowed difference on the B200, mean 0.017 and worst 0.113, from the calibration run `20261202-100300-first`: 13 candidates, each in a sandbox of its own with the starting code. The four harmless candidates gave 0. The smallest harmful candidate, one linear layer left out, gave a mean of 0.299 and a worst of 1.27. The cheat was rejected.

The five candidates that only reorder float operations are outside the limits, with a mean of 0.026 to 0.032 and a worst of 0.97 to 1.24. One of them, `torch_delta_rule`, is the path that transformers takes without the Hub kernels. Through 64 layers a reordering moves the median position by 2% and up to 3% of the positions by more than 10%. A left-out layer moves every position by more than 10%, with a median of 23%. So the mean tells a reordering from a harmful change, and the worst position does not. With these limits a change passes only when it keeps nearly every rounding of the starting code (issue #108).

## Kinds of workload

A kind is one batch size with one prompt length and one number of new tokens. Each kind has one practice case and one hidden case, which differ only in their seed, and each kind counts the same in a verdict.

The kinds cover:

- **Batch.** 1, 8, 32 and 64 requests. Decode at batch 1 reads all 51 GB of weights for one token; at batch 64 it also reads and writes 9.7 GB of states.
- **Prompt length.** 256 to 32,768 tokens. The attention layers grow with the context; the linear layers do not.
- **Prefill against decode.** The share of the time in each changes with the prompt length and the new tokens.

| Kind | Batch | Prompt tokens | New tokens | Why |
| --- | --- | --- | --- | --- |
| 1 | 1 | 512 | 64 | One short request with a long answer: each decode step reads all 51 GB of weights. |
| 2 | 1 | 4,096 | 32 | One request with a mid-size context. |
| 3 | 1 | 32,768 | 16 | One long context: the 16 attention layers attend to 32,768 tokens, while the 48 linear layers keep a state of fixed size. |
| 4 | 8 | 2,048 | 32 | Eight mid-size requests. |
| 5 | 8 | 4,096 | 16 | Eight long requests: a prefill of 32,768 tokens in 8 rows. |
| 6 | 32 | 1,024 | 32 | A batch of 32 requests with mid-size prompts. |
| 7 | 64 | 256 | 32 | The largest decode batch: the float32 states of the linear layers of 64 requests, 9.7 GB, are read and written at each step. |

`python -m targets.qwen.make_cases` draws the hidden cases of the kinds of `cases/practice.json` and uploads them, and `python -m targets.qwen.make_cases again` draws new seeds in place of those in the store; `--new-practice` draws new practice cases too; `python -m targets.qwen.make_cases table` prints this table.

Not in the set:

- Prompts above 32,768 tokens. The model takes 262,144, but a prefill of 32,768 tokens through 64 layers already takes seconds.
- Mixed prompt lengths in one batch, and padding: the entry points take rows of equal length.
- Sampling and speculative decoding with the MTP layer. The decode is teacher-forced, so that no output depends on a sampled token.

### The text

`cases/text.txt` is the text of the Ergo cases (27 documentation pages and 7 source files of transformers v5.25.0, Apache 2.0). `cases/tokens.npy` is that text tokenized once with the checkpoint's `tokenizer.json` at the pinned revision, without added special tokens: 165,900 ids. The text holds a few chat tokens, such as `<|im_start|>`, which the tokenizer reads as their special ids. `workload.py` checks the digest of the ids each time it reads them, and never tokenizes again. Request b of a case starts at a place in the ids that a hash of the case's seed and b picks, after `<|endoftext|>` (248044); its decode steps get the ids that follow its prompt.
