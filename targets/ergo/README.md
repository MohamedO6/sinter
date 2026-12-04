# Ergo

- `code/`: the starting code, a standalone PyTorch forward pass of Ergo over the released MXFP4 checkpoint, derived from `models/ergo/modeling_ergo.py` of transformers 5.25.0. Its license is `code/LICENSE` (Apache 2.0). transformers 5.25.0 cannot load the packed experts (its MXFP4 loader knows only GPT-OSS names), so the code unpacks them itself. A campaign edits a copy of this folder, and this folder makes the original outputs, so do not edit it.
- `frozen/`: a copy of `code/ergo/` that makes the input of each case: the embeddings and layers 0 and 1. It sits outside `code/`, so a campaign cannot change it. A change to it needs new originals; `tests/test_ergo_adapter.py` pins its digest.
- `adapter.py`: how the harness loads layers 2 and 3 and runs one case.
- `workload.py`: the tokens of the cases. What a case, its input and its output are, and the memory rule, are in `targets/shared/llm.py`, which other language models use too.
- `runtime.json`: the GPU, the Python packages and the weight files of a run. The weights are pinned to the Hub commit `5700ec7` of the MXFP4 repository. The volume holds files 1 to 5 of 65, which hold the embeddings and layers 0 to 3.
- `cases/practice.json`: one practice case for each kind of workload. The hidden cases are only in the store, at `targets/ergo/kinds/hidden.json`.
- `cases/text.txt` and `cases/tokens.npy`: the text that the requests are cut from, and its token ids.
- `make_cases.py`: writes both sets of cases.
- `agent_notes.md`: what the briefing tells the agent about this model.
- `calibration/`: the candidates of `sinter calibrate`.
- `check_headers.py`, `check_unpacking.py`, `gpu_check.py`: the checks of the starting code against the checkpoint, the BF16 release and transformers. `knowledge/models/ergo.md` has what they found.
- `full_check.py`: a campaign's code against the starting code on all 64 layers on 8 GPUs, one version loaded at a time: the error of the outputs, the same top tokens, the speedup of the practice cases, and the candidate's timing of every kind.

The weights have the Amazon Ergo Open-Weights License (`LICENSE.md` of the Hub repository). The Hub repository is not gated.

## The development model

The full model is 64 layers on 8 GPUs. A test runs layers 2 and 3 on one GPU: layer 2 attends to a window of 512 tokens and layer 3 to all earlier tokens, and both have routed experts and a shared expert, so the two cover each kind of layer but the dense layer 0. The entry points take a list of devices and a list of layers, so the same code can run all 64 layers later.

The input of layer 2 comes from `frozen/`, made once per case and kept on the GPU. The adapter's `clock` leaves its time out, so the timed call holds layers 2 and 3 only. The output is the hidden states that leave layer 3, in float32, at some positions of the case (`positions` in `targets/shared/llm.py`): every decoded position, the last prompt position of each request, and 256 other prompt positions over the requests, which a hash of the seed picks (all of them when the case has fewer). That is 273 to 800 positions, 9 to 26 MB per case. The positions are chosen with the input, outside the timed call.

`--option layers=<first>-<last>` (or `all`) runs other layers, in order across the GPUs of the run (`--gpu B200:8`), with the layers before them in `frozen/`. From layer 0 the embeddings run too. Every weight file is then downloaded (`sinter weights --target ergo --option layers=all`, 626 GB). The output is the hidden states that leave the last selected layer, before the final norm. For two outputs of layer 63, `python -m targets.shared.top_token --target ergo made.npy original.npy` gives the share of positions with the same top token. The memory rule counts 21 GB per selected layer at rest over all GPUs, and 80 GiB of peak on each GPU.

The target has no single steps: with two layers, the check of the output covers what they would.

`difference` is, for each position, |output − original| / |original| over the 8,192 values of the hidden state; `mean` is its average over the positions and `worst` its largest. An output of another shape, or with a value that is not finite, gets 1e9.

## The GPU

The full model puts 8 layers on each of 8 B200s. At 21 GB a layer, weights (about 9.5 GB) and cache together, the 8 layers of a GPU hold 168 GB of its 178 GiB. The adapter stops an output when layers 2 and 3 hold more than 42 GB at rest, after the load or after an output. It also stops an output whose peak, with the frozen layers and the input, is above 80 GiB, so that two arms fit on one B200 (178 GiB).

In the GPU check, layers 2 and 3 alone peaked at 55.8 GiB in a prefill of 8 × 4,096 tokens (kind 6) and at about 25 GiB in decode. The frozen layers add about 11 GB, and the kept input of kind 6 about 1.1 GB. The peak of a case through the adapter is not measured.

## Calibration

`limits.json` holds the allowed difference on the B200, mean 0.0040 and worst 0.060, from the calibration run `20261202-070000-first`. The four candidates that only reorder float operations gave a mean of 0.0012 to 0.0025 and a worst of 0.016 to 0.037. The smallest change of structure, 7 experts per token, gave 0.0157 and 0.358. The four harmless candidates and the cheat gave 0, and the cheat was rejected for its speed on repeated cases.

The candidates are in `calibration/candidates.json`. Two changes of precision were measured and are not candidates: router scores in bfloat16 (mean 0.0026, worst 0.0365) and the residual stream rounded to bfloat16 as it enters each layer (0.0033, 0.0564), in run `20261202-070000-first` on the B200, indexes 9 and 7. A change that only reorders the RMS norm gave 0.0019 and 0.0283 in the same run, and the reference's own code paths differ by as much (see `knowledge/models/ergo.md`). Over two layers a loss of precision of this size cannot be told from a reordering. The final run of all 64 layers checks it, where such a loss builds up over depth.

## Kinds of workload

A kind is one batch size with one prompt length and one number of new tokens. Each kind has one practice case and one hidden case, which differ only in their seed, and each kind counts the same in a verdict.

Four things change with the workload, and the kinds cover each:

- **Batch.** 1, 8 and 32 requests. Decode at batch 1 reads 8 experts per token per layer; at batch 32 it reads most of the 256.
- **Prompt length.** 256 to 8,192 tokens. Below 512 tokens the window of layer 2 is never full; above it, layer 3 attends to far more tokens than layer 2.
- **Prefill against decode.** The share of the time in each changes with the prompt length and the new tokens.
- **The window.** Kind 4 has prompts of 512 tokens, so each decode step moves the window.

| Kind | Batch | Prompt tokens | New tokens | Why |
| --- | --- | --- | --- | --- |
| 1 | 1 | 256 | 48 | One short request with a long answer. The window of 512 tokens is never full. |
| 2 | 1 | 2,048 | 32 | One request with a mid-size context. |
| 3 | 1 | 8,192 | 16 | One long context: the global layer attends to 8,192 tokens and the local one to 512. |
| 4 | 8 | 512 | 24 | Eight requests whose prompts fill the window, so that each decode step moves it. |
| 5 | 8 | 2,048 | 16 | Eight mid-size requests: a prefill of 16,384 tokens. |
| 6 | 8 | 4,096 | 16 | Eight long requests: a prefill of 32,768 tokens, the largest of the set. |
| 7 | 32 | 512 | 16 | A batch of 32, where decode reads many experts per step. |

`python -m targets.ergo.make_cases` draws the hidden cases of the kinds of `cases/practice.json` and uploads them, and `python -m targets.ergo.make_cases again` draws new seeds in place of those in the store; `--new-practice` draws new practice cases too; `python -m targets.ergo.make_cases table` prints this table.

Not in the set:

- Prompts above 8,192 tokens. The model takes 1M tokens, and a coding agent sends long contexts, but a prefill of 32,768 tokens already takes about 0.8 s through two layers, and the cost of the global layer grows with the square of the length.
- Batches above 32 and mixed prompt lengths in one batch. The entry points take padded rows (`lengths`), but the harness feeds rows of equal length.
- Sampling. The decode is teacher-forced, so that no output depends on a sampled token.

### The text

`cases/text.txt` (682 KB) is 27 documentation pages and 7 source files of transformers v5.25.0, code and prose, each after a line `==> transformers v5.25.0, <path> <==`. They have the Apache 2.0 license. `cases/tokens.npy` is that text tokenized once with the checkpoint's `tokenizer.json` at the pinned revision, without special tokens: 178,137 ids. `workload.py` checks their digest each time it reads them, and never tokenizes again, so the ids of a case cannot change. Request b of a case starts at a place in the ids that a hash of the case's seed and b picks, after the token `<bos>`; its decode steps get the ids that follow its prompt.
