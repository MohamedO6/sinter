---
name: serving-tuning-lessons
description: Lessons and dead ends for tuning vLLM serving configs in this repo. Read before you propose a config change by hand or in a search. The LLM proposer of `bench search` reads this file.
---

# Serving tuning lessons

Change this file only through a reviewed PR. Each lesson says what was found and where.

## Where the gains are

- Batching flags alone give little on vLLM. AutoTuneBench (arXiv 2609.18123) measured about 1.01x from engine-flag tuning on vLLM, and 1.26-1.28x on SGLang.
- The large gains come from discrete choices: quantization (a 4-bit checkpoint was 3.9x faster than FP8 in one study), TP vs. replicas (TP2 beat one tuned GPU by 71% for a 32B model), speculative decoding, and disaggregated prefill and decode.
- Random search often ties a more complex search on serving flags. A better search space helps more than a better optimizer: the best config in one study was outside the default space.

## Model facts

- `qwen3.8-27b-fp8` on one H100: `max_num_seqs` above 256 does not fit, because each sequence needs one Mamba cache block.
- NVFP4 needs Blackwell. On H100, use FP8 weights and the FP8 KV cache.
- Adaptive Verification (`speculative_config.enable_adaptive_verification: true` with `draft_sample_method: probabilistic`) is in vLLM v0.32.0. It cannot be used with `use_local_argmax_reduction`. Its gain is smaller with MTP and EAGLE drafters than with DSpark or DFlash.

## Measurement

- Timings do not compare across hosts. Decide only from paired runs (`bench run --paired`, or a search).
- A win at one concurrency level can be a loss at another. Check every level, and the SLOs.
- The prefix cache can inflate throughput when prompts repeat. `bench` uses a fresh seed per trial; keep it that way.
- A faster config that breaks the model is a loss. Quantization and kernel changes need the evals.

## Dead ends

- None recorded yet. Add each change that lost or failed, with its run IDs, so it is not tried again.
