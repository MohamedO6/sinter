# inference-testing

Goal: become a frontier inference provider for open-weight LLMs. Start vLLM. Serve models that people want to use. Then measure the performance and make it better, step by step.

## Plan

1. Benchmark models on vLLM with `bench`. Each run uses one config and writes its results to S3.
2. Serve a frontier-size model on a node with 8 GPUs.
3. Optimize kernels with the auto-research harness (`bench search`). Make it good at writing and testing kernels first, because a kernel is a small change with a clear speed and correctness check.
4. Optimize the whole stack with the same harness: the quantization, the KV cache, the batching, the speculative decoding, and the kernels together. Measure the throughput and the latency after each change.

## Models

We aim to support, as of right now, Qwen 3.8 27B and GLM 5.3.

## Compute

- Modal ($500 in credits): use for runs on one GPU. Runs on 8 GPUs use all the credits in a short time.
- AWS (large pool of credits): use for all work with 8 GPUs.

## Benchmarks

Git keeps the run setups. S3 keeps the run outputs. DuckDB queries the results.

### Files

```
bench/
  cli.py          # bench run
  config.py       # load, merge, and hash the configs
  worker.py       # on the GPU host: vllm serve, vllm bench serve per level, then upload to S3
  modal_app.py    # starts the worker in a Modal Sandbox
  runtime.py      # /metrics counters and server log facts
  analysis.py     # load runs from S3, statistics per level, bench compare
  search.py       # bench search: proposers and the search loop
  promote.py      # bench promote: write a search's winner to the configs and open a PR
  traces.py       # bench traces: request logs to a custom-workload prompt file
  overlays.py     # kernel overlays: repo files that replace vLLM files for one server
  evals.py        # quality checks against the live server
  gsm8k_data.py   # fixed GSM8K subset for evals
configs/
  models/         # hf_repo, revision, vllm_args
  hardware/       # gpu, gpu_count
  workloads/      # dataset, input_len, output_len, num_prompts, concurrency, seed, ignore_eos, warmup_prompts
  experiments/    # model, hardware, workload, image, trials, overrides, tags, objective, evals
  searches/       # experiment, space, proposer, budget
tests/
```

The file name is the config name. An experiment refers to one model, one hardware file, and one workload by name. Put each value in the file that all its runs share.

### Configs

```yaml
# configs/models/qwen3.8-27b-fp8.yaml
hf_repo: Qwen/Qwen3.8-27B-FP8
revision: <commit sha>
vllm_args:
  max_model_len: 32768

# configs/hardware/h100x1.yaml
gpu: H100
gpu_count: 1
# usd_per_gpu_hour: <price>  # optional; for cost records, not part of spec_hash

# configs/workloads/random-1k-in-256-out.yaml
input_len: 1024
output_len: 256
num_prompts: 500
concurrency: [1, 8, 32, 128]
warmup_prompts: 10

# configs/experiments/qwen3.8-27b-baseline.yaml
model: qwen3.8-27b-fp8
hardware: h100x1
workload: random-1k-in-256-out
image: vllm/vllm-openai:v0.32.0
trials: 3
overrides:
  vllm_args:
    gpu_memory_utilization: 0.92
tags: [baseline]
objective:                 # optional; these are the defaults, except slo
  metric: output_throughput
  direction: maximize
  slo: {p99_ttft_ms: 500, p99_tpot_ms: 50}   # a level that misses one is infeasible
  max_cv: 0.05             # a level with a higher CV over its trials is noisy
  min_effect: 0.03         # a smaller delta is a tie
  quality_tolerance: 0.02  # an eval score drop larger than this, and significant, is a regression
evals:                     # optional quality checks after the benchmark; not part of spec_hash
  tasks: [gsm8k, needle, tools]
  chat_template_kwargs: {enable_thinking: false}
```

`evals` runs against the same server after the benchmark (in the first round of a pair):

- `gsm8k`: the first `limit` (200) problems of the GSM8K test split, scored by the final number.
- `needle`: `needle_items` (20) synthetic retrieval prompts of about `needle_tokens` (8000) tokens each. Each hides four access codes in filler text and asks for one. This catches long-context numerical bugs that short prompts miss.
- `tools`: 16 tool-calling prompts, scored by function name and arguments. It needs the `enable_auto_tool_choice` and `tool_call_parser` server flags; without them it is skipped.

Each `vllm_args` key is a `vllm serve` flag with underscores. `true` gives `--flag`, `false` gives `--no-flag`, `null` removes the flag, and a mapping becomes JSON.

A workload can replay real traffic instead of random prompts:

```yaml
# configs/workloads/<name>.yaml
dataset: custom
dataset_path: s3://<bucket>/traces/<name>.jsonl   # never overwrite a trace file that runs used
output_len: -1             # keep each request's output_tokens; a number sets them all
num_prompts: 500
concurrency: [8, 32, 64]
```

`bench traces <request-log.jsonl> <prompts.jsonl>` turns a request log into that file: one OpenAI-style chat or completion request per line, optionally as `{"request": ..., "response": ...}`. The output length comes from `usage.completion_tokens`, `output_tokens`, or `max_tokens`. A multi-turn chat becomes one prompt. Upload the file with `aws s3 cp`. The worker downloads it once per host and records its SHA-256 in the manifest as `dataset_sha256`. Each trial shuffles the file with its own seed and takes the first `num_prompts` rows, so a file that is not much larger than `num_prompts` repeats prompts across trials and levels, and the prefix cache inflates the results. Use a file with at least `num_prompts` × levels × trials rows, and check `prefix_cache_hit_rate` in `metrics.json`.

An experiment can replace files of the installed vLLM with files from this repo, for example a candidate Triton kernel:

```yaml
overlays:                  # site-packages target: source file, relative to the repo root
  vllm/model_executor/layers/layernorm.py: kernels/layernorm_fused.py
```

An overlay cannot target `vllm/benchmarks/`, the benchmark client that measures the run. The worker writes each overlay before it starts the server, and restores the original after the server stops, so each arm of a pair runs its own code. The target, and the SHA-256 of the source, are part of `spec_hash`. With overlays, the server runs with `VLLM_DISABLE_COMPILE_CACHE=1`, so it does not reuse compiled graphs from the `vllm-cache` volume. An overlay replaces Python files only; a CUDA kernel that needs a build needs a new image. Use `--set experiment.overlays=...` with `--paired`, or `experiment.overlays` in a search space, so the paired compare and the evals gate each kernel end to end.

Add `profile: {concurrency: 8, num_prompts: 32}` to an experiment to capture a torch profiler trace. After the measured trials, the worker starts the server again with `--profiler-config` and runs one short `vllm bench serve --profile` at that level. The traces go to `profile/` in the run outputs. Open them in Perfetto or TensorBoard to find the kernels that take the most time. A failed profile is recorded as `profile_error` and does not fail the run.

### Run

```
bench run configs/experiments/<name>.yaml --dry-run
bench run configs/experiments/<name>.yaml --set vllm_args.max_num_seqs=256 --tag max-num-seqs
```

- The merge order is: model `vllm_args`, then experiment `overrides`, then `--set`. `--set` can change any resolved value, for example `workload.concurrency=[1,64]`.
- `--set experiment.<field>=<value>` changes the experiment before it resolves, for example `experiment.model=<model file>` or `experiment.workload=<workload file>`.
- `--dry-run` prints the resolved config, the `vllm serve` command, and one `vllm bench serve` command per concurrency level. It runs nothing.
- One run starts one vLLM server. `vllm bench serve` runs each concurrency level `trials` times on that server.
- At each concurrency level, `warmup_prompts` requests warm the server first. Each warmup and each trial uses its own seed (`seed + 1000 * level + trial + 1`; the warmup uses `seed + 1000 * level`), so no measured prompt is already in the prefix cache.
- To compare values of a vLLM arg, run `bench run --set` one time for each value. Do not add an experiment file for each value.
- `--parent <run_id>` and `--hypothesis "..."` record which run this one changes and why. `bench compare --record` writes the verdict to the candidate's `outcome.json`.
- `--paired` also runs the experiment without `--set` as a baseline on the same host. The arms alternate in rounds (AB, BA, AB, ...), one trial per arm per round, and each arm starts its own server each round. Timings from different hosts do not compare, so use `--paired` for any A/B decision. The run IDs end in `-base` and `-cand`, and both manifests have the same `pair_id`. If one arm fails, the pair stops after that round, because it can no longer be compared.

### Search

```yaml
# configs/searches/qwen3.8-27b-batching.yaml
experiment: qwen3.8-27b-baseline
space:                             # --set keys and their allowed values
  vllm_args.max_num_seqs: [64, 128, 256]
  vllm_args.max_num_batched_tokens: [4096, 8192, 16384]
proposer: random                   # random, tpe, or llm
budget_gpu_hours: 8
max_candidates: 20
holdout_workloads: [random-4k-in-512-out]   # optional
confirm: true                      # re-run a win with unseen prompts (default)
```

```
bench search configs/searches/<name>.yaml --dry-run
bench search configs/searches/<name>.yaml
```

- The incumbent starts as the experiment with no changes. Each candidate is a point in `space`. It runs `--paired` against the incumbent on one host, and `bench compare` decides. A `win` is then re-run with unseen prompts (`workload.seed` set to `holdout_seed`) and on each holdout workload. It becomes the new incumbent only if it wins again on the unseen prompts, and does not lose (`win` or `tie`) on each holdout workload. A noise win rarely wins twice, and a change that only fits the tuning workload is not kept. The confirmation and holdout runs have `holdout` in their manifests and are not lineage children of the incumbent. Any other verdict leaves the incumbent as it is.
- The search stops after `max_candidates` candidates, when the GPU-hours of its runs reach `budget_gpu_hours`, or when the proposer has no new points.
- `random` samples points it has not tried. `tpe` uses Optuna's TPE sampler. Its score for a candidate is the candidate's goodput (best feasible level) relative to the experiment, through the chain of accepted incumbents. A failed or infeasible candidate is a failed trial.
- `llm` asks Claude (`llm_model`, default `claude-opus-5-5`) for one change at a time: one key of `space` set to one of its values, with a one-sentence hypothesis. It reads the `serving-tuning-lessons` skill (`.agents/skills/serving-tuning-lessons/SKILL.md`). It needs Anthropic credentials (`ANTHROPIC_API_KEY` or an `ant auth login` profile). The search records its calls, tokens, and dollars in `summary.json`.
- The proposer only chooses a point in `space`. It cannot change the workloads, the evaluator, the baseline, or the code, and each verdict is recomputed by `bench compare` from the raw run files. The LLM sees each tried point with its verdict and score, but not the rejection reasons.
- `screen` (optional, with `random` or `tpe`) ranks candidates with an external predictor before they use GPUs: `screen: {command: [python3, my_predictor.py], pool: 20, keep: 5}`. The command reads `{"candidates": [{"point", "config"}]}` (each `config` is the resolved run config) as JSON on stdin and prints one predicted score per candidate, higher is better, or `null` for unknown. Each round runs the best `keep` of `pool` drawn points, plus the unknown ones. `summary.json` lists every prediction. Use a predictor only as a filter: its accuracy for vLLM on H100 is not known until you check it against paired runs.
- Each candidate's runs have the tags `search` and the search name, its `search_id`, and an `outcome.json`. The search writes `s3://$BENCH_S3_BUCKET/searches/<search_id>/ledger.json` (one entry per candidate) and `summary.json` (the incumbent and the GPU-hours) after each candidate.

`bench promote <search_id>` writes the incumbent of a finished search to the configs and opens a PR. It makes a branch `promote/<search_id>` from `origin/main`, writes the `vllm_args.*` keys to the model file and the `experiment.*` keys to the experiment file (comments stay), and adds the measured rejections to the dead ends of the `serving-tuning-lessons` skill: losses, regressions, wins that did not hold, and OOM or startup failures. Noisy, tied, and transiently failed candidates are not dead ends. The PR body has one row per accepted change: the change, its hypothesis, the delta and 95% interval per level, the holdout verdicts, the eval scores, and the run IDs. It lists any key that it cannot write, and any other experiment whose `spec_hash` the edit changes (for example one that shares the model file). If the edited experiment no longer resolves to the `spec_hash` of the tested incumbent, for example because an experiment `overrides` value shadows the promoted value, it undoes the branch and stops. `--dry-run` prints the PR body and changes nothing. The working tree must be clean.

### Run outputs

The run ID is `<UTC time>-<model>-<hardware>-<spec_hash[:6]>`. `spec_hash` is a hash of the resolved config, without `trials`.

```
s3://$BENCH_S3_BUCKET/runs/<run_id>/
  manifest.json                    # config, overrides, tags, spec_hash, git commit, status, error, duration,
                                   # vLLM/torch/CUDA versions, host and Modal IDs, GPUs (UUID, clocks,
                                   # power limit, ECC), whether the GPU clocks were locked, and `runtime`:
                                   # attention backend, quantization, KV cache size, and CUDA graph
                                   # capture, read from server.log; `cost`: the time the run held the GPUs,
                                   # GPU-hours, and dollars when the hardware file has a price
  server.log                       # vllm serve output
  bench.log                        # vllm bench serve commands and output
  results/c<concurrency>/run=<n>.json   # vllm bench serve result, with the run labels
  results/c<concurrency>/metrics.json  # /metrics deltas over the level's trials: prefix-cache hit rate,
                                       # preemptions, speculative-decoding acceptance per position
  evals/<task>.json                # eval score, item count, and the first failures
  profile/                         # torch profiler traces, when the experiment has `profile`
  outcome.json                     # the verdict against a baseline, written by bench compare --record or a search
```

The worker records failed runs too, with `status: failed`, the error, and `failure.kind`: `oom`, `startup_timeout`, `startup_failure`, `bench_failure`, or `unknown`. A search treats a failed config as infeasible.

### Results

Install the DuckDB CLI with `brew install duckdb`. Then give DuckDB your AWS credentials:

```sql
CREATE SECRET (TYPE s3, PROVIDER credential_chain);
```

Throughput and latency for one model:

```sql
SELECT run_id, max_concurrency, output_throughput, median_ttft_ms, median_tpot_ms
FROM read_json_auto('s3://<bucket>/runs/*/results/*/run=*.json', union_by_name = true)
WHERE model = 'qwen3.8-27b-fp8'
ORDER BY output_throughput DESC;
```

Mean and spread over the trials of one run:

```sql
SELECT run_id, max_concurrency, avg(output_throughput) AS tok_s, stddev(output_throughput) AS tok_s_std
FROM read_json_auto('s3://<bucket>/runs/*/results/*/run=*.json', union_by_name = true)
GROUP BY ALL
ORDER BY run_id, max_concurrency;
```

Failed runs:

```sql
SELECT run_id, failure.kind, failure.detail FROM read_json_auto('s3://<bucket>/runs/*/manifest.json', union_by_name = true) WHERE status = 'failed';
```

What actually ran, and the prefix-cache hit rate per level:

```sql
SELECT m.run_id, m.runtime.attention_backend, m.runtime.quantization, m.runtime.cuda_graphs_captured,
       x.prefix_cache_hit_rate, x.num_preemptions
FROM read_json_auto('s3://<bucket>/runs/*/manifest.json', union_by_name = true) m
JOIN read_json_auto('s3://<bucket>/runs/*/results/*/metrics.json', filename = true, union_by_name = true) x
  ON x.filename LIKE '%/' || m.run_id || '/%';
```

`bench report <run_id>` prints the mean and the CV of the objective metric at each level, flags noisy levels and SLO misses, and gives the best feasible level: the run's goodput score. Add `--local DIR` to read a local copy of the bucket.

`bench compare <baseline> <candidate>` compares two runs of the same workload and hardware at each concurrency level. It prints the means, the relative delta, its 95% confidence interval (Welch), and a verdict per level:

- `win` or `loss`: the delta is at least `min_effect`, and its interval excludes zero.
- `tie`: anything smaller.
- `noisy`: either run has a CV above `max_cv` at that level, or fewer than 2 trials. A noisy level gets no win, loss, or SLO verdict.
- `slo_miss`, `slo_met`, `infeasible`: the candidate misses an SLO that the baseline met, meets SLOs that the baseline missed, or both miss.

The overall verdict is `quality_regression` if an eval score dropped by more than `quality_tolerance` and the drop is significant (one-sided 95%), or if the baseline has a score that the candidate lacks. Else it is `acceptance_regression` if both runs use speculative decoding and the candidate's acceptance at any draft position is more than `acceptance_tolerance` (0.02) below the baseline's, so a worse drafter rolls back to the incumbent. Else it is `loss` if any level loses or misses an SLO, else `noisy` if any level is noisy, else `win` if any level wins, else `tie`. The comparison uses the candidate's objective. Add `--json` for machine-readable output.

The throughput-latency trade-off across concurrency levels, with each level's SLO check:

```sql
SELECT run_id, max_concurrency, avg(output_throughput) AS tok_s, avg(p99_ttft_ms) AS p99_ttft, avg(p99_tpot_ms) AS p99_tpot,
       avg(p99_ttft_ms) <= 500 AND avg(p99_tpot_ms) <= 50 AS meets_slo
FROM read_json_auto('s3://<bucket>/runs/*/results/*/run=*.json', union_by_name = true)
WHERE model = 'qwen3.8-27b-fp8'
GROUP BY ALL
ORDER BY run_id, max_concurrency;
```

Eval scores per run:

```sql
SELECT regexp_extract(filename, 'runs/([^/]+)/', 1) AS run_id, task, score, n, skipped
FROM read_json_auto('s3://<bucket>/runs/*/evals/*.json', filename = true, union_by_name = true)
ORDER BY run_id, task;
```

The lineage of a run, from the root, with each verdict. (`read_json_auto` fails until at least one `outcome.json` exists.)

```sql
WITH RECURSIVE
  m AS (SELECT run_id, parent_run_id, hypothesis FROM read_json_auto('s3://<bucket>/runs/*/manifest.json', union_by_name = true)),
  o AS (SELECT run_id, verdict FROM read_json_auto('s3://<bucket>/runs/*/outcome.json', union_by_name = true)),
  lineage AS (
    SELECT run_id, parent_run_id, hypothesis, 0 AS depth FROM m WHERE run_id = '<run_id>'
    UNION ALL
    SELECT m.run_id, m.parent_run_id, m.hypothesis, depth + 1 FROM m JOIN lineage l ON m.run_id = l.parent_run_id
  )
SELECT lineage.*, o.verdict FROM lineage LEFT JOIN o USING (run_id) ORDER BY depth DESC;
```

GPU-hours and dollars per tag:

```sql
SELECT tag, count(*) AS runs, sum(cost.gpu_hours) AS gpu_hours, sum(cost.usd) AS usd
FROM (SELECT unnest(tags) AS tag, cost FROM read_json_auto('s3://<bucket>/runs/*/manifest.json', union_by_name = true))
GROUP BY tag ORDER BY gpu_hours DESC;
```

To read only the runs of one month, use the run ID prefix: `runs/202610*/...`.

### One-time setup

1. Install the dependencies: `uv sync`.
2. Log in to Modal: `modal setup`.
3. Create the bucket: `aws s3 mb s3://<bucket>`.
4. Create the Modal secret for Hugging Face: `modal secret create inference-testing-hf HF_TOKEN=<token>`.
5. Create the Modal secret for S3: `modal secret create inference-testing-aws AWS_ACCESS_KEY_ID=<id> AWS_SECRET_ACCESS_KEY=<key> AWS_DEFAULT_REGION=<region>`.
6. Set the bucket for `bench`: `export BENCH_S3_BUCKET=<bucket>`.

The Modal volumes `hf-cache` and `vllm-cache` keep the weights and the compile cache between runs. `bench` creates them on the first run.

### Smoke test

Do this test with a very small model on a low-cost GPU before the first large run.

1. Write four configs: a small model such as `Qwen/Qwen3-0.6B`, hardware with `gpu: L4`, a short workload, and an experiment.
2. Run `uv run bench run <experiment> --dry-run`. Examine the commands.
3. Run `uv run bench run <experiment>`.
4. Make sure that `manifest.json` in S3 has `status: succeeded`, and that the `results/` files exist.
5. Run the test again. Make sure that the server starts faster, because the weights are in `hf-cache`.

## Where things live

- Bugs and future features: GitHub issues.
- Run results: S3.
- Notes and specs: Notion.
