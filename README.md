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

- Modal ($500 in credits): use only for the small model. Sessions with 8 GPUs use all the credits in a short time.
- AWS (large pool of credits): use for all work with 8 GPUs.

## Benchmarks

Git keeps the run setups. S3 keeps the run outputs. DuckDB queries the results.

### Files

```
bench/
  cli.py          # bench run
  config.py       # load, merge, and hash the configs
  worker.py       # on the GPU host: vllm bench sweep serve, then upload to S3
  modal_app.py    # starts the worker in a Modal Sandbox
configs/
  models/         # hf_repo, revision, vllm_args
  hardware/       # gpu, gpu_count
  workloads/      # dataset, input_len, output_len, num_prompts, concurrency, seed, ignore_eos, warmup_prompts
  experiments/    # model, hardware, workload, image, repeats, overrides, tags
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
repeats: 3
overrides:
  vllm_args:
    gpu_memory_utilization: 0.92
tags: [baseline]
```

Each `vllm_args` key is a `vllm serve` flag with underscores. `true` gives `--flag`, `false` gives `--no-flag`, `null` removes the flag, and a mapping becomes JSON.

### Run

```
bench run configs/experiments/<name>.yaml --dry-run
bench run configs/experiments/<name>.yaml --set vllm_args.max_num_seqs=256 --tag max-num-seqs
```

- The merge order is: model `vllm_args`, then experiment `overrides`, then `--set`. `--set` can change any resolved value, for example `workload.concurrency=[1,64]`.
- `--dry-run` prints the resolved config and the vLLM commands. It runs nothing.
- One run starts one vLLM server. `vllm bench serve` runs each concurrency level `repeats` times on that server.
- To compare values of a vLLM arg, run `bench run --set` one time for each value. Do not add an experiment file for each value.

### Run outputs

The run ID is `<UTC time>-<model>-<hardware>-<spec_hash[:6]>`. `spec_hash` is a hash of the resolved config, without `repeats`.

```
s3://$BENCH_S3_BUCKET/runs/<run_id>/
  manifest.json                    # config, overrides, tags, spec_hash, git commit, status, error,
                                   # vLLM/torch/CUDA versions, GPUs, duration
  bench_params.json
  sweep.log                        # vLLM server and benchmark output
  results/<concurrency>/run=<n>.json   # vllm bench serve result, with the run labels
```

The worker records failed runs too, with `status: failed` and the error.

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

Mean and spread over the repeats of one run:

```sql
SELECT run_id, max_concurrency, avg(output_throughput) AS tok_s, stddev(output_throughput) AS tok_s_std
FROM read_json_auto('s3://<bucket>/runs/*/results/*/run=*.json', union_by_name = true)
GROUP BY ALL
ORDER BY run_id, max_concurrency;
```

Failed runs:

```sql
SELECT run_id, error FROM read_json_auto('s3://<bucket>/runs/*/manifest.json') WHERE status = 'failed';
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

## Next step

1. Do the one-time setup.
2. Do the smoke test.
3. Write the configs for Qwen3.8-27B-FP8 and run the baseline.
