from bench import runtime

METRICS = """# HELP vllm:prefix_cache_hits Prefix cache hits.
vllm:prefix_cache_hits_total{engine="0",model_name="m"} 30.0
vllm:prefix_cache_queries_total{engine="0",model_name="m"} 100.0
vllm:spec_decode_num_drafts_total{engine="0"} 10.0
vllm:spec_decode_num_accepted_tokens_total{engine="0"} 15.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="0"} 8.0
vllm:spec_decode_num_accepted_tokens_per_pos_total{engine="0",position="1"} 7.0
vllm:kv_cache_usage_perc{engine="0"} 0.5
vllm:time_to_first_token_seconds_bucket{le="0.1"} 3.0
"""


def test_parse_metrics_sums_labels_and_splits_positions():
    m = runtime.parse_metrics(METRICS)
    assert m["prefix_cache_hits"] == 30.0
    assert m["spec_decode_accepted_pos_1"] == 7.0
    assert m["kv_cache_usage_perc"] == 0.5
    assert not any(k.startswith("time_to_first") for k in m)


def test_level_metrics_gives_deltas_and_rates():
    after = runtime.parse_metrics(METRICS)
    before = {"prefix_cache_hits": 10.0, "prefix_cache_queries": 50.0, "kv_cache_usage_perc": 0.1}
    m = runtime.derive(runtime.delta(before, after))
    assert m["prefix_cache_hit_rate"] == 20.0 / 50.0
    assert m["kv_cache_usage_perc"] == 0.5
    assert m["spec_decode_acceptance_per_pos"] == [0.8, 0.7]
    assert m["spec_decode_acceptance_length"] == 2.5


def test_parse_server_log():
    log = (
        "INFO Using FLASH_ATTN backend.\n"
        "INFO Initializing a V1 LLM engine with config: model='x', quantization=fp8, enforce_eager=False, ...\n"
        "INFO GPU KV cache size: 1,234,567 tokens\n"
        "INFO Maximum concurrency for 32,768 tokens per request: 37.68x\n"
        "INFO Graph capturing finished in 21 secs, took 1.20 GiB\n"
    )
    assert runtime.parse_server_log(log) == {
        "attention_backend": "FLASH_ATTN", "quantization": "fp8", "enforce_eager": False,
        "kv_cache_tokens": 1234567, "max_concurrency_at_max_len": 37.68, "cuda_graphs_captured": True,
    }
    assert runtime.parse_server_log("")["cuda_graphs_captured"] is False


def test_add_sums_counters_and_keeps_latest_gauge():
    a = {"prefix_cache_hits": 1.0, "kv_cache_usage_perc": 0.2}
    b = {"prefix_cache_hits": 2.0, "kv_cache_usage_perc": 0.3}
    assert runtime.add(a, b) == {"prefix_cache_hits": 3.0, "kv_cache_usage_perc": 0.3}
