"""What the server actually ran: counters from vLLM `/metrics` and facts from the `vllm serve` log.

A flag that is set does not prove that its code path ran. These records catch silent fallbacks.
"""

from __future__ import annotations

import re
import urllib.request
from typing import Any

COUNTERS = [
    "prompt_tokens", "generation_tokens", "prompt_tokens_cached", "prefix_cache_hits", "prefix_cache_queries",
    "num_preemptions", "spec_decode_num_drafts", "spec_decode_num_draft_tokens", "spec_decode_num_accepted_tokens",
]
GAUGES = ["kv_cache_usage_perc"]
_SAMPLE = re.compile(r"^vllm:(\w+?)(?:_total)?(\{[^}]*\})?\s+(\S+)$")
_POSITION = re.compile(r'position="(\d+)"')

LOG_PATTERNS = {
    "attention_backend": re.compile(r"Using ([A-Za-z0-9_.]+) backend\."),
    "quantization": re.compile(r"quantization=([^,\s]+)"),
    "enforce_eager": re.compile(r"enforce_eager=(True|False)"),
    "kv_cache_tokens": re.compile(r"KV cache size: ([\d,]+) tokens"),
    "max_concurrency_at_max_len": re.compile(r"Maximum concurrency for [\d,]+ tokens per request: ([\d.]+)x"),
    "cuda_graph_capture": re.compile(r"Graph capturing finished in (\d+) secs"),
}


def parse_metrics(text: str) -> dict[str, float]:
    """Sum each vLLM metric over its labels. Acceptance per position becomes `spec_decode_accepted_pos_<i>`."""
    out: dict[str, float] = {}
    for line in text.splitlines():
        m = _SAMPLE.match(line.strip())
        if not m:
            continue
        name, labels, value = m.groups()
        if name == "spec_decode_num_accepted_tokens_per_pos":
            pos = _POSITION.search(labels or "")
            if not pos:
                continue
            name = f"spec_decode_accepted_pos_{pos.group(1)}"
        elif name not in COUNTERS and name not in GAUGES:
            continue
        try:
            out[name] = out.get(name, 0.0) + float(value)
        except ValueError:
            pass
    return out


def scrape(port: int) -> dict[str, float]:
    with urllib.request.urlopen(f"http://localhost:{port}/metrics", timeout=10) as resp:
        return parse_metrics(resp.read().decode())


def delta(before: dict[str, float], after: dict[str, float]) -> dict[str, float]:
    """Counter deltas between two scrapes. Gauges keep their value at the end."""
    return {k: after[k] if k in GAUGES else after[k] - before.get(k, 0.0) for k in after}


def add(a: dict[str, float], b: dict[str, float]) -> dict[str, float]:
    """Sum the deltas of two calls. Gauges keep the latest value."""
    return {k: b[k] if k in GAUGES else a.get(k, 0.0) + b.get(k, 0.0) for k in {*a, *b}}


def derive(d: dict[str, float]) -> dict[str, Any]:
    """Add the rates: prefix-cache hit rate, and speculative-decoding acceptance per position and length."""
    out: dict[str, Any] = dict(sorted(d.items()))
    if out.get("prefix_cache_queries"):
        out["prefix_cache_hit_rate"] = out.get("prefix_cache_hits", 0.0) / out["prefix_cache_queries"]
    drafts = out.get("spec_decode_num_drafts")
    if drafts:
        positions = sorted(int(k.rsplit("_", 1)[1]) for k in d if k.startswith("spec_decode_accepted_pos_"))
        out["spec_decode_acceptance_per_pos"] = [out[f"spec_decode_accepted_pos_{i}"] / drafts for i in positions]
        out["spec_decode_acceptance_length"] = 1 + out.get("spec_decode_num_accepted_tokens", 0.0) / drafts
    return out


def parse_server_log(text: str) -> dict[str, Any]:
    """The first match of each pattern. `cuda_graphs_captured` is false when no capture finished."""
    out: dict[str, Any] = {}
    for key, pattern in LOG_PATTERNS.items():
        m = pattern.search(text)
        if m:
            out[key] = m.group(1)
    if "kv_cache_tokens" in out:
        out["kv_cache_tokens"] = int(out["kv_cache_tokens"].replace(",", ""))
    if "max_concurrency_at_max_len" in out:
        out["max_concurrency_at_max_len"] = float(out["max_concurrency_at_max_len"])
    if "enforce_eager" in out:
        out["enforce_eager"] = out["enforce_eager"] == "True"
    out["cuda_graphs_captured"] = "cuda_graph_capture" in out
    out.pop("cuda_graph_capture", None)
    return out
