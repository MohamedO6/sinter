"""A stand-in for the `vllm` CLI, so tests can run the worker without a GPU.

`vllm serve` serves /health, /metrics, and canned chat completions. `vllm bench serve` writes a result JSON like the real one.
Each call appends its argv to $FAKE_VLLM_CALLS. $FAKE_VLLM_MODE changes the behavior:
`oom` makes `vllm serve` fail like a CUDA OOM; `oom:<arg>` does so only when `<arg>` is in its argv.
$FAKE_VLLM_SHOW_FILE makes `vllm serve` print that file, to check overlays.
"""

from __future__ import annotations

import json
import os
import re
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def arg(argv: list[str], name: str, default: str | None = None) -> str | None:
    return argv[argv.index(name) + 1] if name in argv else default


def serve(argv: list[str]) -> int:
    print("INFO Using FLASH_ATTN backend.", flush=True)
    check = os.environ.get("FAKE_VLLM_SHOW_FILE")
    if check:
        text = open(check).read() if os.path.exists(check) else "<missing>"
        print(f"FILE {text} COMPILE_CACHE_OFF={os.environ.get('VLLM_DISABLE_COMPILE_CACHE')}", flush=True)
    print("INFO Initializing a V1 LLM engine with config: quantization=fp8, enforce_eager=False, ...", flush=True)
    print("INFO GPU KV cache size: 123,456 tokens", flush=True)
    print("INFO Graph capturing finished in 12 secs, took 0.50 GiB", flush=True)
    mode = os.environ.get("FAKE_VLLM_MODE", "")
    if mode == "oom" or (mode.startswith("oom:") and mode[4:] in argv):
        print("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 2.00 GiB", flush=True)
        return 1

    class Handler(BaseHTTPRequestHandler):
        scrapes = 0

        def do_GET(self) -> None:
            if self.path == "/health":
                self._send(200, "text/plain", "")
            elif self.path == "/metrics":
                type(self).scrapes += 1
                n = type(self).scrapes
                self._send(200, "text/plain", (
                    "# HELP vllm:prefix_cache_queries Prefix cache queries.\n"
                    f'vllm:prefix_cache_queries_total{{engine="0"}} {100.0 * n}\n'
                    f'vllm:prefix_cache_hits_total{{engine="0"}} {5.0 * n}\n'
                    "vllm:num_preemptions_total 0.0\n"
                    "vllm:kv_cache_usage_perc 0.25\n"
                ))
            else:
                self._send(404, "text/plain", "")

        def do_POST(self) -> None:
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if "tools" in body and "--enable-auto-tool-choice" not in argv:
                self._send(400, "application/json", '{"error": "tool choice requires --enable-auto-tool-choice"}')
                return
            prompt = body["messages"][-1]["content"]
            message: dict = {"role": "assistant", "content": "<think>hmm</think>#### 18"}
            asked = re.search(r"access code for (\w+)\?", prompt)
            if asked:
                message["content"] = re.search(rf"access code for {asked.group(1)} is (\d+)", prompt).group(1)
            if "tools" in body:
                message = {"role": "assistant", "content": None, "tool_calls": [{"type": "function", "function": {
                    "name": "set_timer", "arguments": json.dumps({"minutes": 5})}}]}
            self._send(200, "application/json", json.dumps({"choices": [{"message": message}]}))

        def _send(self, code: int, kind: str, body: str) -> None:
            data = body.encode()
            self.send_response(code)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *args: object) -> None:
            pass

    ThreadingHTTPServer.request_queue_size = 128  # the evals send 32 requests at once
    server = ThreadingHTTPServer(("localhost", int(arg(argv, "--port", "8000"))), Handler)
    server.serve_forever()
    return 0


def server_args() -> list[str]:
    """The argv of the last `vllm serve` call, which is the server that is up."""
    calls = os.environ.get("FAKE_VLLM_CALLS")
    serves = [json.loads(line) for line in open(calls)] if calls and os.path.exists(calls) else []
    serves = [c for c in serves if c[:1] == ["serve"]]
    return serves[-1] if serves else []


def bench_serve(argv: list[str]) -> int:
    concurrency = int(arg(argv, "--max-concurrency", "1"))
    seed = int(arg(argv, "--seed", "0"))
    speed = 1 + int(arg(server_args(), "--max-num-seqs", "0")) / 1000  # a larger --max-num-seqs is faster
    result = {
        "max_concurrency": concurrency,
        "num_prompts": int(arg(argv, "--num-prompts", "1")),
        "output_throughput": 100.0 * concurrency * speed * (1 + (seed % 7) / 1000),
        "median_ttft_ms": 50.0 + concurrency,
        "p99_ttft_ms": 80.0 + concurrency,
        "median_tpot_ms": 10.0 + concurrency / 10,
        "p99_tpot_ms": 15.0 + concurrency / 10,
    }
    meta = argv[argv.index("--metadata") + 1:] if "--metadata" in argv else []
    result.update(kv.split("=", 1) for kv in meta)
    if "--save-result" in argv:
        out = Path(arg(argv, "--result-dir", "."))
        out.mkdir(parents=True, exist_ok=True)
        (out / arg(argv, "--result-filename", "result.json")).write_text(json.dumps(result))
    if "--profile" in argv:
        trace_dir = json.loads(arg(server_args(), "--profiler-config", "{}")).get("torch_profiler_dir")
        if not trace_dir:
            print("profiling is not enabled on the server", file=sys.stderr)
            return 1
        Path(trace_dir, "rank0.pt.trace.json.gz").write_text("trace")
    print(f"Output token throughput (tok/s): {result['output_throughput']}")
    return 0


def main() -> int:
    argv = sys.argv[1:]
    calls = os.environ.get("FAKE_VLLM_CALLS")
    if calls:
        with open(calls, "a") as f:
            f.write(json.dumps(argv) + "\n")
    if argv[:1] == ["serve"]:
        return serve(argv)
    if argv[:2] == ["bench", "serve"]:
        return bench_serve(argv)
    print(f"fake vllm: unsupported command {argv}", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main())
