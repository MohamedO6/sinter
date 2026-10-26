"""A test predictor: scores each candidate by its max_num_seqs."""
import json
import sys

candidates = json.load(sys.stdin)["candidates"]
print(json.dumps([c["config"]["vllm_args"].get("max_num_seqs") for c in candidates]))
