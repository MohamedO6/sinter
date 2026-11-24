"""One process that holds one version of the inference code. The evaluator sends it requests as JSON lines on
stdin and reads one JSON line per request from the reply pipe. Everything the model code prints goes to the log."""

import argparse
import cProfile
import json
import os
import pstats
import sys
import time
import traceback
from pathlib import Path

import numpy as np

from harness.adapter import Target, load_target
from harness.cases import Case


FUNCTIONS = 40  # the functions that a profile of the load lists


def slowest_functions(profiler: cProfile.Profile) -> list[dict]:
    """The functions with the most time in them and in what they call. Only the thread that loads is measured."""
    rows = [{"name": f"{name} ({Path(file).name}:{line})", "seconds": total, "own_seconds": own, "calls": calls}
            for (file, line, name), (_, calls, own, total, _) in pstats.Stats(profiler).stats.items()]
    return sorted(rows, key=lambda row: -row["seconds"])[:FUNCTIONS]


def handle(target: Target, code: Path, request: dict) -> dict:
    if request["op"] == "load":
        profiler = cProfile.Profile() if request.get("profile") else None
        start = time.perf_counter()
        if profiler:
            profiler.runcall(target.load, code)
        else:
            target.load(code)
        target.sync()
        answer = {"seconds": time.perf_counter() - start, "device": target.device()}
        if profiler:
            profiler.dump_stats(request["profile"])
            answer["functions"] = slowest_functions(profiler)
        return answer
    if request["op"] == "generate":
        case = Case(**request["case"])
        target.sync()
        start = time.perf_counter()
        image = target.generate(case)
        target.sync()
        seconds = time.perf_counter() - start
        np.save(request["save"], np.asarray(image))
        answer = {"seconds": seconds, "stages": target.stage_seconds(), "peak_memory_bytes": target.peak_memory_bytes()}
        if request.get("release_memory"):
            target.release_memory()
        return answer
    if request["op"] == "profile":
        return target.profile(Case(**request["case"]), request["trace"]) | {
            "peak_memory_bytes": target.peak_memory_bytes()}
    raise ValueError(f"unknown request: {request['op']}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", required=True)
    parser.add_argument("--code", required=True, type=Path)
    parser.add_argument("--reply-fd", required=True, type=int)
    args = parser.parse_args()
    reply = os.fdopen(args.reply_fd, "w")
    target = load_target(args.target)
    for line in sys.stdin:
        try:
            answer = handle(target, args.code, json.loads(line))
        except Exception:
            traceback.print_exc()
            answer = {"error": traceback.format_exc(limit=8)}
        reply.write(json.dumps(answer) + "\n")
        reply.flush()


if __name__ == "__main__":
    main()
