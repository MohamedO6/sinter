"""A sampling profiler for one call. It records the stack of every thread at a fixed interval.

cProfile is not used: on Python 3.12 it mixes the calls of all threads, and a load compiles kernels in threads.
"""

import sys
import threading
import time
from collections import Counter
from pathlib import Path

INTERVAL_S = 0.02
FUNCTIONS = 40  # the functions that the summary lists


def stack_of(frame) -> tuple[str, ...]:
    """The functions of a stack, the outermost first."""
    names = []
    while frame:
        code = frame.f_code
        names.append(f"{code.co_name} ({Path(code.co_filename).name}:{code.co_firstlineno})")
        frame = frame.f_back
    return tuple(reversed(names))


def slowest(counts: Counter, seconds: float) -> list[dict]:
    """The functions of the calling thread with the most time in them and in what they call."""
    total, own = Counter(), Counter()
    for (thread, *stack), count in counts.items():
        if thread == "caller" and stack:
            own[stack[-1]] += count
            for name in set(stack):
                total[name] += count
    each = seconds / max(1, sum(count for (thread, *_), count in counts.items() if thread == "caller"))
    return [{"name": name, "seconds": count * each, "own_seconds": own[name] * each}
            for name, count in total.most_common(FUNCTIONS)]


def sampled(call, path: str) -> list[dict]:
    """Runs ``call`` and returns the slowest functions of this thread.

    Every stack that was seen goes to ``path``, one per line: the thread ("caller" or "other"), the functions from
    the outermost to the innermost, separated by semicolons, then the number of samples. Flame graph tools read it.
    """
    caller, counts, stop = threading.get_ident(), Counter(), threading.Event()
    outer = len(stack_of(sys._getframe()))  # the frames of the caller down to this function are left out

    def watch() -> None:
        while not stop.wait(INTERVAL_S):
            for thread, frame in sys._current_frames().items():
                if thread == caller:
                    counts[("caller", *stack_of(frame)[outer:])] += 1
                elif thread != threading.get_ident():
                    counts[("other", *stack_of(frame))] += 1

    watcher = threading.Thread(target=watch, daemon=True)
    start = time.perf_counter()
    watcher.start()
    try:
        call()
    finally:
        stop.set()
        watcher.join()
    seconds = time.perf_counter() - start
    Path(path).write_text("".join(f"{';'.join(stack)} {count}\n" for stack, count in sorted(counts.items())))
    return slowest(counts, seconds)
