"""Profiles one call of a PyTorch model: where the GPU time goes, in which stage, and how long the GPU sits idle.

An adapter marks a stage with ``torch.profiler.record_function("stage:<name>")``. A stage may occur many times, for
example once per step, and the profile then lists the time of each occurrence. A kernel belongs to the stage whose
range on the GPU holds its start, and an operation to the stage whose range on the CPU holds its start: the innermost
one when stages nest. Work outside every stage belongs to the stage that ``rest`` names.
"""

import time
from bisect import bisect_right
from collections import defaultdict

STAGE = "stage:"
NOT_AN_OPERATION = ("Command Buffer Full", "Activity Buffer Request")  # markers of the profiler itself


def merged(intervals: list[tuple[float, float]]) -> list[tuple[float, float]]:
    out = []
    for start, end in sorted(intervals):
        if out and start <= out[-1][1]:
            out[-1] = (out[-1][0], max(out[-1][1], end))
        else:
            out.append((start, end))
    return out


def busy_between(busy: list[tuple[float, float]], start: float, end: float) -> float:
    return sum(max(0.0, min(b, end) - max(a, start)) for a, b in busy)


def innermost(spans: list[tuple[float, float, str]], at: float, rest: str) -> str:
    """The name of the shortest span that holds ``at``."""
    holding = [(end - start, name) for start, end, name in spans if start <= at <= end]
    return min(holding)[1] if holding else rest


def grouped(rows: dict) -> list[dict]:
    """Rows of (name, stage) with their GPU time and calls, the largest first."""
    out = [{"name": name, "stage": stage, "gpu_seconds": seconds, "calls": calls}
           for (name, stage), (seconds, calls) in rows.items() if seconds > 0]
    return sorted(out, key=lambda row: row["gpu_seconds"], reverse=True)


def occurrences(events: list[tuple]) -> list[tuple[str, tuple, tuple | None]]:
    """Each occurrence of a stage: its name, its range on the CPU and its range on the GPU, in the order of start.

    An occurrence that ran no kernel has no range on the GPU. The GPU runs the ranges in the order of their launch,
    so with one range on the GPU for each occurrence the n-th range belongs to the n-th occurrence. Otherwise a range
    belongs to the occurrence that started last before it.
    """
    on_cpu, on_gpu = defaultdict(list), defaultdict(list)
    for name, device, start, end, _ in events:
        if name.startswith(STAGE):
            (on_cpu if device == "cpu" else on_gpu)[name[len(STAGE):]].append((start, end))
    found = []
    for name, spans in on_cpu.items():
        spans.sort()
        ranges = sorted(on_gpu.get(name, []))
        if len(ranges) == len(spans):
            found += [(name, cpu, made) for cpu, made in zip(spans, ranges)]
            continue
        starts, gpu = [span[0] for span in spans], [None] * len(spans)
        for start, end in ranges:
            index = max(0, bisect_right(starts, start) - 1)
            gpu[index] = (start, end) if gpu[index] is None else (min(gpu[index][0], start), max(gpu[index][1], end))
        found += [(name, cpu, made) for cpu, made in zip(spans, gpu)]
    return sorted(found, key=lambda item: item[1][0])


def digest(events: list[tuple], total: float, rest: str = "rest") -> dict:
    """The profile of one call from its events: (name, "cpu" or "gpu", start, end, own GPU time), times in us.

    A GPU event with the name of a CPU event is the range of a ``record_function`` on the GPU, not a kernel. Every
    operation and every kernel is kept, by its whole name.
    """
    micro = 1e-6
    cpu_names = {name for name, device, *_ in events if device == "cpu"}
    kernels = [event for event in events if event[1] == "gpu" and event[0] not in cpu_names]
    busy = merged([(start, end) for _, _, start, end, _ in kernels])
    found = occurrences(events)
    stages = {}
    for name, cpu, gpu in found:
        # The longer range: a stage that waits for the GPU ends on the CPU, and one that does not ends on the GPU.
        seconds = max(cpu[1] - cpu[0], gpu[1] - gpu[0] if gpu else 0.0) * micro
        stage = stages.setdefault(name, {"name": name, "seconds": 0.0, "gpu_busy_seconds": 0.0, "calls": 0,
                                         "each_seconds": []})
        stage["seconds"] += seconds
        stage["gpu_busy_seconds"] += busy_between(busy, *(gpu or cpu)) * micro
        stage["calls"] += 1
        stage["each_seconds"].append(seconds)
    listed = list(stages.values())
    for stage in listed:
        if stage["calls"] == 1:
            del stage["each_seconds"]
    gpu_busy = sum(end - start for start, end in busy) * micro
    # Stages that overlap, for example one that starts to wait for the GPU work of the one before, are counted once.
    held = merged([(min(cpu[0], (gpu or cpu)[0]), max(cpu[1], (gpu or cpu)[1])) for _, cpu, gpu in found])
    listed.append({"name": rest, "seconds": total - sum(end - start for start, end in held) * micro,
                   "gpu_busy_seconds": gpu_busy - sum(stage["gpu_busy_seconds"] for stage in listed)})
    gpu_spans = [(*(gpu or cpu), name) for name, cpu, gpu in found]
    cpu_spans = [(*cpu, name) for name, cpu, _ in found]
    by_kernel, by_operation = defaultdict(lambda: [0.0, 0]), defaultdict(lambda: [0.0, 0])
    for name, _, start, end, _ in kernels:
        row = by_kernel[name, innermost(gpu_spans, start, rest)]
        row[0], row[1] = row[0] + (end - start) * micro, row[1] + 1
    for name, device, start, _, own in events:
        if device == "cpu" and not name.startswith(STAGE) and name not in NOT_AN_OPERATION:
            row = by_operation[name, innermost(cpu_spans, start, rest)]
            row[0], row[1] = row[0] + own * micro, row[1] + 1
    gaps = sorted(((b_start - a_end, a_end) for (_, a_end), (b_start, _) in zip(busy, busy[1:])), reverse=True)
    first = busy[0][0] if busy else 0.0
    return {"total_seconds": total, "gpu_busy_seconds": gpu_busy, "stages": listed,
            "operations": grouped(by_operation), "kernels": grouped(by_kernel),
            "idle_gaps": [{"seconds": gap * micro, "at_seconds": (at - first) * micro} for gap, at in gaps[:5]]}


def events_of(recorded) -> list[tuple]:
    """The events of a finished profile in the form of ``digest``, read from the raw results of Kineto.

    PyTorch's own list of events takes about 25 s to build for one image of FLUX 3 Image Klein, which has about half a
    million events; this takes a few. A kernel names the operation that launched it by its correlation id, and the
    own GPU time of an operation is the time of the kernels that it launched. An operation that launched none is left
    out, and so is a range of ``record_function`` on the GPU that is not a stage.
    """
    from torch.autograd import DeviceType

    cpu, gpu = [], []
    for event in recorded.profiler.kineto_results.events():
        name, start, end = event.name(), event.start_ns() / 1e3, event.end_ns() / 1e3
        if event.device_type() == DeviceType.CUDA:
            gpu.append((name, start, end, event.linked_correlation_id()))
        else:
            cpu.append((name, start, end, event.correlation_id()))
    names = {name for name, *_ in cpu}
    own = defaultdict(float)
    for name, start, end, launched_by in gpu:
        if name not in names:
            own[launched_by] += end - start
    return ([(name, "cpu", start, end, own.get(number, 0.0)) for name, start, end, number in cpu
             if name.startswith(STAGE) or own.get(number)]
            + [(name, "gpu", start, end, end - start) for name, start, end, _ in gpu
               if name not in names or name.startswith(STAGE)])


def profile(call, sync, trace_path: str | None = None, rest: str = "rest") -> dict:
    """Runs ``call`` once under the profiler. Times are in seconds. ``rest`` names the time outside the marked stages."""
    from torch.profiler import ProfilerActivity
    from torch.profiler import profile as torch_profile

    sync()
    with torch_profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as recorded:
        start = time.perf_counter()
        call()
        sync()
        total = time.perf_counter() - start
    if trace_path:
        recorded.export_chrome_trace(trace_path)
    return digest(events_of(recorded), total, rest)
