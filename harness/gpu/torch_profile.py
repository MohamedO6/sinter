"""Profiles one call of a PyTorch model: where the GPU time goes, and how long the GPU sits idle.

An adapter marks a stage with ``torch.profiler.record_function("stage:<name>")``.
"""

import time

STAGE = "stage:"
ROWS = 200  # the operations and the kernels that a profile keeps, so that two profiles can be compared row by row
NOT_AN_OPERATION = ("Command Buffer Full",)  # a marker of the profiler itself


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


def profile(call, sync, trace_path: str | None = None, rest: str = "rest") -> dict:
    """Runs ``call`` once under the profiler. Times are in seconds. ``rest`` names the time outside the marked stages."""
    from torch.autograd import DeviceType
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
    events = list(recorded.events())
    kernels = [event for event in events if event.device_type == DeviceType.CUDA]
    busy = merged([(event.time_range.start, event.time_range.end) for event in kernels])
    micro = 1e-6
    out = {"total_seconds": total, "gpu_busy_seconds": sum(end - start for start, end in busy) * micro,
           "stages": [], "operations": [], "kernels": [], "idle_gaps": []}
    spans = {}  # the profiler can list one stage twice, so each stage keeps its longest span
    for event in events:
        if event.name.startswith(STAGE):
            span = (event.time_range.start, event.time_range.end)
            if event.name not in spans or span[1] - span[0] > spans[event.name][1] - spans[event.name][0]:
                spans[event.name] = span
    for name, (start, end) in sorted(spans.items(), key=lambda item: item[1][0]):
        out["stages"].append({"name": name[len(STAGE):], "seconds": (end - start) * micro,
                              "gpu_busy_seconds": busy_between(busy, start, end) * micro})
    out["stages"].append({"name": rest, "seconds": total - sum(stage["seconds"] for stage in out["stages"]),
                          "gpu_busy_seconds": out["gpu_busy_seconds"] - sum(stage["gpu_busy_seconds"]
                                                                            for stage in out["stages"])})
    averages = recorded.key_averages()
    for group, device in (("operations", DeviceType.CPU), ("kernels", DeviceType.CUDA)):
        rows = [row for row in averages if row.device_type == device and not row.key.startswith(STAGE)
                and row.key not in NOT_AN_OPERATION]
        rows.sort(key=lambda row: row.self_device_time_total, reverse=True)
        out[group] = [{"name": row.key[:100], "gpu_seconds": row.self_device_time_total * micro, "calls": row.count}
                      for row in rows[:ROWS] if row.self_device_time_total > 0]
    gaps = sorted(((b_start - a_end, a_end) for (_, a_end), (b_start, _) in zip(busy, busy[1:])), reverse=True)
    first = busy[0][0] if busy else 0.0
    out["idle_gaps"] = [{"seconds": gap * micro, "at_seconds": (at - first) * micro} for gap, at in gaps[:5]]
    return out
