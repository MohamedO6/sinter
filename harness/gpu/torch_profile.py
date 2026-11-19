"""Profiles one call of a PyTorch model: where the GPU time goes, and how long the GPU sits idle.

An adapter marks a stage with ``torch.profiler.record_function("stage:<name>")``.
"""

import time

STAGE = "stage:"
TOP = 15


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


def profile(call, sync, trace_path: str | None = None) -> dict:
    """Runs ``call`` once under the profiler. Times are in seconds."""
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
    for event in events:
        if event.name.startswith(STAGE):
            span = (event.time_range.start, event.time_range.end)
            out["stages"].append({"name": event.name[len(STAGE):], "seconds": (span[1] - span[0]) * micro,
                                  "gpu_busy_seconds": busy_between(busy, *span) * micro})
    averages = recorded.key_averages()
    for group, device in (("operations", DeviceType.CPU), ("kernels", DeviceType.CUDA)):
        rows = [row for row in averages if row.device_type == device and not row.key.startswith(STAGE)]
        rows.sort(key=lambda row: row.self_device_time_total, reverse=True)
        out[group] = [{"name": row.key[:100], "gpu_seconds": row.self_device_time_total * micro, "calls": row.count}
                      for row in rows[:TOP] if row.self_device_time_total > 0]
    gaps = sorted(((b_start - a_end, a_end) for (_, a_end), (b_start, _) in zip(busy, busy[1:])), reverse=True)
    first = busy[0][0] if busy else 0.0
    out["idle_gaps"] = [{"seconds": gap * micro, "at_seconds": (at - first) * micro} for gap, at in gaps[:5]]
    return out
