"""The profile of the current best, as a short text for the agent. The raw trace stays in the store.

Also the profile of a load, for a person: what the time before the first image goes to."""

import json

from harness.evaluation import base_job
from harness.store import open_store

TOP = 15  # the operations and the kernels that a summary lists


def profile_job(target: str, gpu: str, out: str, code, **fields) -> dict:
    return base_job(target, gpu) | {"mode": "profile", "arms": {"best": str(code)}, "out": out} | fields


def load_profile_job(target: str, gpu: str, out: str, code, **fields) -> dict:
    return profile_job(target, gpu, out, code, **fields) | {"mode": "load"}


def read_profile(store_uri: str, out: str, name: str = "profile.json") -> dict | None:
    store = open_store(store_uri)
    return json.loads(store.get(f"{out}/{name}")) if store.exists(f"{out}/{name}") else None


def load_summary(profile: dict) -> str:
    lines = [f"Loads on {profile['device']}:"]
    for row in profile["rounds"]:
        seconds = " and ".join("failed" if value is None else f"{value:.1f} s" for value in row["seconds"])
        what = "one copy alone" if row["copies"] == 1 else f"{row['copies']} copies at the same time"
        files = " and ".join(f"{before} to {after}" for before, after in row["cache_files"])
        lines.append(f"  {what}{', with the profiler' if row['profiled'] else ''}: {seconds}; files in the compile "
                     f"cache: {files}")
    lines.append("The functions of the first load with the most time in them and in what they call:")
    lines.append(f"{'seconds':>9}{'own s':>9}  function")
    lines += [f"{row['seconds']:>9.2f}{row['own_seconds']:>9.2f}  {row['name']}" for row in profile["functions"]]
    return "\n".join(lines)


def summary(profile: dict) -> str:
    total = profile["total_seconds"]
    lines = [f"One image, {profile.get('width')}x{profile.get('height')}, on {profile.get('device')}: "
             f"{total:.3f} s, peak GPU memory {profile.get('peak_memory_bytes', 0) / 2**30:.1f} GiB"]
    if "gpu_busy_seconds" in profile:
        busy = profile["gpu_busy_seconds"]
        lines.append(f"The GPU is busy for {busy:.3f} s ({busy / total:.0%}) and idle for {total - busy:.3f} s.")
    lines.append(f"{'stage':<16}{'seconds':>9}{'share':>8}{'GPU busy':>10}")
    for stage in profile["stages"]:
        share = f"{stage['seconds'] / total:.0%}" if total else ""
        busy = f"{stage['gpu_busy_seconds'] / stage['seconds']:.0%}" if stage.get("gpu_busy_seconds") is not None \
            and stage["seconds"] else ""
        lines.append(f"{stage['name']:<16}{stage['seconds']:>9.3f}{share:>8}{busy:>10}")
    for title, key in (("Top operations by GPU time", "operations"), ("Top GPU kernels", "kernels")):
        if profile.get(key):
            lines.append(f"{title}:")
            lines += [f"  {row['gpu_seconds']:>7.3f} s {row['gpu_seconds'] / total:>4.0%} {row['calls']:>6} calls  "
                      f"{row['name']}" for row in profile[key][:TOP]]
    if profile.get("idle_gaps"):
        gaps = ", ".join(f"{gap['seconds'] * 1000:.1f} ms at {gap['at_seconds']:.2f} s" for gap in profile["idle_gaps"])
        lines.append(f"Longest idle gaps: {gaps}")
    return "\n".join(lines)
