"""The profile of the current best, as a short text for the agent. The raw trace stays in the store."""

import json

from harness.evaluation import base_job
from harness.store import open_store


def profile_job(target: str, gpu: str, out: str, code, **fields) -> dict:
    return base_job(target, gpu) | {"mode": "profile", "arms": {"best": str(code)}, "out": out} | fields


def read_profile(store_uri: str, out: str) -> dict | None:
    store = open_store(store_uri)
    return json.loads(store.get(f"{out}/profile.json")) if store.exists(f"{out}/profile.json") else None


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
                      f"{row['name']}" for row in profile[key]]
    if profile.get("idle_gaps"):
        gaps = ", ".join(f"{gap['seconds'] * 1000:.1f} ms at {gap['at_seconds']:.2f} s" for gap in profile["idle_gaps"])
        lines.append(f"Longest idle gaps: {gaps}")
    return "\n".join(lines)
