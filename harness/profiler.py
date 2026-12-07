"""The profile of the current best, and the profiles of the two arms of a test, as short texts for the agent.

Also the profile of a load, for a person: what the time before the first output goes to."""

import json

from harness.evaluation import base_job
from harness.workload import DEFAULT
from harness.store import open_store

TOP = 15  # the operations and the kernels that a summary lists
CHANGED = 5  # the operations, and the kernels, that a comparison lists
SHOWN_CHARS = 100  # of a name in a summary or a comparison; the stored profile keeps the whole name


def profile_job(target: str, gpu: str, out: str, code, option: str = "", workload: str = DEFAULT, **fields) -> dict:
    return base_job(target, gpu, option, workload) | {"mode": "profile", "arms": {"best": str(code)}, "out": out} \
        | fields


def load_profile_job(target: str, gpu: str, out: str, code, option: str = "", workload: str = DEFAULT,
                     **fields) -> dict:
    return profile_job(target, gpu, out, code, option, workload, **fields) | {"mode": "load"}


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


def read_profiles(store, prefix: str, first_kind: str = "") -> dict[str, dict]:
    """The profiles of one set, by kind, in the order of the kinds. A set that an earlier version of the harness made
    is one ``profile.json``, of ``first_kind``."""
    if store.exists(f"{prefix}/profile.json"):
        profile = json.loads(store.get(f"{prefix}/profile.json"))
        return {str(profile.get("kind") or first_kind): profile}
    found = {key.rsplit("/", 1)[1].removesuffix(".json"): json.loads(store.get(key))
             for key in store.keys(f"{prefix}/") if key.endswith(".json")}
    return dict(sorted(found.items(), key=lambda item: (not item[0].isdigit(), int(item[0] or 0)
                                                         if item[0].isdigit() else 0, item[0])))


def size(profile: dict) -> str:
    """The parameters of the profiled case. A profile without them has the width and the height of an image."""
    return profile.get("size") or f"{profile.get('width')}x{profile.get('height')}"


def kinds_table(profiles: dict[str, dict]) -> str:
    """One line for each kind: the time of its profiled output, and how busy the GPU is."""
    lines = [f"{'kind':<6}{'size':<15}{'seconds':>9}{'GPU busy':>10}"]
    for kind, profile in profiles.items():
        total = profile["total_seconds"]
        busy = f"{profile['gpu_busy_seconds'] / total:.0%}" if "gpu_busy_seconds" in profile and total else ""
        lines.append(f"{kind:<6}{size(profile):<15}{total:>9.3f}{busy:>10}")
    return "\n".join(lines)


def summary(profile: dict, top: int | None = TOP) -> str:
    """The profile of one output. With ``top`` None: every row by its whole name, and the time of each occurrence of
    a stage."""
    total = profile["total_seconds"]
    lines = [f"One output, {size(profile)}, on {profile.get('device')}: "
             f"{total:.3f} s, peak GPU memory {profile.get('peak_memory_bytes', 0) / 2**30:.1f} GiB"]
    if "gpu_busy_seconds" in profile:
        busy = profile["gpu_busy_seconds"]
        lines.append(f"The GPU is busy for {busy:.3f} s ({busy / total:.0%}) and idle for {total - busy:.3f} s.")
    lines.append(f"{'stage':<16}{'seconds':>9}{'share':>8}{'GPU busy':>10}")
    for stage in profile["stages"]:
        share = f"{stage['seconds'] / total:.0%}" if total else ""
        busy = f"{stage['gpu_busy_seconds'] / stage['seconds']:.0%}" if stage.get("gpu_busy_seconds") is not None \
            and stage["seconds"] else ""
        each = stage.get("each_seconds")
        times = f"  {len(each)} times, {min(each):.4f} to {max(each):.4f} s each" if each else ""
        if each and top is None:
            times = f"  {len(each)} times: " + ", ".join(f"{seconds:.4f}" for seconds in each)
        lines.append(f"{stage['name']:<16}{stage['seconds']:>9.3f}{share:>8}{busy:>10}{times}")
    titles = (("Top operations by GPU time", "operations"), ("Top GPU kernels", "kernels")) if top else \
        (("Operations by GPU time, with the stage of each", "operations"),
         ("GPU kernels by GPU time, with the stage of each", "kernels"))
    for title, key in titles:
        if profile.get(key):
            lines.append(f"{title}:")
            lines += [f"  {row['gpu_seconds']:>7.3f} s {row['gpu_seconds'] / total:>4.0%} {row['calls']:>6} calls  "
                      f"{named(row, top is None)}" for row in profile[key][:top]]
    if profile.get("idle_gaps"):
        gaps = ", ".join(f"{gap['seconds'] * 1000:.1f} ms at {gap['at_seconds']:.2f} s" for gap in profile["idle_gaps"])
        lines.append(f"Longest idle gaps: {gaps}")
    return "\n".join(lines)


def named(row: dict, whole: bool = False) -> str:
    """The name of a row of operations or kernels, with its stage."""
    return (f"[{row['stage']}] " if row.get("stage") else "") + (row["name"] if whole else row["name"][:SHOWN_CHARS])


def read_test_profiles(store, out: str) -> dict[str, dict]:
    """The profiles of the arms of one test, by the name of the arm."""
    keys = {arm: f"{out}/profiles/{arm}.json" for arm in ("best", "candidate")}
    return {arm: json.loads(store.get(key)) for arm, key in keys.items() if store.exists(key)}


def changed(best: list[dict], candidate: list[dict]) -> list[tuple[str, dict, dict]]:
    """The rows with the largest difference in GPU time between the two lists, matched by name and stage."""
    by_name = lambda rows: {(row.get("stage"), row["name"]): row for row in rows}
    best, candidate = by_name(best), by_name(candidate)
    none = {"gpu_seconds": 0.0, "calls": 0}
    rows = [(named({"stage": stage, "name": name}), best.get((stage, name), none), candidate.get((stage, name), none))
            for stage, name in best | candidate]
    rows.sort(key=lambda row: abs(row[2]["gpu_seconds"] - row[1]["gpu_seconds"]), reverse=True)
    return rows[:CHANGED]


def comparison(profiles: dict[str, dict]) -> str:
    """The profile of the candidate next to the profile of the best, both from the same run, or in one arm the
    profile of the best from the start of the session ("stored")."""
    if set(profiles) != {"best", "candidate"}:
        return ""
    best, candidate = profiles["best"], profiles["candidate"]
    whose = ("One profiled output of your commit, next to the profile of the best from the start of the session"
             if "stored" in best else "One profiled output of each arm")
    lines = [f"{whose}: kind {candidate.get('kind')}, {size(candidate)}, "
             "practice prompt. The profiler slows an output, so compare the two columns, not the times of the test. "
             "With the same code in both, a row differs by up to about 5 ms.",
             f"{'best ms':>9}{'yours ms':>9}{'diff ms':>9}{'calls':>14}  what"]

    def line(name: str, best_s: float | None, candidate_s: float | None, calls: str = "") -> None:
        if best_s is None or candidate_s is None:
            return
        lines.append(f"{best_s * 1e3:>9.1f}{candidate_s * 1e3:>9.1f}{(candidate_s - best_s) * 1e3:>+9.1f}"
                     f"{calls:>14}  {name}")

    line("output", best["total_seconds"], candidate["total_seconds"])
    stages = lambda profile: {stage["name"]: stage["seconds"] for stage in profile["stages"]}
    for name, seconds in stages(best).items():
        line(f"  stage {name}", seconds, stages(candidate).get(name))
    if "gpu_busy_seconds" in best and "gpu_busy_seconds" in candidate:
        line("GPU busy", best["gpu_busy_seconds"], candidate["gpu_busy_seconds"])
        line("GPU idle", best["total_seconds"] - best["gpu_busy_seconds"],
             candidate["total_seconds"] - candidate["gpu_busy_seconds"])
    for title, key in (("Operations", "operations"), ("Kernels", "kernels")):
        rows = changed(best.get(key, []), candidate.get(key, []))
        if rows:
            lines.append(f"{title} with the largest difference in GPU time:")
        for name, old, new in rows:
            line(f"  {name}", old["gpu_seconds"], new["gpu_seconds"], f"{old['calls']} > {new['calls']}")
    return "\n".join(lines)
