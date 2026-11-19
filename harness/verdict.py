"""The verdict on a candidate, computed from the raw result of an evaluation.

A decision holds nothing about a single hidden case, so the agent may see all of it.
"""

from dataclasses import dataclass

import numpy as np

from harness.compare import Limits, within


@dataclass(frozen=True)
class Rule:
    min_effect: float = 0.03  # the smallest improvement that counts
    noise_cap: float = 0.05  # above this spread of the paired times, no verdict on speed
    confidence: float = 0.95
    resamples: int = 2000
    guard_slack: float = 0.05  # how much slower a candidate may measure on the guard cases
    load_warmup_cap_s: float = 900.0  # load plus practice cases, so that work cannot move out of the timed part


def speed(best: list[float], candidate: list[float], rule: Rule) -> dict:
    """Compares paired times: best[i] and candidate[i] are the same case. The metric is the median time per image."""
    b, c = np.asarray(best, dtype=float), np.asarray(candidate, dtype=float)
    if len(b) < 2:
        return {"pairs": len(b), "faster": False, "reason": "too few timed images"}
    improvement = 1 - np.median(c) / np.median(b)
    picks = np.random.default_rng(0).integers(0, len(b), (rule.resamples, len(b)))
    resampled = 1 - np.median(c[picks], axis=1) / np.median(b[picks], axis=1)
    tail = (1 - rule.confidence) / 2
    low, high = np.quantile(resampled, [tail, 1 - tail])
    ratios = np.log(c / b)
    noise = 1.4826 * np.median(np.abs(ratios - np.median(ratios)))
    reason = None
    if noise > rule.noise_cap:
        reason = "the timings are too noisy for a verdict"
    elif improvement < rule.min_effect or low <= 0:
        reason = "not faster by the minimum effect"
    return {"pairs": len(b), "best_median_s": float(np.median(b)), "candidate_median_s": float(np.median(c)),
            "improvement": float(improvement), "ci_low": float(low), "ci_high": float(high), "noise": float(noise),
            "faster": reason is None, "reason": reason}


def practice_report(result: dict, limits: Limits, arm: str = "candidate") -> list[dict]:
    """One row per practice case, with full detail."""
    groups = {case["id"]: case for case in result["cases"]}
    best = {run["case"]: run["seconds"] for run in result["arms"].get("best", {}).get("runs", [])}
    rows = []
    for run in result["arms"][arm]["runs"]:
        if groups[run["case"]]["group"] == "practice":
            rows.append({"case": run["case"], **run["diff"], "pass": within(run["diff"], limits),
                         "best_seconds": best.get(run["case"]), "candidate_seconds": run["seconds"]})
    return rows


def decide(result: dict, limits: Limits, rule: Rule = Rule(), arm: str = "candidate") -> dict:
    """The verdict on one arm of the result, against the arm "best"."""
    if "harness_error" in result:
        return {"verdict": "error", "reasons": ["the harness failed"]}
    best, candidate = result["arms"]["best"], result["arms"][arm]
    if best["status"] != "ok":
        return {"verdict": "error", "reasons": [f"the current best failed: {best['status']}"]}
    cases = {case["id"]: case for case in result["cases"]}
    decision = {"verdict": "rejected", "reasons": [], "practice": practice_report(result, limits, arm)}
    if candidate["status"] != "ok":
        where = candidate["failed_in"]
        decision["reasons"].append(f"the candidate failed ({candidate['status']}) during {where}")
        if where != "hidden":  # an error on a hidden case can show the case
            decision["candidate_error"] = candidate["error"]
        return decision

    pairs = list(zip(best["runs"], candidate["runs"]))  # the arms ran the same cases in the same order
    if len(best["runs"]) != len(candidate["runs"]) or any(b["case"] != c["case"] for b, c in pairs):
        return {"verdict": "error", "reasons": ["the arms did not run the same cases"]}
    group = lambda run: cases[run["case"]]["group"]
    ok = {name: all(within(c["diff"], limits) for _, c in pairs if group(c) == name) for name in ("practice", "hidden")}
    decision["correct"] = ok
    for name in ("practice", "hidden"):
        if not ok[name]:
            decision["reasons"].append(f"an image of a {name} case differs from its original")

    def times(guard: bool) -> tuple[list[float], list[float]]:
        chosen = [(b["seconds"], c["seconds"]) for b, c in pairs
                  if group(c) == "hidden" and cases[c["case"]]["guard"] == guard]
        return [b for b, _ in chosen], [c for _, c in chosen]

    decision["speed"] = speed(*times(guard=False), rule)
    if not decision["speed"]["faster"]:
        decision["reasons"].append(decision["speed"]["reason"])
    guard_best, guard_candidate = times(guard=True)
    if guard_best:
        ratio = float(np.exp(np.mean(np.log(np.asarray(guard_candidate) / np.asarray(guard_best)))))
        decision["guard"] = {"candidate_over_best": ratio, "ok": ratio <= 1 + rule.guard_slack}
        if not decision["guard"]["ok"]:
            decision["reasons"].append("slower on the guard cases")
    warmup = candidate["load_seconds"] + sum(c["seconds"] for _, c in pairs if group(c) == "practice")
    decision["load_warmup"] = {"seconds": warmup, "ok": warmup <= rule.load_warmup_cap_s}
    if not decision["load_warmup"]["ok"]:
        decision["reasons"].append("load plus warmup is over the cap")
    if not decision["reasons"]:
        decision["verdict"] = "kept"
    return decision
