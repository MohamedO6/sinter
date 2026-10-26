"""`bench search`: propose a change, run it paired against the incumbent on one host, and keep it if it wins.

The proposer only returns a point in the search space. The workloads, the evaluator, and the baseline are fixed by the
search config, and every verdict is recomputed from the raw run files.
"""

from __future__ import annotations

import json
import random
import subprocess
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from bench import analysis, jobs, promote
from bench import config as cfg

Point = dict[str, Any]


@dataclass
class Proposal:
    point: Point  # a value for space keys; a key that is left out keeps the experiment's value
    hypothesis: str | None = None
    meta: dict[str, Any] = field(default_factory=dict)


def point_key(point: Point) -> str:
    return json.dumps(point, sort_keys=True)


def to_sets(point: Point) -> list[str]:
    return [f"{k}={json.dumps(v)}" for k, v in sorted(point.items())]


class RandomProposer:
    def __init__(self, space: dict[str, list[Any]], seed: int):
        self.space = space
        self.rng = random.Random(seed)

    def propose(self, incumbent: Point, seen: dict[str, Any]) -> Proposal | None:
        for _ in range(1000):
            point = {k: self.rng.choice(v) for k, v in self.space.items()}
            if point_key(point) not in seen:
                return Proposal(point)
        return None

    def observe(self, proposal: Proposal, score: float | None, verdict: str) -> None:
        pass


class TpeProposer:
    """Optuna's TPE over the index of each value, so any value type works. `score` is relative to the experiment."""

    def __init__(self, space: dict[str, list[Any]], seed: int):
        import optuna

        optuna.logging.set_verbosity(optuna.logging.WARNING)
        self.space = space
        self.optuna = optuna
        self.study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))

    def propose(self, incumbent: Point, seen: dict[str, Any]) -> Proposal | None:
        for _ in range(100):
            trial = self.study.ask()
            point = {k: v[trial.suggest_categorical(k, list(range(len(v))))] for k, v in self.space.items()}
            if point_key(point) not in seen:
                return Proposal(point, meta={"trial": trial})
            self._tell(trial, seen[point_key(point)])
        return None

    def observe(self, proposal: Proposal, score: float | None, verdict: str) -> None:
        self._tell(proposal.meta["trial"], score)

    def skip(self, proposal: Proposal) -> None:
        self.study.tell(proposal.meta["trial"], state=self.optuna.trial.TrialState.PRUNED)

    def _tell(self, trial: Any, score: float | None) -> None:
        if score is None:
            self.study.tell(trial, state=self.optuna.trial.TrialState.FAIL)
        else:
            self.study.tell(trial, score)


LESSONS = Path(__file__).resolve().parent.parent / promote.LESSONS
USD_PER_MTOK = {"claude-opus-5-5": (4.0, 20.0), "claude-sonnet-5-5": (2.0, 10.0), "claude-fable-5-1": (10.0, 50.0)}

SYSTEM = """You tune the serving config of a vLLM deployment. Each turn you propose one change to the incumbent \
config: one key of the search space set to one of its allowed values. A harness then runs the incumbent and your \
candidate on the same GPU host, in alternating rounds, and compares throughput, latency SLOs, and eval scores. \
A candidate that wins becomes the new incumbent. You cannot change the workloads, the evaluator, or the baseline; \
you only choose the next change.

Prefer changes with a clear mechanism, and state it in the hypothesis in one sentence. Do not repeat a point that \
was already tried. Choose action "stop" when no remaining change is likely to help.

Lessons from earlier work:

{lessons}"""

SCHEMA = {
    "type": "object",
    "properties": {
        "action": {"type": "string", "enum": ["change", "stop"]},
        "key": {"type": "string"},
        "value_index": {"type": "integer"},
        "hypothesis": {"type": "string"},
    },
    "required": ["action", "key", "value_index", "hypothesis"],
    "additionalProperties": False,
}


class LlmProposer:
    """Claude proposes one change to the incumbent at a time, as structured JSON.

    It sees the search space, the incumbent, the lessons skill, and a terse history: each point with its verdict and
    score, but no rejection reasons, so it gets no detail to game. An invalid choice gets a one-line note and a retry.
    """

    def __init__(self, space: dict[str, list[Any]], model: str, client: Any = None, lessons: Path = LESSONS):
        if client is None:
            import anthropic

            client = anthropic.Anthropic()
        self.space = space
        self.model = model
        self.client = client
        self.system = SYSTEM.format(lessons=lessons.read_text() if lessons.exists() else "(none)")
        self.history: list[dict[str, Any]] = []
        self.usage = {"calls": 0, "input_tokens": 0, "output_tokens": 0, "usd": 0.0}

    def _prompt(self, incumbent: Point, notes: list[str]) -> str:
        space = "\n".join(f"- {k}: " + ", ".join(f"[{i}] {json.dumps(v)}" for i, v in enumerate(vals))
                          for k, vals in self.space.items())
        history = "\n".join(json.dumps(h) for h in self.history) or "(none yet)"
        lines = [f"Search space (key: [index] value):\n{space}",
                 f"Incumbent (keys not listed keep the experiment's value): {json.dumps(incumbent)}",
                 f"Tried so far (point, verdict, score relative to the experiment):\n{history}"]
        if notes:
            lines.append("Your last choice was invalid: " + " ".join(notes))
        return "\n\n".join(lines)

    def _ask(self, incumbent: Point, notes: list[str]) -> dict[str, Any] | None:
        response = self.client.beta.messages.create(
            model=self.model,
            max_tokens=16000,
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            cache_control={"type": "ephemeral"},
            output_config={"effort": "high", "format": {"type": "json_schema", "schema": SCHEMA}},
            system=self.system,
            messages=[{"role": "user", "content": self._prompt(incumbent, notes)}],
        )
        # A fallback can serve the request with another model, so price by the model that answered.
        price_in, price_out = USD_PER_MTOK.get(getattr(response, "model", None) or self.model, (0.0, 0.0))
        self.usage["calls"] += 1
        self.usage["input_tokens"] += response.usage.input_tokens
        self.usage["output_tokens"] += response.usage.output_tokens
        self.usage["usd"] += (response.usage.input_tokens * price_in + response.usage.output_tokens * price_out) / 1e6
        if response.stop_reason == "refusal":
            return None
        text = next((b.text for b in response.content if b.type == "text"), None)
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:  # for example cut off at max_tokens
            return {"action": "invalid"}

    def propose(self, incumbent: Point, seen: dict[str, Any]) -> Proposal | None:
        notes: list[str] = []
        for _ in range(3):
            choice = self._ask(incumbent, notes)
            if choice is None or choice["action"] == "stop":
                return None
            key, i = choice.get("key"), choice.get("value_index")
            if choice["action"] != "change":
                notes = ["The answer was not valid JSON for the schema."]
            elif key not in self.space:
                notes = [f"{key!r} is not a key of the search space."]
            elif not isinstance(i, int) or not 0 <= i < len(self.space[key]):
                notes = [f"{key} has no value index {i}."]
            elif point_key({**incumbent, key: self.space[key][i]}) in seen:
                notes = [f"{key}={json.dumps(self.space[key][i])} was already tried from this incumbent."]
            else:
                return Proposal({**incumbent, key: self.space[key][i]}, choice["hypothesis"])
        return None

    def observe(self, proposal: Proposal, score: float | None, verdict: str) -> None:
        self.history.append({"point": proposal.point, "verdict": verdict,
                             "score": round(score, 4) if score is not None else None})


class ScreenedProposer:
    """Draws a pool of proposals, ranks them with an external predictor, and hands out the best ones first."""

    def __init__(self, inner: Any, screen: cfg.Screen, experiment_path: Path):
        self.inner = inner
        self.screen = screen
        self.experiment_path = experiment_path
        self.queue: list[Proposal] = []
        self.screened: list[dict[str, Any]] = []  # every predicted point, for the ledger

    def predict(self, proposals: list[Proposal]) -> list[float | None]:
        candidates = [{"point": p.point, "config": cfg.resolve(self.experiment_path, to_sets(p.point))[0].model_dump()}
                      for p in proposals]
        out = subprocess.run(self.screen.command, input=json.dumps({"candidates": candidates}), capture_output=True,
                             text=True, check=True).stdout
        scores = json.loads(out)
        if len(scores) != len(proposals):
            raise ValueError(f"screen returned {len(scores)} scores for {len(proposals)} candidates")
        return scores

    def propose(self, incumbent: Point, seen: dict[str, Any]) -> Proposal | None:
        if not self.queue:
            pool: list[Proposal] = []
            drawn = dict(seen)
            while len(pool) < self.screen.pool:
                p = self.inner.propose(incumbent, drawn)
                if p is None:
                    break
                drawn[point_key(p.point)] = None
                pool.append(p)
            if not pool:
                return None
            scores = self.predict(pool)
            self.screened += [{"point": p.point, "predicted": s} for p, s in zip(pool, scores)]
            known = sorted((x for x in zip(scores, range(len(pool))) if x[0] is not None), reverse=True)
            keep = {i for _, i in known[:self.screen.keep]} | {i for i, s in enumerate(scores) if s is None}
            self.queue = [p for i, p in enumerate(pool) if i in keep]
            for i, p in enumerate(pool):
                if i not in keep and hasattr(self.inner, "skip"):
                    self.inner.skip(p)
        return self.queue.pop(0)

    def observe(self, proposal: Proposal, score: float | None, verdict: str) -> None:
        self.inner.observe(proposal, score, verdict)


def make_proposer(search: cfg.Search, experiment_path: Path | None = None) -> Any:
    if search.screen:
        inner = {"random": RandomProposer, "tpe": TpeProposer}[search.proposer](search.space, search.seed)
        return ScreenedProposer(inner, search.screen, experiment_path)
    if search.proposer == "llm":
        return LlmProposer(search.space, search.llm_model)
    return {"random": RandomProposer, "tpe": TpeProposer}[search.proposer](search.space, search.seed)


def relative_score(base: analysis.Run, cand: analysis.Run, objective: cfg.Objective) -> float | None:
    """How much better the candidate's goodput is than its baseline's, as a ratio. None if the candidate has no
    feasible level. When only the baseline has none, it is compared at the candidate's best level."""
    base_stats = analysis.run_stats(base, objective)
    c = analysis.best_feasible(analysis.run_stats(cand, objective), objective)
    if not c or not c.mean:
        return None
    b = analysis.best_feasible(base_stats, objective) or base_stats.get(c.concurrency)
    if not b or not b.mean:
        return None
    return c.mean / b.mean if objective.direction == "maximize" else b.mean / c.mean


class Searcher:
    def __init__(self, search: cfg.Search, experiment_path: Path, store: analysis.Store,
                 launch: Callable[[dict[str, Any]], int], search_id: str | None = None, proposer: Any = None):
        self.search = search
        self.experiment_path = experiment_path
        self.store = store
        self.launch = launch
        self.search_id = search_id or f"{datetime.now(timezone.utc):%Y%m%d-%H%M%S}-{search.name}"
        self.proposer = proposer or make_proposer(search, experiment_path)
        self.ledger: list[dict[str, Any]] = []
        self.incumbent: Point = {}
        self.incumbent_score = 1.0  # goodput relative to the experiment with no changes
        self.incumbent_run_id: str | None = None
        self.gpu_hours = 0.0

    def make_pair(self, base: Point, cand: Point, hypothesis: str | None, extra_sets: list[str] = [],
                  holdout: str | None = None) -> dict[str, Any]:
        """A holdout pair re-tests a candidate, so its runs are not lineage children of the incumbent."""
        now = datetime.now(timezone.utc)
        tags = ["search", self.search.name, *self.search.tags]

        def job(point: Point, **lineage: Any) -> dict[str, Any]:
            built = jobs.build_job(self.experiment_path, [*to_sets(point), *extra_sets], tags, now=now, **lineage)
            return {**built, "search_id": self.search_id, **({"holdout": holdout} if holdout else {})}

        lineage = {} if holdout else {"parent": self.incumbent_run_id, "hypothesis": hypothesis}
        return jobs.build_pair(job(base), job(cand, **lineage))

    def evaluate(self, base: Point, cand: Point, hypothesis: str | None, extra_sets: list[str] = [],
                 holdout: str | None = None) -> tuple[analysis.Comparison, analysis.Run | None, analysis.Run | None]:
        """Run one pair and compare it. The runs are None when a manifest is missing."""
        pair = self.make_pair(base, cand, hypothesis, extra_sets, holdout)
        self.launch(pair)
        try:
            b, c = (analysis.load_run(self.store, j["run_id"]) for j in pair["runs"])
        except FileNotFoundError as e:
            return analysis.Comparison([], "incomparable", [str(e)]), None, None
        self.gpu_hours += sum((r.manifest.get("cost") or {}).get("gpu_hours", 0.0) for r in (b, c))
        return analysis.compare(b, c, c.objective), b, c

    def step(self, seen: dict[str, Any]) -> bool:
        """Propose and evaluate one candidate. Returns False when the proposer has nothing left."""
        proposal = self.proposer.propose(self.incumbent, seen)
        if proposal is None:
            return False
        point = proposal.point
        result, base, cand = self.evaluate(self.incumbent, point, proposal.hypothesis)
        entry: dict[str, Any] = {
            "i": len(self.ledger), "point": point, "hypothesis": proposal.hypothesis, "incumbent": self.incumbent,
            "base_run_id": base.run_id if base else None, "cand_run_id": cand.run_id if cand else None,
            "verdict": result.verdict, "reasons": result.reasons, "accepted": False, "score": None,
        }
        if cand and cand.manifest.get("status") == "failed":
            entry["failure"] = cand.manifest.get("failure")
        score = None
        if base and cand:
            ratio = relative_score(base, cand, cand.objective)
            score = self.incumbent_score * ratio if ratio is not None else None
            entry["score"] = score
        if result.verdict == "win":
            entry["holdouts"] = self.check_holdouts(point, proposal.hypothesis)
            entry["accepted"] = all(h["verdict"] == "win" if h["workload"] == "confirm" else h["verdict"] in ("win", "tie")
                                    for h in entry["holdouts"])
        if entry["accepted"]:
            self.incumbent, self.incumbent_run_id = point, cand.run_id
            self.incumbent_score = score if score is not None else self.incumbent_score
        if base and cand:
            analysis.record_outcome(self.store, cand, base, result, decided_by=f"bench search {self.search_id}",
                                    search_id=self.search_id, accepted=entry["accepted"])
        seen[point_key(point)] = score
        self.proposer.observe(proposal, score, result.verdict)
        self.ledger.append(entry)
        self.save()
        return True

    def check_holdouts(self, point: Point, hypothesis: str | None) -> list[dict[str, Any]]:
        """Pair the winner against the incumbent on unseen prompts, where it must win again, and on each holdout
        workload, where it must not lose."""
        workloads = [*([None] if self.search.confirm else []), *self.search.holdout_workloads]
        out = []
        for workload in workloads:
            extra = [f"workload.seed={self.search.holdout_seed}"]
            if workload:
                extra.append(f"experiment.workload={workload}")
            result, base, cand = self.evaluate(self.incumbent, point, hypothesis, extra, workload or "confirm")
            if base and cand:
                analysis.record_outcome(self.store, cand, base, result, decided_by=f"bench search {self.search_id}",
                                        search_id=self.search_id, holdout=workload or "confirm")
            out.append({"workload": workload or "confirm", "verdict": result.verdict, "reasons": result.reasons,
                        "base_run_id": base.run_id if base else None, "cand_run_id": cand.run_id if cand else None})
        return out

    def run(self) -> dict[str, Any]:
        seen: dict[str, Any] = {point_key({}): 1.0}
        while len(self.ledger) < self.search.max_candidates and self.gpu_hours < self.search.budget_gpu_hours:
            if not self.step(seen):
                break
        return self.save(final=True)

    def save(self, final: bool = False) -> dict[str, Any]:
        summary = {
            "search_id": self.search_id, "search": self.search.model_dump(), "done": final,
            "incumbent": self.incumbent, "incumbent_run_id": self.incumbent_run_id,
            "incumbent_score": self.incumbent_score, "gpu_hours": round(self.gpu_hours, 4),
            "candidates": len(self.ledger), "accepted": sum(e["accepted"] for e in self.ledger),
            "llm": getattr(self.proposer, "usage", None),
            "screened": getattr(self.proposer, "screened", None),
        }
        prefix = f"searches/{self.search_id}/"
        self.store.write(prefix + "ledger.json", json.dumps(self.ledger, indent=2, default=str).encode())
        self.store.write(prefix + "summary.json", json.dumps(summary, indent=2).encode())
        return summary
