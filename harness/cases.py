"""The fixed inputs of a target."""

import json
from dataclasses import asdict, dataclass

GROUPS = ("practice", "hidden")


@dataclass(frozen=True)
class Case:
    id: str
    prompt: str
    seed: int
    width: int
    height: int
    group: str  # "practice": the agent sees it. "hidden": the agent never sees it.
    kind: str = "1"  # the kind of input: one image size with one prompt length

    def __post_init__(self):
        if self.group not in GROUPS:
            raise ValueError(f"{self.id}: group must be one of {GROUPS}")


def loads(text: str) -> list[Case]:
    cases = [Case(**item) for item in json.loads(text)]
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("case ids must be unique")
    return cases


def dumps(cases: list[Case]) -> str:
    return json.dumps([asdict(case) for case in cases], indent=2, ensure_ascii=False) + "\n"
