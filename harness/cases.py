"""The fixed inputs of a target."""

import json
import math
from dataclasses import dataclass, field

GROUPS = ("practice", "hidden")
FIELDS = ("id", "prompt", "seed", "group", "kind")  # the fields that every case has; the rest are its parameters


@dataclass(frozen=True)
class Case:
    """One input. ``params`` are the target's own, such as the width and the height of an image, or the batch and
    the token counts of a language model. In JSON they sit next to the other fields."""

    id: str
    prompt: str
    seed: int
    group: str  # "practice": the agent sees it. "hidden": the agent never sees it.
    kind: str = "1"  # the kind of input: one value of the parameters with one prompt length
    params: dict = field(default_factory=dict, hash=False)

    def __post_init__(self):
        if self.group not in GROUPS:
            raise ValueError(f"{self.id}: group must be one of {GROUPS}")

    @classmethod
    def of(cls, fields: dict) -> "Case":
        """The case of its JSON form."""
        return cls(**{name: value for name, value in fields.items() if name in FIELDS},
                   params={name: value for name, value in fields.items() if name not in FIELDS})

    def fields(self) -> dict:
        """The JSON form: the parameters next to the other fields."""
        return {"id": self.id, "prompt": self.prompt, "seed": self.seed, **self.params, "group": self.group,
                "kind": self.kind}

    @property
    def size(self) -> float:
        """The product of the numeric parameters: the pixels of an image, a rough measure of the work of a case."""
        return math.prod(value for value in self.params.values() if isinstance(value, (int, float)))

    @property
    def label(self) -> str:
        return label(self.params)


def label(params: dict) -> str:
    """The parameters of a case in a few characters, such as 1024x768."""
    return "x".join(str(value) for value in params.values())


def loads(text: str) -> list[Case]:
    cases = [Case.of(item) for item in json.loads(text)]
    ids = [case.id for case in cases]
    if len(set(ids)) != len(ids):
        raise ValueError("case ids must be unique")
    return cases


def dumps(cases: list[Case]) -> str:
    return json.dumps([case.fields() for case in cases], indent=2, ensure_ascii=False) + "\n"
