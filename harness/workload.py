"""The cases of a target."""

from harness.adapter import TARGETS
from harness.cases import Case, loads


def practice_cases(target: str) -> list[Case]:
    return loads((TARGETS / target / "cases" / "practice.json").read_text())
