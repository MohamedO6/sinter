"""Writes one practice case for each kind of workload of a language model to its cases/practice.json, and one hidden
case for each to the store. A model's `make_cases.py` names its kinds and calls `main`:

  python -m targets.<model>.make_cases          the cases
  python -m targets.<model>.make_cases again    new seeds for every case, in place of the cases that exist
  python -m targets.<model>.make_cases table    the table of the kinds, for README.md

A kind is one batch size with one prompt length and one number of new tokens: (kind, batch, prompt tokens, new
tokens, why the kind is in the set). A case differs from the other case of its kind only in its seed, which picks where
each request starts in the text (see `llm.Workload`). The seeds are drawn at random, and the hidden ones are never
printed, so no person and no agent has seen the hidden workloads.
"""

import secrets

from harness.cases import Case
from targets.shared import command

Kind = tuple[str, int, int, int, str]


def draw(kinds: list[Kind]) -> list[Case]:
    cases = []
    for group in ("practice", "hidden"):
        for kind, batch, prompt, new, _ in kinds:
            cases.append(Case(f"{group[0]}{int(kind):02d}", "", secrets.randbelow(2**32), group, kind,
                              {"batch": batch, "prompt_tokens": prompt, "new_tokens": new}))
    return cases


def table(kinds: list[Kind]) -> str:
    lines = ["| Kind | Batch | Prompt tokens | New tokens | Why |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {kind} | {batch} | {prompt:,} | {new} | {why} |" for kind, batch, prompt, new, why in kinds]
    return "\n".join(lines)


def main(target: str, kinds: list[Kind], argv: list[str] | None = None) -> None:
    command.main(target, lambda: draw(kinds), table(kinds), argv, again=True)
