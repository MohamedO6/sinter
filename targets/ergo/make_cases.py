"""Writes one practice case for each kind of workload to cases/practice.json, and one hidden case for each to the
store.

  python -m targets.ergo.make_cases          the cases
  python -m targets.ergo.make_cases again    new seeds for every case, in place of the cases that exist
  python -m targets.ergo.make_cases table    the table of the kinds, for README.md

A kind is one batch size with one prompt length and one number of new tokens. A case differs from the other case of
its kind only in its seed, which picks where each request starts in the text (see workload.py). The seeds are drawn at
random, and the hidden ones are never printed, so no person and no agent has seen the hidden workloads.
"""

import secrets
import sys
from pathlib import Path

from harness.cases import Case, dumps
from harness.config import load_env, store_uri
from harness.store import open_store

TARGET = "ergo"
HIDDEN_KEY = f"targets/{TARGET}/kinds/hidden.json"

# (kind, batch, prompt tokens, new tokens, why the kind is in the set)
KINDS = [
    ("1", 1, 256, 48, "One short request with a long answer. The window of 512 tokens is never full."),
    ("2", 1, 2048, 32, "One request with a mid-size context."),
    ("3", 1, 8192, 16, "One long context: the global layer attends to 8,192 tokens and the local one to 512."),
    ("4", 8, 512, 24, "Eight requests whose prompts fill the window, so that each decode step moves it."),
    ("5", 8, 2048, 16, "Eight mid-size requests: a prefill of 16,384 tokens."),
    ("6", 8, 4096, 16, "Eight long requests: a prefill of 32,768 tokens, the largest of the set."),
    ("7", 32, 512, 16, "A batch of 32, where decode reads many experts per step."),
]


def draw() -> list[Case]:
    cases = []
    for group in ("practice", "hidden"):
        for kind, batch, prompt, new, _ in KINDS:
            cases.append(Case(f"{group[0]}{int(kind):02d}", "", secrets.randbelow(2**32), group, kind,
                              {"batch": batch, "prompt_tokens": prompt, "new_tokens": new}))
    return cases


def table() -> str:
    lines = ["| Kind | Batch | Prompt tokens | New tokens | Why |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {kind} | {batch} | {prompt:,} | {new} | {why} |" for kind, batch, prompt, new, why in KINDS]
    return "\n".join(lines)


def main() -> None:
    if sys.argv[1:] == ["table"]:
        print(table())
        return
    load_env()
    store = open_store(store_uri())
    if store.exists(HIDDEN_KEY) and sys.argv[1:] != ["again"]:
        raise SystemExit("The cases exist. The originals belong to them, so they are made once. 'again' draws new "
                         "seeds, whose originals are made anew.")
    cases = draw()
    practice = Path(__file__).parent / "cases" / "practice.json"
    practice.write_text(dumps([case for case in cases if case.group == "practice"]))
    store.put(HIDDEN_KEY, dumps([case for case in cases if case.group == "hidden"]).encode())
    print(f"wrote {practice} and {HIDDEN_KEY}")


if __name__ == "__main__":
    main()
