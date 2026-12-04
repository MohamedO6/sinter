"""Writes the cases of Ergo: one practice case for each kind of workload to cases/practice.json, and one hidden case
for each to the store. See `targets/shared/make_cases.py` for the commands and what a kind is.

  python -m targets.ergo.make_cases [again | table] [--new-practice]
"""

from targets.shared import make_cases

TARGET = "ergo"

KINDS = [
    ("1", 1, 256, 48, "One short request with a long answer. The window of 512 tokens is never full."),
    ("2", 1, 2048, 32, "One request with a mid-size context."),
    ("3", 1, 8192, 16, "One long context: the global layer attends to 8,192 tokens and the local one to 512."),
    ("4", 8, 512, 24, "Eight requests whose prompts fill the window, so that each decode step moves it."),
    ("5", 8, 2048, 16, "Eight mid-size requests: a prefill of 16,384 tokens."),
    ("6", 8, 4096, 16, "Eight long requests: a prefill of 32,768 tokens, the largest of the set."),
    ("7", 32, 512, 16, "A batch of 32, where decode reads many experts per step."),
]


def draw():
    return make_cases.draw(KINDS)


def table() -> str:
    return make_cases.table(KINDS)


if __name__ == "__main__":
    make_cases.main(TARGET, KINDS)
