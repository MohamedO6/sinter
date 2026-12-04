"""The command of each target's `make_cases.py`: it writes the practice cases to `cases/practice.json` and the hidden
cases to the store, at `targets/<target>/kinds/hidden.json`."""

import argparse

from harness.adapter import TARGETS
from harness.cases import dumps
from harness.config import load_env, store_uri
from harness.store import open_store


def main(target: str, draw, table: str, argv: list[str] | None = None, again: bool = False) -> None:
    """``draw()`` draws a practice case and a hidden case of each kind. ``table`` is the table of the kinds, for
    README.md. ``again`` offers the command that draws new cases in place of the cases that exist."""
    parser = argparse.ArgumentParser(prog=f"python -m targets.{target}.make_cases")
    commands = ["table", "again"] if again else ["table"]
    parser.add_argument("command", nargs="?", choices=commands,
                        help="table: print the table of the kinds" + ("; again: draw new cases in place of "
                                                                      "the cases that exist" if again else ""))
    args = parser.parse_args(argv)
    if args.command == "table":
        print(table)
        return
    hidden_key = f"targets/{target}/kinds/hidden.json"
    load_env()
    store = open_store(store_uri())
    if store.exists(hidden_key) and args.command != "again":
        raise SystemExit("The hidden cases exist. The originals belong to them, so they are made once."
                         + (" 'again' draws new ones, whose originals are made anew." if again else ""))
    cases = draw()
    practice = TARGETS / target / "cases" / "practice.json"
    practice.parent.mkdir(exist_ok=True)
    practice.write_text(dumps([case for case in cases if case.group == "practice"]))
    store.put(hidden_key, dumps([case for case in cases if case.group == "hidden"]).encode())
    print(f"wrote {practice} and {hidden_key}")
