"""The command of each target's `make_cases.py`: it puts the hidden cases in the store, at
`targets/<target>/kinds/hidden.json`, one for each kind of the practice cases in `cases/practice.json`.

The practice cases are fixed: they are in git, and the command keeps them. It draws them only when the file is
missing or with `--new-practice`. So each store gets its own hidden cases, of the same kinds as the practice ones.
"""

import argparse
import json

from harness.adapter import TARGETS
from harness.cases import GROUPS, Case, dumps, loads
from harness.config import load_env, store_uri
from harness.runners import confirm
from harness.store import open_store


def main(target: str, draw, table: str, argv: list[str] | None = None, again: bool = False,
         modal: str | None = None) -> None:
    """``draw(groups)`` draws a case of each kind in each of ``groups``. ``table`` is the table of the kinds, for
    README.md. ``again`` offers the command that draws new hidden cases in place of those in the store. ``modal`` says
    what the paid Modal CPU sandbox that ``draw`` starts is for: the command asks first, unless given ``--yes``."""
    parser = argparse.ArgumentParser(prog=f"python -m targets.{target}.make_cases")
    commands = ["table", "again"] if again else ["table"]
    parser.add_argument("command", nargs="?", choices=commands,
                        help="table: print the table of the kinds" + ("; again: draw new hidden cases in place of "
                                                                      "those in the store" if again else ""))
    parser.add_argument("--new-practice", action="store_true",
                        help="draw new practice cases too, in place of cases/practice.json")
    if modal:
        parser.add_argument("--yes", action="store_true", help="start the paid Modal CPU sandbox without asking")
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
    path = TARGETS / target / "cases" / "practice.json"
    keep = path.exists() and not args.new_practice
    practice = loads(path.read_text()) if keep else []
    if modal:
        confirm(None, args.yes, modal)
    cases = practice + draw(("hidden",) if keep else GROUPS)
    check(cases)
    if not keep:
        path.parent.mkdir(exist_ok=True)
        path.write_text(dumps([case for case in cases if case.group == "practice"]))
    store.put(hidden_key, dumps([case for case in cases if case.group == "hidden"]).encode())
    print(f"{'kept' if keep else 'wrote'} {path} and wrote {hidden_key}")


def check(cases: list[Case]) -> None:
    """Stops unless each kind has one practice case and one hidden case with the same parameters, and no hidden prompt
    is a practice prompt."""
    practice, hidden = ([(case.kind, json.dumps(case.params, sort_keys=True)) for case in cases if case.group == group]
                        for group in GROUPS)
    if sorted(practice) != sorted(hidden) or len(set(hidden)) != len(hidden):
        raise SystemExit("The kinds of cases/practice.json are not those of make_cases.py. --new-practice draws new "
                         "practice cases of its kinds.")
    if {case.prompt for case in cases if case.group == "practice" and case.prompt} & \
            {case.prompt for case in cases if case.group == "hidden"}:
        raise SystemExit("A hidden prompt is a practice prompt. Run it again.")
