"""Writes the practice cases to cases/practice.json and the hidden cases to the store.

  python -m targets.flux3_klein.make_cases

The cases are drawn at random, and the hidden ones are never printed. So no person and no agent has seen them.
The prompts do not need to be good. They need to differ in what a lossy change damages: lettering, faces, fine
texture and flat color.
"""

import secrets
from pathlib import Path

from harness.cases import Case, dumps
from harness.config import load_env, store_uri
from harness.store import open_store

PRIMARY, GUARD = (1024, 1024), (1344, 768)
COUNTS = {"practice": (7, 1), "hidden": (16, 2)}  # primary cases, guard cases
HIDDEN_KEY = "targets/flux3_klein/hidden.json"

WORDS = ["OPEN", "LATE", "FRESH", "NORTH", "QUIET", "HARBOR", "SALT", "EMBER", "ORCHARD", "TIDE", "PAPER", "LUCKY"]
SURFACES = ["a hand-painted shop sign", "a neon sign in a window", "a letterpress poster", "a chalkboard menu",
            "an enamel street sign", "a stamped metal plate", "a cereal box", "a paperback book cover"]
PEOPLE = ["an old fisherman", "a young woman with freckles", "a man with a grey beard", "a girl with braided hair",
          "a woman in her sixties with silver hair", "a boy with a gap in his teeth", "a welder with a lifted mask",
          "a violinist with closed eyes"]
MATERIALS = ["knitted wool", "wet moss on bark", "cracked dry clay", "woven rattan", "frost on a window",
             "rusted iron with flaking paint", "a peacock feather", "raw silk", "coarse sea salt", "brushed aluminium"]
OBJECTS = ["a teapot", "a bicycle", "a lighthouse", "a cactus in a pot", "a pair of scissors", "a sailboat",
           "a desk lamp", "a rocket", "an umbrella", "a fox"]
COLORS = ["mustard yellow", "teal", "coral", "pale pink", "navy blue", "mint green", "cream", "brick red"]
LIGHT = ["in soft window light", "at golden hour", "under an overcast sky", "lit by one bare bulb",
         "in hard noon sun", "in blue evening light"]
PLACES = ["on a brick wall", "in a rainy street at night", "on a wooden table", "in a quiet workshop",
          "against a white tiled wall", "in a market stall"]
EXTRA = ["The depth of field is shallow and the background falls away into soft blur.",
         "Small scratches, dust and fingerprints are visible on every surface.",
         "The colors are muted, with deep shadows and a slight film grain.",
         "The composition is centered and symmetrical, with wide margins on every side.",
         "Fine threads, pores and tiny hairs are sharp and clearly resolved.",
         "A second, smaller light source adds a thin warm rim on one edge."]


def prompt(kind: int, pick) -> str:
    if kind == 0:
        text = f'{pick(SURFACES)} with the words "{pick(WORDS)} {pick(WORDS)}" in bold letters, {pick(PLACES)}'
    elif kind == 1:
        text = f"a close portrait photo of {pick(PEOPLE)}, {pick(LIGHT)}, 85mm lens"
    elif kind == 2:
        text = f"a macro photo of {pick(MATERIALS)}, {pick(LIGHT)}"
    else:
        text = f"a flat vector illustration of {pick(OBJECTS)} on a plain {pick(COLORS)} background, three colors"
    if pick([True, False, False]):  # one prompt in three is long, so that the text length differs between cases
        text += ". " + " ".join(secrets.SystemRandom().sample(EXTRA, 4))
    return text


def draw(group: str) -> list[Case]:
    pick = secrets.choice
    primary, guard = COUNTS[group]
    cases = []
    for index in range(primary + guard):
        width, height = PRIMARY if index < primary else GUARD
        cases.append(Case(f"{group[0]}{index:02d}", prompt(index % 4, pick), secrets.randbelow(2**32), width, height,
                          group, guard=index >= primary))
    return cases


def main() -> None:
    load_env()
    store = open_store(store_uri())
    practice = Path(__file__).parent / "cases" / "practice.json"
    if practice.exists() or store.exists(HIDDEN_KEY):
        raise SystemExit("The cases exist. The original images belong to them, so they are made once.")
    practice.write_text(dumps(draw("practice")))
    store.put(HIDDEN_KEY, dumps(draw("hidden")).encode())
    print(f"wrote {practice} and {HIDDEN_KEY}")


if __name__ == "__main__":
    main()
