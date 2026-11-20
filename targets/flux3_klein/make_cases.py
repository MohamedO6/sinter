"""Writes the practice cases to cases/practice.json and the hidden cases to the store.

  python -m targets.flux3_klein.make_cases        the practice cases and the hidden cases
  python -m targets.flux3_klein.make_cases wild   the wild cases: the sizes and prompt lengths of real requests

The cases are drawn at random, and the hidden ones are never printed. So no person and no agent has seen them.
The prompts do not need to be good. They need to differ in what a lossy change damages: lettering, faces, fine
texture and flat color.
"""

import secrets
import sys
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


# The wild cases: image sizes and prompt lengths in the shares that real requests have. README.md of this target
# gives the sources. Each size is (width, height, share of requests).
WILD_KEY = "targets/flux3_klein/wild.json"
WILD_SIZES = [(1024, 1024, 0.62), (832, 1248, 0.07), (896, 1152, 0.06), (1248, 832, 0.045), (1344, 768, 0.035),
              (1456, 720, 0.035), (1152, 896, 0.03), (512, 512, 0.03), (768, 1344, 0.015), (768, 768, 0.015),
              (720, 1456, 0.01), (1568, 672, 0.01), (1536, 1536, 0.01), (1920, 1088, 0.01), (2048, 2048, 0.005)]
# Each length is (sentences added to the base prompt, share of requests, how many of the sizes get it, in the order
# of WILD_SIZES). About 15, 40, 90 and 200 words.
WILD_LENGTHS = {"short": (0, 0.60, len(WILD_SIZES)), "medium": (2, 0.32, 6), "long": (6, 0.07, 3),
                "caption": (16, 0.01, 1)}
MORE = ["The surface under the subject is worn, with faint rings and a few shallow dents.",
        "A thin haze softens everything that is far from the lens.",
        "The palette stays within two neighbouring hues and one accent.",
        "Every edge of the subject is crisp, and no part of it is cut off by the frame.",
        "Reflections show the shape of a window that is out of view.",
        "The shadows are long and fall toward the lower left corner.",
        "Tiny specks float in the air and catch the light.",
        "The background is a single plain tone with a slow gradient from top to bottom.",
        "There is no text, no watermark and no border anywhere in the picture.",
        "The image is finished and detailed, as a careful photographer or illustrator would deliver it."]


def wild_prompt(kind: int, sentences: int) -> str:
    """A prompt with a set number of sentences after the base, so that its length is known."""
    base = prompt(kind, secrets.choice).split(". ")[0]
    extra = secrets.SystemRandom().sample(EXTRA + MORE, sentences)
    return base + (". " + " ".join(extra) if extra else "")


def draw_wild() -> list[Case]:
    """Two cases for each pair of size and length: one that warms the shape, and one that is timed."""
    cases, index = [], 0
    for position, (width, height, size_share) in enumerate(WILD_SIZES):
        lengths = [name for name, (_, _, sizes) in WILD_LENGTHS.items() if position < sizes]
        total = sum(WILD_LENGTHS[name][1] for name in lengths)
        for name in lengths:
            text = wild_prompt(index % 4, WILD_LENGTHS[name][0])
            share = size_share * WILD_LENGTHS[name][1] / total
            for warm in (True, False):
                cases.append(Case(f"w{index:02d}{'a' if warm else 'b'}", text, secrets.randbelow(2**32), width, height,
                                  "hidden", warm=warm, weight=0.0 if warm else round(share, 5)))
            index += 1
    return cases


def main() -> None:
    load_env()
    store = open_store(store_uri())
    if sys.argv[1:] == ["wild"]:
        if store.exists(WILD_KEY):
            raise SystemExit("The wild cases exist. The original images belong to them, so they are made once.")
        cases = draw_wild()
        store.put(WILD_KEY, dumps(cases).encode())
        print(f"wrote {len(cases)} cases to {WILD_KEY}")
        return
    practice = Path(__file__).parent / "cases" / "practice.json"
    if practice.exists() or store.exists(HIDDEN_KEY):
        raise SystemExit("The cases exist. The original images belong to them, so they are made once.")
    practice.write_text(dumps(draw("practice")))
    store.put(HIDDEN_KEY, dumps(draw("hidden")).encode())
    print(f"wrote {practice} and {HIDDEN_KEY}")


if __name__ == "__main__":
    main()
