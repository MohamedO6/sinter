"""Writes one practice case for each kind of input to cases/practice.json, and one hidden case for each to the store.

  python -m targets.flux3_klein.make_cases          the cases; it counts the tokens in a Modal CPU sandbox
  python -m targets.flux3_klein.make_cases table    the table of the kinds, for README.md

A kind is one image size with one text length. The text length is the number of tokens after the text encoder has
padded the prompt to a multiple of 80. So each prompt is fitted with the model's own tokenizer.

The cases are drawn at random, and the hidden ones are never printed. So no person and no agent has seen them.
The prompts do not need to be good. They need to differ in what a lossy change damages: lettering, faces, fine
texture and flat color.
"""

import json
import secrets
import sys
from pathlib import Path

from harness.cases import Case, dumps
from harness.config import load_env, store_uri
from harness.store import open_store

HIDDEN_KEY = "targets/flux3_klein/kinds/hidden.json"
PAD = 80  # the text encoder pads the tokens of a prompt to a multiple of this

# (kind, width, height, text tokens, why the kind is in the set). The shares of posts are from README.md.
KINDS = [
    ("1", 1024, 1024, 80, "The square default. 4096 image tokens, a multiple of 128."),
    ("2", 1344, 768, 80, "The most common 16:9 size. 4032 image tokens."),
    ("3", 768, 1344, 80, "Kind 2 rotated: the same token count on another grid. 2% of posts."),
    ("4", 896, 1152, 80, "A third grid, 56 x 72, with 4032 image tokens. 3% of posts."),
    ("5", 832, 1216, 80, "The most posted size, 17% of posts."),
    ("6", 1216, 832, 80, "Kind 5 rotated. 4% of posts."),
    ("7", 832, 1248, 80, "The top size of the FLUX family, 11% of its posts, and the example size in the model's README."),
    ("8", 1024, 1536, 80, "The third most posted size, 8%. 1.6 megapixels and 6144 image tokens, a multiple of 128."),
    ("9", 928, 1152, 80, "3% of the posts of the FLUX family."),
    ("10", 768, 1376, 80, "3% of the posts of the FLUX family."),
    ("11", 896, 1184, 80, "Image and text together are 4224 tokens, exactly 33 x 128, so the FP8 layers pad nothing."),
    ("12", 256, 256, 80, "The smallest plausible size. Fixed costs are the largest share here."),
    ("13", 512, 512, 80, "A common preview size."),
    ("14", 1920, 1088, 80, "About 2 megapixels. The 16:9 example in the API documentation of Black Forest Labs."),
    ("15", 2048, 2048, 80, "The stated maximum, 4 megapixels. Four times the memory of kind 1."),
    ("16", 4096, 1024, 80, "The token count of kind 15 on the longest side that the code allows."),
    ("17", 1680, 2512, 80, "The size of the FLUX 3 Klein posts. The grid is 105 x 157, both odd."),
    ("18", 1024, 1024, 160, "A medium prompt at the square default."),
    ("19", 1024, 1024, 240, "A long prompt at the square default."),
    ("20", 1024, 1024, 320, "A longer prompt at the square default."),
    ("21", 1024, 1024, 640, "A caption as long as the prompt upsampler writes. Image, text and total are multiples of 128."),
    ("22", 832, 1216, 160, "A medium prompt at the most posted size."),
    ("23", 832, 1216, 320, "A long prompt at the most posted size."),
    ("24", 1344, 768, 320, "Image and text together are 4352 tokens, exactly 34 x 128, reached through the text length."),
]

# Counts the tokens of each prompt as flux3.text_encoder.TextEncoder.encode does, before it pads them.
COUNT_TOKENS = """
import json, sys
from transformers import AutoProcessor
processor = AutoProcessor.from_pretrained(sys.argv[1])
def count(prompt):
    text = processor.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True)
    return len(processor.tokenizer(text)["input_ids"])
print(json.dumps([count(prompt) for prompt in json.load(open(sys.argv[2]))]))
"""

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
MORE = ["The surface under the subject is worn, with faint rings and a few shallow dents.",
        "A thin haze softens everything that is far from the lens.",
        "The palette stays within two neighbouring hues and one accent.",
        "Every edge of the subject is crisp, and no part of it is cut off by the frame.",
        "Reflections show the shape of a window that is out of view.",
        "The shadows are long and fall toward the lower left corner.",
        "Tiny specks float in the air and catch the light.",
        "The background is a single plain tone with a slow gradient from top to bottom.",
        "There is no text, no watermark and no border anywhere in the picture.",
        "The image is finished and detailed, as a careful photographer or illustrator would deliver it.",
        "A faint vignette darkens the four corners.",
        "The highlights are soft and never clip to pure white.",
        "Nothing in the scene moves, and nothing is blurred by motion.",
        "The camera is level with the subject and looks straight at it.",
        "A few drops of water sit on the nearest surface.",
        "The texture of the paper or the wall behind shows through in places."]


def prompt(kind: int, pick) -> str:
    if kind == 0:
        return f'{pick(SURFACES)} with the words "{pick(WORDS)} {pick(WORDS)}" in bold letters, {pick(PLACES)}'
    if kind == 1:
        return f"a close portrait photo of {pick(PEOPLE)}, {pick(LIGHT)}, 85mm lens"
    if kind == 2:
        return f"a macro photo of {pick(MATERIALS)}, {pick(LIGHT)}"
    return f"a flat vector illustration of {pick(OBJECTS)} on a plain {pick(COLORS)} background, three colors"


def versions(subject: int, tokens: int) -> list[str]:
    """One prompt at growing lengths: the base, then the base with one more sentence each time."""
    sentences = []
    while len(sentences) < tokens // 8:  # a sentence has more than 8 tokens, so the last version is long enough
        sentences += secrets.SystemRandom().sample(EXTRA + MORE, len(EXTRA + MORE))
    base = prompt(subject, secrets.choice)
    return [base] + [base + ". " + " ".join(sentences[:count]) for count in range(1, tokens // 8 + 1)]


def draw(count_tokens) -> list[Case]:
    """A practice case and a hidden case for each kind. ``count_tokens`` gives the token count of each prompt."""
    drawn = [(group, kind, versions((index + (group == "hidden")) % 4, kind[3]))
             for index, kind in enumerate(KINDS) for group in ("practice", "hidden")]
    counts = iter(count_tokens([text for _, _, texts in drawn for text in texts]))
    cases = []
    for group, (kind, width, height, tokens, _), texts in drawn:
        fits = [text for text in texts if -(-next(counts) // PAD) * PAD == tokens]
        if not fits:
            raise SystemExit(f"No prompt of kind {kind} has {tokens} tokens. Run it again.")
        cases.append(Case(f"{group[0]}{int(kind):02d}", secrets.choice(fits), secrets.randbelow(2**32), group, kind,
                          {"width": width, "height": height}))
    return cases


def count_in_sandbox(prompts: list[str]) -> list[int]:
    from harness.runners import ModalRunner

    out = ModalRunner("flux3_klein", "").python(COUNT_TOKENS, {"prompts.json": json.dumps(prompts)},
                                                "/weights/flux-3-image-klein/text_encoder", "/job/prompts.json")
    return json.loads(out.strip().splitlines()[-1])


def table() -> str:
    lines = ["| Kind | Size | Image tokens | Text tokens | Why |", "| --- | --- | --- | --- | --- |"]
    lines += [f"| {kind} | {width}×{height} | {width // 16 * (height // 16)} | {tokens} | {why} |"
              for kind, width, height, tokens, why in KINDS]
    return "\n".join(lines)


def main() -> None:
    if sys.argv[1:] == ["table"]:
        print(table())
        return
    load_env()
    store = open_store(store_uri())
    if store.exists(HIDDEN_KEY):
        raise SystemExit("The cases exist. The original images belong to them, so they are made once.")
    cases = draw(count_in_sandbox)
    practice = Path(__file__).parent / "cases" / "practice.json"
    practice.write_text(dumps([case for case in cases if case.group == "practice"]))
    store.put(HIDDEN_KEY, dumps([case for case in cases if case.group == "hidden"]).encode())
    print(f"wrote {practice} and {HIDDEN_KEY}")


if __name__ == "__main__":
    main()
