"""Checks that the released files hold every tensor that the loader of `code/` reads, with its shape and dtype,
without downloading weights: it reads config.json, the index and the header of each file over HTTP.

    python targets/ergo/check_headers.py [layer ...]    # layers 0, 2 and 3 by default

Needs torch and safetensors, which the loader imports.
"""

import json
import struct
import sys
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent / "code"))
from ergo import Config  # noqa: E402
from ergo.weights import expected  # noqa: E402

REPO = "Amazon-FMR/Ergo"
REVISION = "5700ec7df58ec686f71aff5705e640c03aa530f9"
KINDS = {"uint8": {"U8"}, "float": {"F32", "BF16"}}


def fetch(file: str, start: int | None = None, end: int | None = None, repo=REPO, revision=REVISION) -> bytes:
    request = urllib.request.Request(f"https://huggingface.co/{repo}/resolve/{revision}/{file}")
    if start is not None:
        request.add_header("Range", f"bytes={start}-{end}")
    with urllib.request.urlopen(request) as response:
        return response.read()


def header(file: str, repo=REPO, revision=REVISION) -> dict:
    """The safetensors header: its length is the first 8 bytes, then the JSON. The length is kept as "__length__"."""
    length = struct.unpack("<Q", fetch(file, 0, 7, repo, revision))[0]
    return json.loads(fetch(file, 8, 7 + length, repo, revision)) | {"__length__": length}


def check(layers: list[int | None]) -> list[str]:
    """The problems found, one line each: a tensor that the loader reads and the files lack or hold with another
    shape or dtype, or a tensor of these layers that the files hold and the loader does not read."""
    config_data = json.loads(fetch("config.json"))
    config = Config(**{k: v for k, v in config_data.items() if k in Config.__dataclass_fields__})
    files = json.loads(fetch("model.safetensors.index.json"))["weight_map"]
    problems = []
    for layer in layers:
        names = expected(config, layer)
        ours = [n for n in files if (n.startswith(f"layers.{layer}.") if layer is not None else "layers." not in n)]
        problems += [f"{name}: in the files but not read" for name in ours if name not in names]
        held = {}
        for file in {files[n] for n in names if n in files}:
            held |= {k: v for k, v in header(file).items() if not k.startswith("__")}
        for name, (shape, kind) in names.items():
            found = held.get(name)
            if found is None:
                problems.append(f"{name}: not in the files")
            elif tuple(found["shape"]) != shape or found["dtype"] not in KINDS[kind]:
                problems.append(f"{name}: {found['dtype']} {found['shape']}, expected {kind} {list(shape)}")
    return problems


if __name__ == "__main__":
    chosen = [None] + ([int(a) for a in sys.argv[1:]] or [0, 2, 3])
    problems = check(chosen)
    print("\n".join(problems) or f"every tensor of {['embeddings and head' if c is None else c for c in chosen]} "
          f"is in the files with the expected shape and dtype, and the loader reads all of their tensors")
    sys.exit(1 if problems else 0)
