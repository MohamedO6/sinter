"""Checks unpack_mxfp4 against the BF16 release of the same model, with no weight file download: it fetches a few
experts of one layer from both repositories with HTTP range requests, into memory only (about 330 MB).

    python targets/ergo/check_unpacking.py [layer [expert ...]]    # layer 2, experts 0 and 137 by default

4 bits lose information, so the two differ. A right unpacking gives a small relative error, a high correlation, and
values equal to the BF16 weight rounded to the nearest 4-bit value under the same scale. A wrong half-byte order, scale
offset or transpose gives an error near 1 or more. Needs torch and safetensors.
"""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent / "code"))
from check_headers import REVISION, fetch, header  # noqa: E402
from ergo.weights import FP4_VALUES, unpack_mxfp4  # noqa: E402

BF16_REPO = "Amazon-FMR/Ergo-bf16"
BF16_REVISION = "f47e685ec4b5095a0880e05cc514a4026859f9ed"
DTYPES = {"BF16": torch.bfloat16, "U8": torch.uint8}


def expert(repo: str, revision: str, file: str, name: str, index: int) -> torch.Tensor:
    """Expert `index` of a tensor [experts, ...], read from its byte range."""
    meta = header(file, repo, revision)
    entry, start = meta[name], 8 + meta["__length__"]
    dtype = DTYPES[entry["dtype"]]
    shape = entry["shape"][1:]
    size = torch.Size(shape).numel() * dtype.itemsize
    first = start + entry["data_offsets"][0] + index * size
    data = bytearray(fetch(file, first, first + size - 1, repo, revision))
    return torch.frombuffer(data, dtype=dtype).view(shape)


def nearest(weight: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    """The BF16 weight [out, in] rounded to the nearest 4-bit value under the packed scales [out, in / 32]."""
    step = torch.exp2(scales.float() - 127).repeat_interleave(32, dim=1)
    values = torch.tensor(FP4_VALUES[:8])
    scaled = (weight.float() / step).clamp(-6, 6)
    rounded = values[(scaled.abs()[..., None] - values).abs().argmin(-1)]
    return rounded * scaled.sign() * step


def compare(name: str, ours: torch.Tensor, theirs: torch.Tensor) -> str:
    a, b = ours.float().flatten(), theirs.float().flatten()
    error = ((a - b).norm() / b.norm()).item()
    correlation = torch.corrcoef(torch.stack([a, b]))[0, 1].item()
    return f"{name}: relative error {error:.4f}, correlation {correlation:.4f}"


def main(layer: int, experts: list[int]) -> None:
    index = 2 + layer
    file = f"model-{index:05d}-of-00065.safetensors"
    for proj in ("up_proj", "down_proj"):
        name = f"layers.{layer}.feed_forward.{proj}"
        for e in experts:
            full = expert(BF16_REPO, BF16_REVISION, file, name, e)  # [in, out]
            blocks = expert("Amazon-FMR/Ergo", REVISION, file, name, e)  # [out, in / 2]
            scales = expert("Amazon-FMR/Ergo", REVISION, file, name + "_scale", e)  # [out, in / 32]
            print(f"{proj} expert {e}: BF16 {list(full.shape)} is [in, out]; packed {list(blocks.shape)} is [out, in / 2]")
            ours = unpack_mxfp4(blocks, scales)
            reference = full.t()
            print("  " + compare("unpacked", ours, reference))
            matches = (ours.float() == nearest(reference, scales)).float().mean().item()
            print(f"  equal to the BF16 weight rounded to the nearest 4-bit value: {matches:.4%} of values")
            swapped = (blocks >> 4) | (blocks << 4)
            print("  " + compare("half-bytes swapped", unpack_mxfp4(swapped, scales), reference))
            print("  " + compare("scale off by one", unpack_mxfp4(blocks, scales + 1), reference))
            print("  " + compare("BF16 read as [out, in]", ours, full.reshape(ours.shape)))


if __name__ == "__main__":
    args = [int(a) for a in sys.argv[1:]]
    main(args[0] if args else 2, args[1:] or [0, 137])
