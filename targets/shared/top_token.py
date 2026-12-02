"""The share of positions at which two outputs of a language model's last layer give the same top token.

  WEIGHTS_DIR=<folder> python -m targets.shared.top_token --target ergo made.npy original.npy

The outputs are those of a run whose layers end at the model's last layer (`--option layers=all`, or any selection
that ends there). The final norm and the output head of the frozen copy of the start code turn each position into
scores over the vocabulary, on the CPU or the first GPU. It needs the weight files that hold the head.
"""

import argparse
import os
from importlib import import_module
from pathlib import Path

import numpy as np

from harness.adapter import load_target
from targets.shared.llm import WEIGHTS_ENV


def top_tokens(target: str, outputs: list[np.ndarray]) -> list[np.ndarray]:
    import torch

    adapter = load_target(target)
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    head = import_module(adapter.frozen).Model.load(Path(os.environ[WEIGHTS_ENV]) / adapter.folder, layers=[],
                                                    devices=[device], embeddings=False, head=True)
    with torch.no_grad():
        return [head.scores(torch.from_numpy(output)).argmax(-1).cpu().numpy() for output in outputs]


def same_top_token(target: str, made: np.ndarray, original: np.ndarray) -> float:
    a, b = top_tokens(target, [made, original])
    return float(np.mean(a == b))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--target", required=True)
    parser.add_argument("made", type=Path)
    parser.add_argument("original", type=Path)
    args = parser.parse_args()
    share = same_top_token(args.target, np.load(args.made), np.load(args.original))
    print(f"the same top token at {share:.2%} of the positions")
