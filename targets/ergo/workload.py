"""The token ids of a case of Ergo: `batch` requests of `prompt_tokens` tokens, each followed by `new_tokens` more.

The ids come from `cases/tokens.npy`: `cases/text.txt` tokenized once with the checkpoint's tokenizer (pinned
revision), with no special tokens. They are never tokenized again, and their digest is checked when they are read,
so the ids of a case cannot change. Request b of a case starts at a place in them that a hash of the case's seed and
b picks, after the token <bos>. Its decoded tokens are the ids that follow its prompt in the text: the decode is
teacher-forced, so no output depends on sampling.
"""

import hashlib
from functools import cache
from pathlib import Path

import numpy as np

from harness.cases import Case

TOKENS = Path(__file__).parent / "cases" / "tokens.npy"
TOKENS_SHA256 = "6465b6f74faa074e725d7302a3fb28f31010dfe04f1c87f55961b0b4306af765"  # of the ids as little-endian int32
BOS = 2  # <bos>, bos_token_id of the checkpoint's config


@cache
def text_ids() -> np.ndarray:
    ids = np.load(TOKENS).astype("<i4")
    if hashlib.sha256(ids.tobytes()).hexdigest() != TOKENS_SHA256:
        raise ValueError(f"{TOKENS} changed: the originals of the cases belong to its old ids")
    return ids


def case_ids(case: Case) -> np.ndarray:
    """The token ids [batch, prompt_tokens + new_tokens] of a case."""
    ids = text_ids()
    batch, length = case.params["batch"], case.params["prompt_tokens"] + case.params["new_tokens"]
    places = len(ids) - (length - 1) + 1
    rows = []
    for request in range(batch):
        digest = hashlib.sha256(f"{case.seed}:{request}".encode()).digest()
        start = int.from_bytes(digest[:8], "little") % places
        rows.append(np.concatenate([[BOS], ids[start:start + length - 1]]))
    return np.stack(rows).astype(np.int64)
