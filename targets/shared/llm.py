"""What the adapters of language models share. A model's adapter subclasses `LanguageModel` and names what is its own:
the package of its start code, the frozen copy of that code, its weight folder, its tokens and its numbers.

The start code of a model provides:

  <package>.Model.load(folder, layers=[...], devices=[device], embeddings=False, head=False) -> model
  model.new_cache(batch, capacity) -> cache
  model.forward(hidden [batch, tokens, hidden] float32, cache) -> hidden [batch, tokens, hidden]
  model.prefill(hidden [batch, tokens, hidden] float32, cache) -> hidden [batch, tokens, hidden]
  model.decode(hidden [batch, hidden] float32, cache) -> hidden [batch, hidden]

A case is `batch` requests of `prompt_tokens` tokens, then `new_tokens` decode steps of one token of each request
(`Workload`). The input of the selected layers is the hidden states that enter the first of them: the embeddings and
the layers before it make them, with the frozen copy of the start code, which a candidate cannot change. They are made
once per case and kept, and their time is left out of the time of the case (`clock`). The decode is teacher-forced:
the input of each step is the hidden state of the next token of the text, not of a sampled one.

The output is the hidden states that leave the last selected layer at some positions of the case, [positions, hidden]
in float32 (`positions`): every decoded position, the last prompt position of each request, and a sample of the other
prompt positions. The positions are chosen with the input, outside the timed call.

Memory: after the load and after each output, the selected layers may hold at most `rest_bytes_per_layer` each at
rest, and the peak of one output, with the frozen layers and the input, may be at most `peak_bytes`.
"""

import hashlib
import io
import json
import os
import struct
import sys
import time
from functools import cache
from importlib import import_module
from pathlib import Path

import numpy as np

from harness.adapter import Target
from harness.cases import Case

WEIGHTS_ENV = "WEIGHTS_DIR"  # the folder that holds the weight folders
PROMPT_SAMPLE = 256  # the prompt positions of a case, besides the last of each request, in its output
CHUNK_TOKENS = 8192  # the frozen layers make the input a few requests at a time, to bound their memory
WARM_DECODE = 2  # decode steps of a warm-up
WORST = 1e9  # the difference of outputs that cannot be compared


class MemoryRule(RuntimeError):
    pass


class Workload:
    """The token ids of the cases of a model: a fixed text, tokenized once with the model's tokenizer and stored as
    `tokens` (int32), with no special tokens. The ids are never tokenized again, and their digest is checked when they
    are read, so the ids of a case cannot change. Request b of a case starts at a place in them that a hash of the
    case's seed and b picks, after the token `bos`. Its decoded tokens are the ids that follow its prompt."""

    def __init__(self, tokens: Path, sha256: str, bos: int):
        self.tokens, self.sha256, self.bos = tokens, sha256, bos

    @cache
    def text_ids(self) -> np.ndarray:
        ids = np.load(self.tokens).astype("<i4")
        if hashlib.sha256(ids.tobytes()).hexdigest() != self.sha256:
            raise ValueError(f"{self.tokens} changed: the originals of the cases belong to its old ids")
        return ids

    def case_ids(self, case: Case) -> np.ndarray:
        """The token ids [batch, prompt_tokens + new_tokens] of a case."""
        ids = self.text_ids()
        batch, length = case.params["batch"], case.params["prompt_tokens"] + case.params["new_tokens"]
        places = len(ids) - (length - 1) + 1
        rows = []
        for request in range(batch):
            digest = hashlib.sha256(f"{case.seed}:{request}".encode()).digest()
            start = int.from_bytes(digest[:8], "little") % places
            rows.append(np.concatenate([[self.bos], ids[start:start + length - 1]]))
        return np.stack(rows).astype(np.int64)


def positions(case: Case, sample: int = PROMPT_SAMPLE) -> tuple[np.ndarray, np.ndarray]:
    """The (request, position) pairs of the output of a case, in order: each request's last prompt position and its
    decoded positions, and `sample` other prompt positions of the case (all of them when it has fewer), which a hash
    of the seed picks."""
    batch, prompt, new = (case.params[name] for name in ("batch", "prompt_tokens", "new_tokens"))
    rank = lambda b, t: hashlib.sha256(f"{case.seed}:position:{b}:{t}".encode()).digest()
    others = sorted(((b, t) for b in range(batch) for t in range(prompt - 1)), key=lambda bt: rank(*bt))
    chosen = set(others[:sample]) | {(b, t) for b in range(batch) for t in range(prompt - 1, prompt + new)}
    rows, columns = np.array(sorted(chosen)).T
    return rows, columns


def relative_error(made: np.ndarray, original: np.ndarray) -> dict[str, float]:
    """mean and worst over the positions of |made - original| / |original|, each over the last axis."""
    if made.shape != original.shape or made.dtype.kind != "f":
        return {"mean": WORST, "worst": WORST}
    made, original = made.astype(np.float64), original.astype(np.float64)
    per = np.linalg.norm(made - original, axis=-1) / np.maximum(np.linalg.norm(original, axis=-1), 1e-30)
    per = np.where(np.isfinite(per), per, WORST)
    return {"mean": float(per.mean()), "worst": float(per.max())}


def embedding_table(folder: Path, name: str) -> np.ndarray:
    """The float32 embeddings [vocabulary, hidden] read in place from the weight file, with no copy in memory."""
    index = folder / "model.safetensors.index.json"
    file = json.loads(index.read_text())["weight_map"][name] if index.exists() else "model.safetensors"
    with open(folder / file, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        entry = json.loads(f.read(length))[name]
    if entry["dtype"] != "F32":
        raise ValueError(f"the embeddings are {entry['dtype']}, not F32")
    start, _ = entry["data_offsets"]
    return np.memmap(folder / file, dtype="<f4", mode="r", offset=8 + length + start, shape=tuple(entry["shape"]))


class LanguageModel(Target):
    # What a model supplies
    package: str  # the package of the start code in code/, such as "ergo"
    frozen: str  # the import path of the frozen copy of the start code, such as "targets.ergo.frozen"
    folder: str  # the weight folder under $WEIGHTS_DIR
    embeddings: str  # the name of the embedding tensor in the weight files
    workload: Workload
    layers: tuple[int, ...]  # the layers that run
    rest_bytes_per_layer: int  # what a layer may hold at rest
    peak_bytes: int  # the peak of one output

    stages = ("prefill", "decode")
    output = "output"
    kind = "one batch size with one prompt length and one number of new tokens"
    limits_text = ("For each position of the workload, the relative error of the hidden states that leave the last "
                   "layer is |output - original| / |original|, over the hidden dimension. Its average over the "
                   "positions must be at most {mean:.4g}, and its largest at most {worst:.4g}.")
    floor = {"mean": 1e-3, "worst": 1e-2}

    def load(self, code_dir: Path) -> None:
        sys.path.insert(0, str(code_dir))
        import torch

        code, frozen = import_module(self.package), import_module(self.frozen)
        self.torch = torch
        self.cuda = torch.cuda.is_available()
        self.dev = "cuda:0" if self.cuda else "cpu"
        self.weights = Path(os.environ[WEIGHTS_ENV]) / self.folder
        self.excluded, self.spans, self.peak = 0.0, {}, 0
        self.inputs_of, self.inputs, self.picked = None, None, None
        self.base = self.allocated()
        self.frozen_model = frozen.Model.load(self.weights, layers=list(range(self.layers[0])), devices=[self.dev],
                                              embeddings=False, head=False)
        self.frozen_bytes = self.allocated() - self.base
        self.table = embedding_table(self.weights, self.embeddings)
        self.model = code.Model.load(self.weights, layers=list(self.layers), devices=[self.dev], embeddings=False,
                                     head=False)
        self.check_rest("after the load")

    # Memory

    def allocated(self) -> int:
        return self.torch.cuda.memory_allocated() if self.cuda else 0

    def held(self) -> int:
        """The GPU memory that the selected layers hold: all of it but the frozen layers and the kept input."""
        kept = sum(t.nbytes for t in (self.inputs, *self.picked) if t.is_cuda) if self.inputs is not None else 0
        return self.allocated() - self.base - self.frozen_bytes - kept

    def check_rest(self, when: str) -> None:
        allowed = self.rest_bytes_per_layer * len(self.layers)
        if (held := self.held()) > allowed:
            raise MemoryRule(f"{when}, the {len(self.layers)} layers hold {held / 1e9:.1f} GB of GPU memory at rest, "
                             f"and may hold at most {allowed / 1e9:.0f} GB: "
                             f"{self.rest_bytes_per_layer / 1e9:.0f} GB per layer, as each layer of the full model "
                             f"may hold on its GPUs")

    # The input of a case

    def case_input(self, case: Case):
        """The hidden states that enter the first selected layer, [batch, tokens, hidden] in float32. Their time is
        left out of the time of the case, and their memory out of the memory that the layers hold."""
        key = (case.id, case.seed, json.dumps(case.params, sort_keys=True))
        if self.inputs_of == key:
            return self.inputs
        self.sync()
        start = time.perf_counter()
        self.inputs_of, self.inputs, self.picked = None, None, None
        ids = self.workload.case_ids(case)
        rows = max(1, CHUNK_TOKENS // ids.shape[1])
        parts = []
        with self.torch.no_grad():
            for first in range(0, len(ids), rows):
                chunk = ids[first:first + rows]
                h = self.torch.from_numpy(self.table[chunk.reshape(-1)].reshape(*chunk.shape, -1)).to(self.dev)
                parts.append(self.frozen_model.forward(h, self.frozen_model.new_cache(*chunk.shape)))
        self.inputs, self.inputs_of = self.torch.cat(parts), key
        self.picked = tuple(self.torch.from_numpy(index).to(self.dev) for index in positions(case))
        del parts, h
        self.sync()
        self.excluded += time.perf_counter() - start
        return self.inputs

    def clock(self) -> float:
        """The wall time without the time of making inputs."""
        return time.perf_counter() - self.excluded

    # Outputs

    def run(self, x, prompt: int, decode_steps: int | None = None):
        """Prefill of the first `prompt` tokens of `x`, then decode steps over the rest, each request one token per
        step. Returns the hidden states of every position."""
        torch = self.torch
        steps = x.shape[1] - prompt if decode_steps is None else decode_steps
        with torch.no_grad():
            cache = self.model.new_cache(x.shape[0], prompt + steps)
            self.sync()
            start = time.perf_counter()
            with torch.profiler.record_function("stage:prefill"):
                made = [self.model.prefill(x[:, :prompt], cache)]
                self.sync()
            middle = time.perf_counter()
            with torch.profiler.record_function("stage:decode"):
                made += [self.model.decode(x[:, prompt + t], cache)[:, None] for t in range(steps)]
                self.sync()
            self.spans = {"prefill": middle - start, "decode": time.perf_counter() - middle}
            return torch.cat(made, 1)

    def generate(self, case: Case) -> np.ndarray:
        x = self.case_input(case)
        if self.cuda:
            self.torch.cuda.reset_peak_memory_stats()
        output = self.run(x, case.params["prompt_tokens"])[self.picked].float().cpu().numpy()
        self.peak = self.torch.cuda.max_memory_allocated() if self.cuda else 0
        if self.peak > self.peak_bytes:
            raise MemoryRule(f"the peak GPU memory of this output was {self.peak / 2**30:.1f} GiB, with the frozen "
                             f"layers and the input; at most {self.peak_bytes / 2**30:.0f} GiB, so that two arms fit "
                             f"on one GPU")
        self.check_rest("after an output")
        return output

    def warm(self, case: Case) -> None:
        """The input of the case, then its prefill and a few decode steps."""
        self.run(self.case_input(case), case.params["prompt_tokens"], decode_steps=WARM_DECODE)

    def difference(self, made: np.ndarray, original: np.ndarray) -> dict[str, float]:
        return relative_error(made, original)

    def output_file(self, output: np.ndarray) -> tuple[str, bytes]:
        buffer = io.BytesIO()
        np.save(buffer, output)
        return "npy", buffer.getvalue()

    def profile(self, case: Case, trace_path: str | None) -> dict:
        from harness.gpu.torch_profile import profile

        self.case_input(case)
        return profile(lambda: self.generate(case), self.sync, trace_path, rest="other")

    def sync(self) -> None:
        if self.cuda:
            self.torch.cuda.synchronize()

    def stage_seconds(self) -> dict[str, float]:
        return dict(self.spans)

    def peak_memory_bytes(self) -> int:
        return self.peak

    def device(self) -> str:
        return self.torch.cuda.get_device_name(0) if self.cuda else "cpu"

    def release_memory(self) -> None:
        if self.cuda:
            self.torch.cuda.empty_cache()
