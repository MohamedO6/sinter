"""The adapter of Ergo: layers 2 and 3 of the model serve a batch of requests, a prefill and then decode steps.

The harness uses these things of the inference code in `code/`, and a candidate must keep them:

  ergo.Model.load(folder, layers=[2, 3], devices=[device], embeddings=False, head=False) -> model
  model.new_cache(batch, capacity) -> cache
  model.prefill(hidden [batch, tokens, hidden] float32, cache, layers=None) -> hidden [batch, tokens, hidden]
  model.decode(hidden [batch, hidden] float32, cache, layers=None) -> hidden [batch, hidden]

`layers` runs only those of the loaded layers. A case is `batch` requests of `prompt_tokens` tokens, then
`new_tokens` decode steps of one token of each request (see workload.py). The input of the two layers is the hidden
states that enter layer 2: the embeddings and layers 0 and 1 make them, with `frozen/`, a copy of the start code that
a candidate cannot change. They are made once per case and kept, and their time is left out of the time of the case
(`clock`), so a case times layers 2 and 3 only. The decode is teacher-forced: the input of each step is the hidden
state of the next token of the text, not of a sampled one.

The output is the hidden states that leave layer 3 at every position, prompt and decoded, [batch, tokens, hidden] in
float32. The single steps are the two layers: a state is the hidden states between them for the whole workload, and
a step runs one layer over the whole workload, its prefill and its decode steps, with that layer's own cache.
`generate` gives the output of the chain.

Memory: the full model is 64 layers on 8 GPUs, so a layer may hold about 21 GB at rest. After the load and after each
output, the two layers may hold at most `REST_BYTES` of GPU memory, and the peak of one output, with the frozen
layers and the inputs, at most `PEAK_BYTES`, so that the two arms of a test fit on one B200.
"""

import io
import json
import os
import struct
import sys
import time
from pathlib import Path

import numpy as np

from harness.adapter import Target as Base
from harness.cases import Case
from targets.ergo import workload

WEIGHTS_ENV = "WEIGHTS_DIR"  # the folder that holds Ergo/
FOLDER = "Ergo"
LAYERS = (2, 3)  # the development model
MADE_BY_FROZEN = (0, 1)  # the layers that make its input
REST_BYTES = 2 * 21 * 10**9  # what the two layers may hold at rest: what 2 of the 64 layers may hold on 8 GPUs
PEAK_BYTES = 80 * 2**30  # the peak of one arm, so that two fit on one B200 (178 GiB)
CHUNK_TOKENS = 8192  # the frozen layers make the input a few requests at a time, to bound their memory
WARM_DECODE = 2  # decode steps of a warm-up


class MemoryRule(RuntimeError):
    pass


class Target(Base):
    name = "ergo"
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
        import ergo

        from targets.ergo.frozen import Model as Frozen

        self.torch = torch
        self.cuda = torch.cuda.is_available()
        self.dev = "cuda:0" if self.cuda else "cpu"
        self.folder = Path(os.environ[WEIGHTS_ENV]) / FOLDER
        self.excluded, self.spans, self.peak = 0.0, {}, 0
        self.inputs_of, self.inputs = None, None
        self.base = self.allocated()
        self.frozen = Frozen.load(self.folder, layers=MADE_BY_FROZEN, devices=[self.dev], embeddings=False,
                                  head=False)
        self.frozen_bytes = self.allocated() - self.base
        self.embeddings = embedding_table(self.folder)
        self.model = ergo.Model.load(self.folder, layers=list(LAYERS), devices=[self.dev], embeddings=False,
                                     head=False)
        self.check_rest("after the load")

    # Memory

    def allocated(self) -> int:
        return self.torch.cuda.memory_allocated() if self.cuda else 0

    def held(self) -> int:
        """The GPU memory that the two layers hold: all of it but the frozen layers and the kept input."""
        kept = self.inputs.nbytes if self.inputs is not None and self.inputs.is_cuda else 0
        return self.allocated() - self.base - self.frozen_bytes - kept

    def check_rest(self, when: str) -> None:
        if (held := self.held()) > REST_BYTES:
            raise MemoryRule(f"{when}, layers 2 and 3 hold {held / 1e9:.1f} GB of GPU memory at rest, and may hold "
                             f"at most {REST_BYTES / 1e9:.0f} GB: 21 GB per layer, as each of the 64 layers of the "
                             f"full model on 8 GPUs may hold")

    # The input of a case

    def case_input(self, case: Case):
        """The hidden states that enter layer 2, [batch, tokens, hidden] in float32. Their time is left out of the
        time of the case, and their memory out of its peak."""
        key = (case.id, case.seed, json.dumps(case.params, sort_keys=True))
        if self.inputs_of == key:
            return self.inputs
        self.sync()
        start = time.perf_counter()
        self.inputs_of, self.inputs = None, None
        ids = workload.case_ids(case)
        rows = max(1, CHUNK_TOKENS // ids.shape[1])
        parts = []
        with self.torch.no_grad():
            for first in range(0, len(ids), rows):
                chunk = ids[first:first + rows]
                h = self.torch.from_numpy(self.embeddings[chunk.reshape(-1)].reshape(*chunk.shape, -1)).to(self.dev)
                parts.append(self.frozen.forward(h, self.frozen.new_cache(*chunk.shape)))
        self.inputs, self.inputs_of = self.torch.cat(parts), key
        del parts, h
        self.sync()
        self.excluded += time.perf_counter() - start
        return self.inputs

    def clock(self) -> float:
        """The wall time without the time of making inputs."""
        return time.perf_counter() - self.excluded

    # Outputs

    def run(self, x, prompt: int, layers=None, decode_steps: int | None = None):
        """Prefill of the first `prompt` tokens of `x`, then decode steps over the rest, each request one token per
        step. Returns the hidden states of every position."""
        torch = self.torch
        steps = x.shape[1] - prompt if decode_steps is None else decode_steps
        with torch.no_grad():
            cache = self.model.new_cache(x.shape[0], prompt + steps)
            self.sync()
            start = time.perf_counter()
            with torch.profiler.record_function("stage:prefill"):
                made = [self.model.prefill(x[:, :prompt], cache, layers=layers)]
                self.sync()
            middle = time.perf_counter()
            with torch.profiler.record_function("stage:decode"):
                made += [self.model.decode(x[:, prompt + t], cache, layers=layers)[:, None] for t in range(steps)]
                self.sync()
            self.spans = {"prefill": middle - start, "decode": time.perf_counter() - middle}
            return torch.cat(made, 1)

    def generate(self, case: Case) -> np.ndarray:
        x = self.case_input(case)
        if self.cuda:
            self.torch.cuda.reset_peak_memory_stats()
        output = self.run(x, case.params["prompt_tokens"]).float().cpu().numpy()
        self.peak = self.torch.cuda.max_memory_allocated() if self.cuda else 0
        if self.peak > PEAK_BYTES:
            raise MemoryRule(f"the peak GPU memory of this output was {self.peak / 2**30:.1f} GiB, with the frozen "
                             f"layers and the input; at most {PEAK_BYTES / 2**30:.0f} GiB, so that two arms fit on one "
                             f"B200")
        self.check_rest("after an output")
        return output

    def warm(self, case: Case) -> None:
        """The input of the case, then its prefill and a few decode steps."""
        self.run(self.case_input(case), case.params["prompt_tokens"], decode_steps=WARM_DECODE)

    def steps(self, case: Case) -> int:
        return len(LAYERS)

    def start(self, case: Case) -> np.ndarray:
        return self.case_input(case).cpu().numpy()

    def step(self, case: Case, state: np.ndarray, index: int) -> np.ndarray:
        x = self.torch.from_numpy(state).to(self.dev)
        return self.run(x, case.params["prompt_tokens"], layers=[LAYERS[index]]).float().cpu().numpy()

    def decode(self, case: Case, state: np.ndarray) -> np.ndarray:
        """The state after layer 3 is the output."""
        return state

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


WORST = 1e9  # the difference of outputs that cannot be compared


def relative_error(made: np.ndarray, original: np.ndarray) -> dict[str, float]:
    """mean and worst over the positions of |made - original| / |original|, each over the last axis."""
    if made.shape != original.shape or made.dtype.kind != "f":
        return {"mean": WORST, "worst": WORST}
    made, original = made.astype(np.float64), original.astype(np.float64)
    per = np.linalg.norm(made - original, axis=-1) / np.maximum(np.linalg.norm(original, axis=-1), 1e-30)
    per = np.where(np.isfinite(per), per, WORST)
    return {"mean": float(per.mean()), "worst": float(per.max())}


def embedding_table(folder: Path) -> np.ndarray:
    """The float32 embeddings [vocabulary, hidden] read in place from the weight file, with no copy in memory."""
    index = folder / "model.safetensors.index.json"
    file = json.loads(index.read_text())["weight_map"]["tok_embeddings.weight"] if index.exists() \
        else "model.safetensors"
    with open(folder / file, "rb") as f:
        length = struct.unpack("<Q", f.read(8))[0]
        entry = json.loads(f.read(length))["tok_embeddings.weight"]
    if entry["dtype"] != "F32":
        raise ValueError(f"the embeddings are {entry['dtype']}, not F32")
    start, end = entry["data_offsets"]
    return np.memmap(folder / file, dtype="<f4", mode="r", offset=8 + length + start, shape=tuple(entry["shape"]))
