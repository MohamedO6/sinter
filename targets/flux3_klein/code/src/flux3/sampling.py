"""Euler sampling: CFG on a two-sample pack [unconditional, conditional], or a flow map on one sample."""

import torch
from torch import Tensor

from flux3.dit import DiT, Packed, rope_embed


def timesteps(steps: int, alpha: float) -> Tensor:
    t = torch.linspace(1.0, 0.0, steps + 1)
    return alpha * t / (1.0 + (alpha - 1.0) * t)


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def denoise(dit: DiT, packed: Packed, schedule: Tensor, guidance: float) -> Tensor:
    """Returns the denoised image tokens of the conditional sample."""
    for step in range(len(schedule) - 1):
        t, dt = schedule[step].item(), (schedule[step + 1] - schedule[step]).item()
        packed.timesteps["image"].fill_(t)
        unconditional, conditional = dit(packed).chunk(2)
        velocity = unconditional + guidance * (conditional - unconditional)
        x = packed.data["image"].chunk(2)[0] + dt * velocity
        packed.data["image"] = torch.cat((x, x))
    return packed.data["image"].chunk(2)[0]


SLOTS = 16  # the steps whose schedule-only part is computed in one pass (DiT.schedule_table); always this many rows


def slot_times(schedule: Tensor, first: int) -> Tensor:
    """(2, SLOTS): the time before each of the steps first, first + 1, ... of the schedule and the time it jumps to.
    The slots after the last step repeat it: the table is made on SLOTS rows whatever the number of steps, so a step
    gets the same kernels, and the same bits, in a schedule of any length."""
    index = torch.arange(first, first + SLOTS).clamp(max=len(schedule) - 2)
    return torch.stack((schedule[index], schedule[index + 1])).float()


class StepGraph:
    """One flow-map DiT call recorded as a CUDA graph on static inputs. A replay launches the kernels of the eager
    call, on the same shapes, without the CPU work between them. What the call makes from the inputs that the steps of
    one sampling call do not change (DiT.invariants) is a graph of its own, replayed once per sampling call. With
    slot, a row of DiT.schedule_table, the call reads what depends on its two times from the buffer `slot`, and the
    invariants are those of the ids alone: a pack with the id tensors of the last one (the same objects, which the
    pipeline makes once per shape) keeps them without a replay."""

    def __init__(self, dit: DiT, packed: Packed, target: Tensor, slot: Tensor | None = None):
        clone = lambda tensors: {m: t.clone() for m, t in tensors.items()}
        self.packed = Packed(clone(packed.data), clone(packed.ids), clone(packed.timesteps), packed.mode_indices)
        self.target = target.clone()
        self.slot = None if slot is None else slot.clone()
        self.ids = dict(packed.ids)  # the tensors whose values the invariants were made from
        self.fixed = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.fixed):
            self.static = dit.invariants(self.packed, slot is not None)
        if self.static:
            self.fixed.replay()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = dit(self.packed, timesteps_ref=self.target, static=self.static, slot=self.slot)

    def load(self, packed: Packed) -> None:
        known = self.slot is not None and all(t is self.ids[m] or not t.shape[0] for m, t in packed.ids.items())
        for m in packed.data:
            self.packed.data[m].copy_(packed.data[m])
            self.packed.timesteps[m].copy_(packed.timesteps[m])
            if not known:
                self.packed.ids[m].copy_(packed.ids[m])
        if self.static and not known:
            self.fixed.replay()
        self.ids = dict(packed.ids)


class Plan:
    """DiT.schedule_table recorded as a CUDA graph on static inputs: one for each text length, whatever the image.
    The rotations of the text ids are a graph of their own, replayed when a pack brings another ids tensor than the
    last one (the text encoder gives the same tensor for a length every time)."""

    def __init__(self, dit: DiT, packed: Packed, times: Tensor):
        self.text, self.ids, self.timesteps = (t["text"].clone() for t in (packed.data, packed.ids, packed.timesteps))
        self.times = times.clone()
        self.source = packed.ids["text"]
        self.fixed = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.fixed):
            self.freqs = rope_embed(self.ids[None])[0, 0]
        self.fixed.replay()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.table = dit.schedule_table(self.text, self.ids, self.timesteps, self.times, self.freqs)
        self.graph.replay()

    def run(self, packed: Packed, times: Tensor) -> Tensor:
        self.text.copy_(packed.data["text"])
        self.timesteps.copy_(packed.timesteps["text"])
        self.times.copy_(times)
        if packed.ids["text"] is not self.source:
            self.ids.copy_(packed.ids["text"])
            self.fixed.replay()
            self.source = packed.ids["text"]
        self.graph.replay()
        return self.table


def _graph_key(packed: Packed) -> tuple:
    tensors = (packed.data, packed.ids, packed.timesteps)
    return (tuple((m, tuple(t.shape), t.dtype) for group in tensors for m, t in group.items()),
            tuple((m, tuple(b)) for m, b in packed.mode_indices.items()))


def _schedule_table(dit: DiT, packed: Packed, times: Tensor) -> Tensor:
    """DiT.schedule_table of the text of the pack and of times, on the device: by the graph of this text length from
    its second call on."""
    plans = dit.__dict__.setdefault("_plans", {})
    text = (packed.data["text"], packed.ids["text"], packed.timesteps["text"])
    key = tuple((tuple(t.shape), t.dtype) for t in text)
    plan = plans.get(key)
    if plan is not None:
        return plan.run(packed, times)
    table = dit.schedule_table(*text, times)  # the eager call warms every kernel up
    if key not in plans:
        try:
            plans[key] = Plan(dit, packed, times)
        except Exception as error:  # this text length stays eager
            plans[key] = None
            print(f"CUDA graph capture of the schedule table failed, running eagerly: {error!r}", flush=True)
    return table


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def denoise_flow_map(dit: DiT, packed: Packed, schedule: Tensor) -> Tensor:
    device = packed.data["image"].device
    graphs = dit.__dict__.setdefault("_step_graphs", {}) if packed.data["image"].is_cuda else None
    key = _graph_key(packed) if graphs is not None else None
    graph = graphs.get(key) if graphs is not None else None
    if graph is not None:
        graph.load(packed)
    slots = dit.slots(packed) if graph is None else graph.slot is not None
    if not slots:
        device_schedule = schedule.to(device)  # one copy: a pageable H2D copy per step syncs the stream
    for step in range(len(schedule) - 1):
        t, dt = schedule[step].item(), (schedule[step + 1] - schedule[step]).item()
        index = step % SLOTS
        if slots and not index:  # the table of the next SLOTS steps
            table = _schedule_table(dit, packed, slot_times(schedule, step).to(device))
        if graph is None:
            packed.timesteps["image"].fill_(t)
            target = schedule[step + 1].reshape(1).to(device)
            slot = table[index] if slots else None
            packed.data["image"] = packed.data["image"] + dt * dit(packed, timesteps_ref=target, slot=slot)
            if graphs is not None and key not in graphs:  # the eager step above has warmed every kernel up
                try:
                    graph = graphs[key] = StepGraph(dit, packed, target, slot)
                except Exception as error:  # this shape stays eager
                    graphs[key] = None
                    print(f"CUDA graph capture failed, running eagerly: {error!r}", flush=True)
            continue
        if slots:
            graph.slot.copy_(table[index])
        else:
            graph.packed.timesteps["image"].fill_(t)
            graph.target.copy_(device_schedule[step + 1:step + 2])
        graph.graph.replay()
        graph.packed.data["image"].copy_(graph.packed.data["image"] + dt * graph.out)
    return packed.data["image"] if graph is None else graph.packed.data["image"].clone()
