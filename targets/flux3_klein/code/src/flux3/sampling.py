"""Euler sampling: CFG on a two-sample pack [unconditional, conditional], or a flow map on one sample."""

import torch
from torch import Tensor

from flux3.dit import DiT, Packed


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


class StepGraph:
    """One flow-map DiT call recorded as a CUDA graph on static inputs. A replay launches the kernels of the eager
    call, on the same shapes, without the CPU work between them. What the call makes from the inputs that the steps of
    one sampling call do not change (DiT.invariants) is a graph of its own, replayed once per sampling call."""

    def __init__(self, dit: DiT, packed: Packed, target: Tensor):
        clone = lambda tensors: {m: t.clone() for m, t in tensors.items()}
        self.packed = Packed(clone(packed.data), clone(packed.ids), clone(packed.timesteps), packed.mode_indices)
        self.target = target.clone()
        self.fixed = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.fixed):
            self.static = dit.invariants(self.packed)
        if self.static:
            self.fixed.replay()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph):
            self.out = dit(self.packed, timesteps_ref=self.target, static=self.static)

    def load(self, packed: Packed) -> None:
        for m in packed.data:
            self.packed.data[m].copy_(packed.data[m])
            self.packed.ids[m].copy_(packed.ids[m])
            self.packed.timesteps[m].copy_(packed.timesteps[m])
        if self.static:
            self.fixed.replay()


def _graph_key(packed: Packed) -> tuple:
    tensors = (packed.data, packed.ids, packed.timesteps)
    return (tuple((m, tuple(t.shape), t.dtype) for group in tensors for m, t in group.items()),
            tuple((m, tuple(b)) for m, b in packed.mode_indices.items()))


@torch.inference_mode()
@torch.autocast("cuda", dtype=torch.bfloat16)
def denoise_flow_map(dit: DiT, packed: Packed, schedule: Tensor) -> Tensor:
    graphs = dit.__dict__.setdefault("_step_graphs", {}) if packed.data["image"].is_cuda else None
    key = _graph_key(packed) if graphs is not None else None
    graph = graphs.get(key) if graphs is not None else None
    if graph is not None:
        graph.load(packed)
    device_schedule = schedule.to(packed.data["image"].device)  # one copy: a pageable H2D copy per step syncs the stream
    for step in range(len(schedule) - 1):
        t, dt = schedule[step].item(), (schedule[step + 1] - schedule[step]).item()
        if graph is None:
            packed.timesteps["image"].fill_(t)
            target = schedule[step + 1].reshape(1).to(packed.data["image"].device)
            packed.data["image"] = packed.data["image"] + dt * dit(packed, timesteps_ref=target)
            if graphs is not None and key not in graphs:  # the eager step above has warmed every kernel up
                try:
                    graph = graphs[key] = StepGraph(dit, packed, target)
                except Exception as error:  # this shape stays eager
                    graphs[key] = None
                    print(f"CUDA graph capture failed, running eagerly: {error!r}", flush=True)
            continue
        graph.packed.timesteps["image"].fill_(t)
        graph.target.copy_(device_schedule[step + 1:step + 2])
        graph.graph.replay()
        graph.packed.data["image"].copy_(graph.packed.data["image"] + dt * graph.out)
    return packed.data["image"] if graph is None else graph.packed.data["image"].clone()
