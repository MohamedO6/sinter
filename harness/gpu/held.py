"""Values that a process holds for the rest of its life: in a warm session (``harness.gpu.session``), for every later
script too. Each value is held with a fingerprint of its arrays and tensors, and ``changed`` drops a value whose
arrays or tensors a script changed in place, so that the next script makes it again.

Two kinds of value are held:

- The weights that the loaders of ``LOADERS`` read from a file or a folder under ``$WEIGHTS_DIR``. In a warm session
  (``install``) a second call with the same arguments returns what the first read, so the weights are read once. A
  dict comes back as a new dict of the same arrays. What the code does with the weights after that, such as a
  conversion or a repacking, runs again in each script.
- The values that a script keeps with ``bench.keep``, each under its name and the version of the code that made it.
"""

import functools
import hashlib
import importlib.abc
import importlib.util
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable

import numpy as np

# A module, and the functions in it that read the weights in the file or the folder that their first argument names
LOADERS = {"safetensors.torch": ("load_file",), "safetensors.numpy": ("load_file",), "torch": ("load",),
           "transformers.modeling_utils": ("PreTrainedModel.from_pretrained",),
           "diffusers.models.modeling_utils": ("ModelMixin.from_pretrained",)}
PATH_ARGUMENTS = ("filename", "f", "pretrained_model_name_or_path")
CHUNK = 1 << 23  # 8-byte words of an array or a tensor summed at a time


@dataclass
class Held:
    value: Any
    version: str
    fingerprint: str


HELD: dict[str, Held] = {}


def keep(name: str, make: Callable[[], Any], version: str = "") -> Any:
    """The value held under ``name``, made with ``make`` when there is none or when it was made for another
    ``version``."""
    if name not in HELD or HELD[name].version != version:
        HELD.pop(name, None)  # the earlier value can go before the next is made
        value = make()
        HELD[name] = Held(value, version, fingerprint(value))
    return HELD[name].value


def changed() -> list[str]:
    """Drops the held values whose arrays or tensors changed since they were made, and returns their names."""
    names = [name for name, held in HELD.items() if fingerprint(held.value) != held.fingerprint]
    for name in names:
        del HELD[name]
    return names


def fingerprint(value: Any) -> str:
    """A digest of the arrays and tensors in ``value``, found in dicts, lists and tuples and in the state of a torch
    module: their names, shapes, types and bytes. It is the same on every device."""
    parts = []

    def walk(item, where: str) -> None:
        torch = sys.modules.get("torch")
        if isinstance(item, dict):
            for key in sorted(item, key=str):
                walk(item[key], f"{where}/{key}")
        elif isinstance(item, (list, tuple)):
            for index, part in enumerate(item):
                walk(part, f"{where}/{index}")
        elif isinstance(item, np.ndarray):
            parts.append(f"{where} {item.dtype} {item.shape} {array_sums(item)}")
        elif torch is not None and isinstance(item, torch.Tensor):
            parts.append(f"{where} {item.dtype} {tuple(item.shape)} {tensor_sums(torch, item)}")
        elif torch is not None and isinstance(item, torch.nn.Module):
            walk(dict(item.state_dict()), where)

    walk(value, "")
    return hashlib.sha256("\n".join(parts).encode()).hexdigest()


def array_sums(array: np.ndarray) -> tuple[int, int, str]:
    """The sum of the 8-byte words of ``array``, their sum weighted by their place, which also changes when two
    move, both modulo 2**64, and the bytes after the last whole word. Summing words, not bytes, keeps the
    fingerprint of the weights of a model on a CPU to a fraction of a second per GB."""
    data = np.ascontiguousarray(array).reshape(-1).view(np.uint8)
    end = data.size // 8 * 8
    words = data[:end].view(np.int64)
    weights = np.arange(min(CHUNK, words.size), dtype=np.int64) % 251 + 1
    total = placed = 0
    for start in range(0, words.size, CHUNK):
        part = words[start:start + CHUNK]
        total, placed = total + int(part.sum()), placed + int((part * weights[:part.size]).sum())
    return total % 2**64, placed % 2**64, data[end:].tobytes().hex()


def tensor_sums(torch, tensor) -> tuple[int, int, str]:
    """``array_sums`` of a tensor, on its own device. A tensor without data (on the meta device) has none."""
    if tensor.device.type == "meta":
        return 0, 0, ""
    data = tensor.detach().contiguous().reshape(-1).view(torch.uint8)
    end = data.numel() // 8 * 8
    words = data[:end] if data.storage_offset() % 8 == 0 else data[:end].clone()
    words = words.view(torch.int64)
    weights = torch.arange(min(CHUNK, words.numel()), device=data.device, dtype=torch.int64) % 251 + 1
    total = placed = torch.zeros((), dtype=torch.int64, device=data.device)
    for start in range(0, words.numel(), CHUNK):
        part = words[start:start + CHUNK]
        total = total + part.sum()
        placed = placed + (part * weights[:part.numel()]).sum()
    return int(total) % 2**64, int(placed) % 2**64, bytes(data[end:].tolist()).hex()


def weight_path(args: tuple, kwargs: dict) -> Path | None:
    """The file or the folder under ``$WEIGHTS_DIR`` that a call of a loader reads, or None."""
    given = args[0] if args else next((kwargs[key] for key in PATH_ARGUMENTS if key in kwargs), None)
    if not os.environ.get("WEIGHTS_DIR") or not isinstance(given, (str, os.PathLike)):
        return None
    path = Path(given).resolve()
    return path if path.is_relative_to(Path(os.environ["WEIGHTS_DIR"]).resolve()) else None


def remembered(name: str, read: Callable, args: tuple, kwargs: dict) -> Any:
    """What ``read`` returns, held when the call reads the weights under ``$WEIGHTS_DIR``."""
    path = weight_path(args, kwargs)
    if path is None:
        return read(*args, **kwargs)
    rest = [repr(arg) for arg in args[1:]] + [f"{key}={value!r}" for key, value in sorted(kwargs.items())
                                              if key not in PATH_ARGUMENTS]
    value = keep(f"{name}({', '.join([str(path), *rest])})", lambda: read(*args, **kwargs))
    return dict(value) if isinstance(value, dict) else value


def patch(module, names: tuple[str, ...]) -> None:
    """Makes the loaders ``names`` of ``module`` hold what they read."""
    for name in names:
        owner_name, _, function = name.rpartition(".")
        owner = getattr(module, owner_name, None) if owner_name else module
        inner = vars(owner).get(function) if owner is not None else None
        if inner is None or getattr(inner, "held", False):
            continue
        if isinstance(inner, classmethod):
            read = inner.__func__

            def call(cls, *args, read=read, function=function, **kwargs):
                return remembered(f"{cls.__module__}.{cls.__qualname__}.{function}",
                                  lambda *a, **k: read(cls, *a, **k), args, kwargs)

            wrapped = classmethod(functools.wraps(read)(call))
            wrapped.held = True
        else:
            def wrapped(*args, inner=inner, label=f"{module.__name__}.{name}", **kwargs):
                return remembered(label, inner, args, kwargs)

            wrapped = functools.wraps(inner)(wrapped)
            wrapped.held = True
        setattr(owner, function, wrapped)


class Patcher(importlib.abc.MetaPathFinder):
    """Patches the loaders of a module of ``LOADERS`` as soon as it is imported."""

    def find_spec(self, name, path, target=None):
        if name not in LOADERS:
            return None
        sys.meta_path.remove(self)
        try:
            spec = importlib.util.find_spec(name)
        finally:
            sys.meta_path.insert(0, self)
        if spec is not None and spec.loader is not None and hasattr(spec.loader, "exec_module"):
            run = spec.loader.exec_module

            def exec_module(module):
                run(module)
                patch(module, LOADERS[name])

            spec.loader.exec_module = exec_module
        return spec


def install() -> None:
    """Makes the loaders hold what they read in this process: those imported now, and those imported later."""
    if not any(isinstance(finder, Patcher) for finder in sys.meta_path):
        sys.meta_path.insert(0, Patcher())
    for name, names in LOADERS.items():
        if name in sys.modules:
            patch(sys.modules[name], names)
