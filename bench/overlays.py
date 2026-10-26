"""Kernel overlays: files from this repo that replace files of the installed vLLM while one server runs.

An overlay is how a candidate kernel (for example a Triton kernel in a Python module) reaches the engine without a
new image. Each arm of a pair applies its own overlays, and the originals come back when its server stops.
"""

from __future__ import annotations

import hashlib
import shutil
import subprocess
import sys
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator


def resolve(root: Path, overlays: dict[str, str]) -> list[dict[str, Any]]:
    """`{target: source}` -> the run-config form: target under site-packages, the source's SHA-256 and content.

    `target` is relative to site-packages, for example `vllm/model_executor/layers/layernorm.py`. `source` is
    relative to the repo root.
    """
    out = []
    for target, source in sorted(overlays.items()):
        if Path(target).is_absolute() or ".." in Path(target).parts:
            raise ValueError(f"overlay target {target!r} must be a relative path under site-packages")
        if Path(target).parts[:2] == ("vllm", "benchmarks"):
            # The benchmark client measures the run, so a candidate must not change it.
            raise ValueError(f"overlay target {target!r} is part of the benchmark client")
        content = (root / source).read_text()
        out.append({"target": target, "source": source, "sha256": hashlib.sha256(content.encode()).hexdigest(),
                    "content": content})
    return out


def site_packages() -> Path:
    """The directory that holds the installed `vllm` package."""
    out = subprocess.run([sys.executable, "-c", "import vllm, os; print(os.path.dirname(os.path.dirname(vllm.__file__)))"],
                         capture_output=True, text=True, check=True).stdout.strip()
    return Path(out)


@contextmanager
def applied(overlays: list[dict[str, Any]], root: Path | None = None) -> Iterator[None]:
    """Write the overlays over the installed files, then restore the originals (or remove new files)."""
    if not overlays:
        yield
        return
    root = root or site_packages()
    backups: list[tuple[Path, Path | None]] = []
    try:
        for o in overlays:
            target = root / o["target"]
            backup = None
            if target.exists():
                backup = target.with_name(target.name + ".bench-orig")
                shutil.copy2(target, backup)
            backups.append((target, backup))
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(o["content"])
        yield
    finally:
        for target, backup in reversed(backups):
            if backup:
                shutil.move(backup, target)
            else:
                target.unlink(missing_ok=True)
