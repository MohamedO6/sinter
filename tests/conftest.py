import shutil
from pathlib import Path

import pytest

from harness.adapter import starting_code
from harness.cases import Case, dumps
from harness.gpu.evaluate import run_job
from harness.store import LocalStore

HIDDEN = [Case(f"h{i}", prompt, 10 + i, 96, 96, "hidden") for i, prompt in enumerate(
    ["a tin robot", "a field of tulips", "a brass key", "a stone bridge", "a wool scarf", "a glass marble"])]
HIDDEN.append(Case("h6", "a kite over the sea", 16, 128, 64, "hidden", True))

FAST = ("        for _ in range(4):  # the same row, computed four times\n    ", "        if True:\n    ")
FEWER_STEPS = ("STEPS = 8", "STEPS = 7")


def edited(tmp_path: Path, name: str, old: str, new: str) -> Path:
    """A copy of the fake model's code with one edit."""
    code = tmp_path / name
    shutil.copytree(starting_code("fake"), code)
    source = (code / "fakemodel.py").read_text()
    assert old in source
    (code / "fakemodel.py").write_text(source.replace(old, new))
    return code


@pytest.fixture
def store(tmp_path) -> LocalStore:
    """A store that holds the hidden cases and the original images of the fake model."""
    store = LocalStore(tmp_path / "store")
    store.put("hidden.json", dumps(HIDDEN).encode())
    run_job(base_job(store, mode="originals", arms={"original": str(starting_code("fake"))}, out="originals-run"),
            tmp_path)
    return store


def base_job(store: LocalStore, **fields) -> dict:
    return {"target": "fake", "store": str(store.root), "hidden_cases": "hidden.json", "originals": "originals",
            **fields}
