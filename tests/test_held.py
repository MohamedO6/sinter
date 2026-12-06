import sys

import numpy as np
import pytest

from harness.gpu import bench, held

LOADER = '''import numpy as np
READS = []


def load(path, scale=1):
    READS.append(path)
    return {"w": np.load(path) * scale}


class Model:
    @classmethod
    def from_pretrained(cls, path):
        READS.append(path)
        return [np.load(path)]
'''


@pytest.fixture(autouse=True)
def fresh(monkeypatch):
    monkeypatch.setattr(held, "HELD", {})
    yield
    sys.meta_path[:] = [finder for finder in sys.meta_path if not isinstance(finder, held.Patcher)]


def test_a_kept_value_is_made_once_per_version_of_its_code():
    made = []
    make = lambda: made.append(1) or np.arange(4)
    first = bench.keep("x", make, test_a_kept_value_is_made_once_per_version_of_its_code)
    assert bench.keep("x", make, test_a_kept_value_is_made_once_per_version_of_its_code) is first and len(made) == 1
    bench.keep("x", make, fresh)  # other code made it
    assert len(made) == 2


def test_a_value_that_changed_in_place_is_dropped():
    kept = held.keep("weights", lambda: {"a": np.arange(10, dtype=np.float32), "b": [np.ones(3)]})
    held.keep("other", lambda: np.zeros(2))
    assert held.changed() == []
    kept["b"][0][1] = 2.0
    assert held.changed() == ["weights"] and list(held.HELD) == ["other"]


def test_a_fingerprint_sees_a_change_of_one_byte_and_two_values_that_swap():
    array = np.arange(1001, dtype=np.int16)  # 2002 bytes: 250 words and 2 bytes after them
    swapped = array.copy()
    swapped[[3, 7]] = swapped[[7, 3]]
    one, last = array.copy(), array.copy()
    one.view(np.uint8)[11] ^= 1
    last.view(np.uint8)[-1] ^= 1
    prints = {held.fingerprint(value) for value in (array, swapped, one, last, array.astype(np.int32))}
    assert len(prints) == 5 and held.fingerprint(array.copy()) == held.fingerprint(array)


def test_a_tensor_has_the_sums_of_the_array_of_its_bytes(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(held, "CHUNK", 3)  # several parts, and a last one that is shorter
    array = np.random.default_rng(0).integers(-2**15, 2**15, 1003, dtype=np.int16)
    tensor = torch.from_numpy(array)
    assert held.tensor_sums(torch, tensor) == held.array_sums(array)
    assert held.tensor_sums(torch, tensor[1:]) == held.array_sums(array[1:])  # a view that starts in a word


def test_a_loader_reads_the_weights_under_the_weights_folder_once(tmp_path, monkeypatch):
    (tmp_path / "weightsio.py").write_text(LOADER)
    weights = tmp_path / "weights"
    weights.mkdir()
    np.save(weights / "w.npy", np.arange(3.0))
    np.save(tmp_path / "elsewhere.npy", np.arange(3.0))
    monkeypatch.setenv("WEIGHTS_DIR", str(weights))
    monkeypatch.setitem(held.LOADERS, "weightsio", ("load", "Model.from_pretrained"))
    monkeypatch.syspath_prepend(str(tmp_path))
    monkeypatch.delitem(sys.modules, "weightsio", raising=False)
    held.install()
    import weightsio

    first, again = weightsio.load(str(weights / "w.npy")), weightsio.load(weights / "w.npy")
    assert first is not again and first["w"] is again["w"] and len(weightsio.READS) == 1
    weightsio.load(weights / "w.npy", scale=2)  # other arguments read again
    weightsio.load(tmp_path / "elsewhere.npy")
    weightsio.load(tmp_path / "elsewhere.npy")  # outside the weights folder every call reads
    model = weightsio.Model.from_pretrained(weights / "w.npy")
    assert weightsio.Model.from_pretrained(weights / "w.npy") is model and len(weightsio.READS) == 5
    first["w"][0] = 9.0
    assert len(held.changed()) == 1  # the next call reads it again
    weightsio.load(weights / "w.npy")
    assert len(weightsio.READS) == 6
