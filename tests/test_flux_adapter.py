import sys
from types import ModuleType, SimpleNamespace

from targets.flux3_klein.adapter import no_fill_of_copies


class Parameter:
    pass


def test_a_load_fills_parameters_and_skips_copies(monkeypatch):
    filled = []
    initialization = ModuleType("transformers.initialization")
    initialization.normal_ = lambda tensor, *args, **kwargs: filled.append(tensor) or tensor
    transformers = ModuleType("transformers")
    transformers.initialization = initialization
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setitem(sys.modules, "transformers.initialization", initialization)
    torch = SimpleNamespace(nn=SimpleNamespace(Parameter=Parameter))
    weight, copy = Parameter(), object()
    original = initialization.normal_
    with no_fill_of_copies(torch):
        assert initialization.normal_(weight, std=0.02) is weight
        assert initialization.normal_(copy, std=0.02) is copy
    assert filled == [weight] and initialization.normal_ is original
