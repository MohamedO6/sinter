import pytest

from harness.cases import Case, dumps, loads


def test_cases_survive_a_round_trip():
    cases = [Case("a", "a red bicycle", 7, 1024, 1024, "practice"), Case("b", "a boat", 1, 1344, 768, "hidden", True)]
    assert loads(dumps(cases)) == cases


def test_an_unknown_group_is_rejected():
    with pytest.raises(ValueError):
        Case("a", "a red bicycle", 7, 1024, 1024, "secret")


def test_duplicate_ids_are_rejected():
    case = Case("a", "a red bicycle", 7, 1024, 1024, "practice")
    with pytest.raises(ValueError):
        loads(dumps([case, case]))
