import json

import pytest

from harness.cases import Case, dumps, loads


def test_cases_survive_a_round_trip():
    cases = [Case("a", "a red bicycle", 7, "practice", "1", {"width": 1024, "height": 1024}),
             Case("b", "a boat", 1, "hidden", "2", {"batch": 4, "prompt_tokens": 2048, "new_tokens": 128})]
    assert loads(dumps(cases)) == cases


def test_the_parameters_of_a_case_sit_next_to_its_fields():
    case, = loads('[{"id": "a", "prompt": "a boat", "seed": 1, "width": 1344, "height": 768, "group": "hidden"}]')
    assert (case.kind, case.params, case.label, case.size) == ("1", {"width": 1344, "height": 768}, "1344x768",
                                                               1344 * 768)
    assert json.loads(dumps([case]))[0] == {"id": "a", "prompt": "a boat", "seed": 1, "width": 1344, "height": 768,
                                            "group": "hidden", "kind": "1"}


def test_an_unknown_group_is_rejected():
    with pytest.raises(ValueError):
        Case("a", "a red bicycle", 7, "secret", "1", {"width": 1024, "height": 1024})


def test_duplicate_ids_are_rejected():
    case = Case("a", "a red bicycle", 7, "practice", "1", {"width": 1024, "height": 1024})
    with pytest.raises(ValueError):
        loads(dumps([case, case]))
