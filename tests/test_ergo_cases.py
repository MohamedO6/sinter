import hashlib

from harness.cases import Case
from targets.ergo import workload
from targets.ergo.make_cases import KINDS, draw, table


def test_each_kind_gets_a_practice_and_a_hidden_case_with_its_workload():
    cases = draw()
    assert len({case.id for case in cases}) == len(cases) == 2 * len(KINDS)
    for kind, batch, prompt, new, _ in KINDS:
        practice, hidden = [case for case in cases if case.kind == kind]
        assert (practice.group, hidden.group) == ("practice", "hidden")
        for case in (practice, hidden):
            assert case.params == {"batch": batch, "prompt_tokens": prompt, "new_tokens": new}
    assert table().count("\n") == len(KINDS) + 1


def test_the_ids_of_a_case_never_change():
    case = Case("x", "", 12345, "practice", "1", {"batch": 3, "prompt_tokens": 100, "new_tokens": 20})
    ids = workload.case_ids(case)
    assert ids.shape == (3, 120) and (ids[:, 0] == workload.BOS).all()
    assert hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest()[:16] == "be1ae3ef5a652f36"


def test_each_request_starts_at_its_own_place_and_every_kind_fits_in_the_text():
    for kind, batch, prompt, new, _ in KINDS:
        ids = workload.case_ids(Case("x", "", 7, "practice", kind,
                                     {"batch": batch, "prompt_tokens": prompt, "new_tokens": new}))
        assert ids.shape == (batch, prompt + new) and len({tuple(row[1:9]) for row in ids}) == batch
    assert (workload.TOKENS.parent / "text.txt").stat().st_size < 2**20
