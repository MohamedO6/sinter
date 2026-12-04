from pathlib import Path

from harness.workload import definition
from targets.flux3_klein.make_cases import PAD, draw, table


def words(prompts: list[str]) -> list[int]:
    """Stands in for the tokenizer: one token for each word, and 12 for the chat template."""
    return [len(prompt.split()) + 12 for prompt in prompts]


def test_each_kind_gets_a_practice_and_a_hidden_case_of_its_size_and_text_length():
    cases, kinds = draw(words), definition("flux3_klein")["kinds"]
    assert len(kinds) == 24 and len({case.id for case in cases}) == len(cases) == 48
    for kind, width, height, tokens in [(k["kind"], k["width"], k["height"], k["text_tokens"]) for k in kinds]:
        practice, hidden = [case for case in cases if case.kind == kind]
        assert (practice.group, hidden.group) == ("practice", "hidden") and practice.prompt != hidden.prompt
        for case in (practice, hidden):
            assert case.params == {"width": width, "height": height} and width % 16 == 0 and height % 16 == 0
            assert tokens - PAD < words([case.prompt])[0] <= tokens


def test_the_readme_has_the_table_of_the_kinds():
    assert table() in (Path(__file__).parent.parent / "targets" / "flux3_klein" / "README.md").read_text()
