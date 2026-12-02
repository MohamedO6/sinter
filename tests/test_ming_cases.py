import json
from pathlib import Path

from targets.ming_image_02_design.make_cases import ALPHA, KINDS, caption, draw, image_tokens, table


def words(prompts: list[str]) -> list[int]:
    """Stands in for the processor: one token for each word, and 26 for the chat template."""
    return [len(prompt.split()) + 26 for prompt in prompts]


def test_each_kind_gets_a_practice_and_a_hidden_case_of_its_size_and_caption_length():
    cases = draw(words)
    assert len({case.id for case in cases}) == len(cases) == 2 * len(KINDS)
    for kind, width, height, tokens, styles, _ in KINDS:
        practice, hidden = [case for case in cases if case.kind == kind]
        assert (practice.group, hidden.group) == ("practice", "hidden") and practice.prompt != hidden.prompt
        for case in (practice, hidden):
            assert case.params == {"width": width, "height": height}
            assert caption(words([case.prompt])[0]) == tokens
            if styles == ("layers",):
                assert set(json.loads(case.prompt)) == {"canvas_settings", "layers"}
            if styles == ("asset",):
                assert any(case.prompt.startswith(phrase) for phrase in ALPHA)


def test_the_caption_is_the_query_tokens_and_the_prompt_padded_to_32():
    assert caption(1) == 288 and caption(32) == 288 and caption(33) == 320 and caption(1407) == 1664


def test_the_readme_has_the_table_of_the_kinds():
    assert image_tokens(1920, 1080) == 3600 and image_tokens(2560, 1440) == 14400
    assert table() in (Path(__file__).parent.parent / "targets" / "ming_image_02_design" / "README.md").read_text()
