from bench import evals


def test_answer_parsing():
    assert evals.last_number("so 3 + 4 = 7\n#### 1,234.") == "1234"
    assert evals.last_number("The answer is 42") == "42"
    assert evals.same_number("18.0", "18")
    assert evals.content({"content": "<think>12</think> 7"}) == "7"


def test_needle_items_are_fixed_and_contain_the_answer():
    cfg = {"needle_items": 3, "needle_tokens": 2000}
    a, b = evals.needle_items(cfg), evals.needle_items(cfg)
    assert a == b
    for item in a:
        assert f"The access code for {item['name']} is {item['answer']}." in item["text"]


def test_tool_arg_matching():
    assert evals._same("paris", "Paris")
    assert evals._same("250.0", 250)
    assert not evals._same("x", 250)
