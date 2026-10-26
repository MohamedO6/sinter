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


def test_chat_retries_connection_errors(monkeypatch):
    import io
    import json as js
    import urllib.error

    calls = []

    def flaky(req, timeout):
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.URLError(ConnectionResetError(54, "reset"))
        return io.BytesIO(js.dumps({"choices": [{"message": {"content": "ok"}}]}).encode())

    monkeypatch.setattr(evals.urllib.request, "urlopen", flaky)
    monkeypatch.setattr(evals.time, "sleep", lambda s: None)
    client = evals.Client(1, "m", {"max_tokens": 8, "chat_template_kwargs": {}})
    assert client.chat([{"role": "user", "content": "q"}]) == {"content": "ok"}
    assert len(calls) == 3


def test_a_failing_task_is_recorded_not_raised(tmp_path, monkeypatch):
    import json as js

    def boom(client, task):
        raise KeyError("tool_calls")

    monkeypatch.setattr(evals, "run_task", boom)
    evals.run_all(1, "m", {"tasks": ["tools"], "max_tokens": 8, "chat_template_kwargs": {}}, tmp_path)
    assert js.loads((tmp_path / "tools.json").read_text()) == {"task": "tools", "error": "KeyError('tool_calls')"}
