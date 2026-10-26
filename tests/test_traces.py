import json

from bench import traces


def test_convert_chat_completion_and_bad_lines():
    lines = [
        json.dumps({"request": {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 50},
                    "response": {"usage": {"completion_tokens": 12}}}),
        json.dumps({"prompt": "complete this", "output_tokens": 7}),
        json.dumps({"messages": [{"role": "system", "content": "be brief"},
                                 {"role": "user", "content": [{"type": "text", "text": "q"}]}], "max_tokens": 9}),
        "not json",
        json.dumps({"foo": 1}),
        "",
    ]
    rows, skipped = traces.convert(lines)
    assert rows == [
        {"prompt": "hi", "output_tokens": 12},
        {"prompt": "complete this", "output_tokens": 7},
        {"prompt": "system: be brief\n\nuser: q", "output_tokens": 9},
    ]
    assert skipped == 2
