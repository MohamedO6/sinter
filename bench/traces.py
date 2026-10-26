"""Turn request logs into the JSONL prompt file of a `dataset: custom` workload.

Each input line is one request: an OpenAI-style chat body (`messages`) or completion body (`prompt`). The output
length comes from `usage.completion_tokens`, `output_tokens`, or `max_tokens`, in that order, when present.
"""

from __future__ import annotations

import json
from typing import Any, Iterable


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):  # content parts
        return "".join(p.get("text", "") for p in content if isinstance(p, dict))
    return ""


def to_row(record: dict[str, Any]) -> dict[str, Any] | None:
    """One prompt row, or None when the record has no prompt.

    A multi-turn chat becomes one prompt with a `role: content` line per message, because the custom dataset takes a
    single prompt per request.
    """
    body = record.get("request", record)
    if isinstance(body.get("prompt"), str):
        prompt = body["prompt"]
    elif body.get("messages"):
        msgs = body["messages"]
        prompt = _text(msgs[0].get("content")) if len(msgs) == 1 else "\n\n".join(
            f"{m.get('role', 'user')}: {_text(m.get('content'))}" for m in msgs)
    else:
        return None
    usage = (record.get("response") or record).get("usage") or {}
    out = usage.get("completion_tokens") or record.get("output_tokens") or body.get("max_tokens")
    row: dict[str, Any] = {"prompt": prompt}
    if out:
        row["output_tokens"] = int(out)
    return row


def convert(lines: Iterable[str]) -> tuple[list[dict[str, Any]], int]:
    """The rows, and the number of lines skipped because they had no prompt or were not JSON."""
    rows, skipped = [], 0
    for line in lines:
        if not line.strip():
            continue
        try:
            row = to_row(json.loads(line))
        except (json.JSONDecodeError, AttributeError):
            row = None
        if row is None:
            skipped += 1
        else:
            rows.append(row)
    return rows, skipped
