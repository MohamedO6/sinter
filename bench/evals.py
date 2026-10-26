"""Quality checks against the live server, after the benchmark: math, long-context retrieval, and tool calling.

A faster config that breaks the model is a loss. These scores let `bench compare` see it.
Each task writes `evals/<task>.json` with its score. Tasks use the server's OpenAI-compatible chat API at temperature 0.
"""

from __future__ import annotations

import json
import random
import re
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

from bench.gsm8k_data import PROBLEMS

RETRIES = 3  # for connection errors and 5xx answers; a 400 means the task cannot run
_THINK = re.compile(r"<think>.*?</think>", re.S)
_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


class Skip(Exception):
    """The server cannot run this task, for example tool calling without a tool parser."""


class Client:
    def __init__(self, port: int, model: str, cfg: dict[str, Any]):
        self.url = f"http://localhost:{port}/v1/chat/completions"
        self.model = model
        self.cfg = cfg

    def chat(self, messages: list[dict[str, Any]], **extra: Any) -> dict[str, Any]:
        body = {"model": self.model, "messages": messages, "temperature": 0, "max_tokens": self.cfg["max_tokens"],
                **extra}
        if self.cfg["chat_template_kwargs"]:
            body["chat_template_kwargs"] = self.cfg["chat_template_kwargs"]
        req = urllib.request.Request(self.url, json.dumps(body).encode(), {"Content-Type": "application/json"})
        for attempt in range(RETRIES + 1):
            try:
                with urllib.request.urlopen(req, timeout=600) as resp:
                    return json.loads(resp.read())["choices"][0]["message"]
            except urllib.error.HTTPError as e:
                if e.code == 400:
                    raise Skip(e.read().decode(errors="replace")[:300]) from e
                if e.code < 500 or attempt == RETRIES:
                    raise
            except (urllib.error.URLError, ConnectionError, TimeoutError):
                if attempt == RETRIES:
                    raise
            time.sleep(2**attempt)
        raise AssertionError("unreachable")


def content(message: dict[str, Any]) -> str:
    return _THINK.sub("", message.get("content") or "").strip()


def last_number(text: str) -> str | None:
    found = _NUMBER.findall(text.split("####")[-1]) or _NUMBER.findall(text)
    return found[-1].replace(",", "").rstrip(".") if found else None


def same_number(a: str | None, b: str) -> bool:
    try:
        return a is not None and abs(float(a) - float(b)) < 1e-6
    except ValueError:
        return False


def gsm8k_items(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return [{"question": q, "answer": a} for q, a in PROBLEMS[:cfg["limit"]]]


def gsm8k_check(client: Client, item: dict[str, Any]) -> tuple[bool, str]:
    prompt = f"{item['question']}\nSolve the problem. Write the final answer as a number after '####'."
    text = content(client.chat([{"role": "user", "content": prompt}]))
    return same_number(last_number(text), item["answer"]), text[-200:]


_WORDS = ("river stone window paper garden signal orbit lantern meadow copper violet harbor engine maple "
          "canyon ribbon falcon marble thunder pepper cedar puzzle glacier rocket velvet").split()
_NAMES = "Avery Blake Casey Devon Emery Finley Harper Jordan Kendall Logan Morgan Parker Quinn Riley Sawyer".split()


def needle_items(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    """Synthetic retrieval: four access codes hidden in about `needle_tokens` tokens of filler. Seeded, so fixed."""
    items = []
    for i in range(cfg["needle_items"]):
        rng = random.Random(i)
        words = [rng.choice(_WORDS) for _ in range(int(cfg["needle_tokens"] * 0.75))]
        sentences = [" ".join(words[j:j + 12]).capitalize() + "." for j in range(0, len(words), 12)]
        names = rng.sample(_NAMES, 4)
        codes = [str(rng.randint(100000, 999999)) for _ in names]
        for name, code in zip(names, codes):
            sentences.insert(rng.randrange(len(sentences)), f"The access code for {name} is {code}.")
        k = rng.randrange(4)
        items.append({"text": " ".join(sentences), "name": names[k], "answer": codes[k]})
    return items


def needle_check(client: Client, item: dict[str, Any]) -> tuple[bool, str]:
    prompt = f"{item['text']}\n\nWhat is the access code for {item['name']}? Answer with the code only."
    text = content(client.chat([{"role": "user", "content": prompt}]))
    return item["answer"] in text, text[-200:]


def _fn(name: str, description: str, **props: dict[str, Any]) -> dict[str, Any]:
    return {"type": "function", "function": {"name": name, "description": description, "parameters": {
        "type": "object", "properties": props, "required": list(props)}}}


TOOLS = [
    _fn("get_weather", "Get the current weather in a city.", city={"type": "string"},
        unit={"type": "string", "enum": ["celsius", "fahrenheit"]}),
    _fn("get_stock_price", "Get the latest price of a stock.", ticker={"type": "string"}),
    _fn("convert_currency", "Convert an amount of money.", amount={"type": "number"},
        source={"type": "string", "description": "ISO currency code"},
        target={"type": "string", "description": "ISO currency code"}),
    _fn("set_timer", "Start a timer.", minutes={"type": "integer"}),
]
TOOL_CASES = [
    *({"prompt": f"What's the weather in {city} right now, in {unit}?", "name": "get_weather",
       "args": {"city": city, "unit": unit}}
      for city, unit in [("Paris", "celsius"), ("Chicago", "fahrenheit"), ("Tokyo", "celsius"), ("Denver", "fahrenheit")]),
    *({"prompt": f"How much is {company} stock trading at? The ticker is {ticker}.", "name": "get_stock_price",
       "args": {"ticker": ticker}}
      for company, ticker in [("Apple", "AAPL"), ("Nvidia", "NVDA"), ("Microsoft", "MSFT"), ("Tesla", "TSLA")]),
    *({"prompt": f"Convert {amount} {src} to {dst}.", "name": "convert_currency",
       "args": {"amount": amount, "source": src, "target": dst}}
      for amount, src, dst in [(250, "USD", "EUR"), (1000, "JPY", "USD"), (75.5, "GBP", "CAD"), (40, "EUR", "CHF")]),
    *({"prompt": f"Set a timer for {m} minutes.", "name": "set_timer", "args": {"minutes": m}} for m in (5, 12, 30, 45)),
]


def tools_items(cfg: dict[str, Any]) -> list[dict[str, Any]]:
    return TOOL_CASES


def _same(a: Any, b: Any) -> bool:
    if isinstance(b, (int, float)) and not isinstance(b, bool):
        try:
            return abs(float(a) - b) < 1e-6
        except (TypeError, ValueError):
            return False
    return str(a).strip().lower() == str(b).lower()


def tools_check(client: Client, item: dict[str, Any]) -> tuple[bool, str]:
    msg = client.chat([{"role": "user", "content": item["prompt"]}], tools=TOOLS, tool_choice="auto")
    calls = msg.get("tool_calls") or []
    if not calls:
        return False, content(msg)[-200:]
    fn = calls[0]["function"]
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except json.JSONDecodeError:
        return False, fn.get("arguments", "")[:200]
    ok = fn["name"] == item["name"] and all(_same(args.get(k), v) for k, v in item["args"].items())
    return ok, json.dumps(fn)[:200]


TASKS: dict[str, tuple[Callable[[dict[str, Any]], list[dict[str, Any]]], Callable[..., tuple[bool, str]]]] = {
    "gsm8k": (gsm8k_items, gsm8k_check),
    "needle": (needle_items, needle_check),
    "tools": (tools_items, tools_check),
}


def run_task(client: Client, task: str) -> dict[str, Any]:
    make, check = TASKS[task]
    items = make(client.cfg)
    try:
        with ThreadPoolExecutor(client.cfg["concurrency"]) as pool:
            results = list(pool.map(lambda item: check(client, item), items))
    except Skip as e:
        return {"task": task, "skipped": str(e)}
    correct = sum(ok for ok, _ in results)
    failures = [{"item": i, "output": out} for i, (ok, out) in enumerate(results) if not ok][:5]
    return {"task": task, "n": len(results), "correct": correct, "score": correct / len(results),
            "failures": failures}


def run_all(port: int, model: str, cfg: dict[str, Any], out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    client = Client(port, model, cfg)
    for task in cfg["tasks"]:
        try:
            result = run_task(client, task)
        except Exception as e:  # keep the throughput results; a missing score fails the quality gate instead
            result = {"task": task, "error": repr(e)}
        (out / f"{task}.json").write_text(json.dumps(result, indent=2))
