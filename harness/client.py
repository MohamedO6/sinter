#!/usr/bin/env python3
"""The agent's side of a harness command. It leaves a request file and waits for the answer file, and prints a notice
of the harness about the request as soon as it appears.

It is copied into the workspace as .harness/bin/<command>, and the name of the copy is the command.
"""

import json
import os
import sys
import time
import uuid
from pathlib import Path

home = Path(__file__).resolve().parent.parent
request = uuid.uuid4().hex
draft = home / "requests" / f"{request}.tmp"
draft.write_text(json.dumps({"command": Path(sys.argv[0]).name, "arguments": sys.argv[1:]}))
os.rename(draft, draft.with_suffix(".json"))
answer, notice = home / "answers" / f"{request}.json", home / "answers" / f"{request}.notice"
shown = ""  # the part of the notice printed so far: the harness writes a notice, such as a wait for the GPU, at once


def show_notice() -> None:
    global shown
    if notice.exists() and len(text := notice.read_text()) > len(shown):
        print(text[len(shown):], end="", flush=True)
        shown = text


while not answer.exists():
    show_notice()
    time.sleep(0.05)
show_notice()
reply = json.loads(answer.read_text())
print(reply["text"])
sys.exit(reply["code"])
