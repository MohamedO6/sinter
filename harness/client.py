#!/usr/bin/env python3
"""The agent's side of a harness command. It leaves a request file and waits for the answer file.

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
answer = home / "answers" / f"{request}.json"
while not answer.exists():
    time.sleep(0.5)
reply = json.loads(answer.read_text())
print(reply["text"])
sys.exit(reply["code"])
