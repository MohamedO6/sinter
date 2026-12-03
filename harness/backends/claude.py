"""The Claude Code backend: one headless Claude Code session in the workspace, limited to that folder.

The session has no connectors and none of the user's own Claude settings. It reads the web with the WebSearch and
WebFetch tools. Its shell runs in the Claude Code sandbox, which can read and write only the workspace and can reach
only the hosts in ``SHELL_DOMAINS``.
"""

import json
import os
import subprocess
from pathlib import Path

from harness.agent import SHELL_DOMAINS, give, other_user
from harness.config import AGENT_EFFORT, AGENT_MODEL, ROOT

TOOLS = "Bash,Read,Edit,Write,Grep,Glob,WebSearch,WebFetch"
BASH_TIMEOUT_MS = 45 * 60 * 1000  # a test command waits for a whole evaluation
# The only variables of the user's shell that the session gets. Any other variable can hold a key.
KEPT = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TERM", "TMPDIR", "TZ", "CLAUDE_CONFIG_DIR",
        "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY", "https_proxy", "http_proxy", "no_proxy",
        "NODE_EXTRA_CA_CERTS", "SSL_CERT_FILE")
LOGIN = "CLAUDE_CODE_OAUTH_TOKEN"  # the login of Claude Code, where it is not in the user's own Claude settings


def settings(workspace: Path) -> dict:
    return {
        "disableClaudeAiConnectors": True,
        "disableAllHooks": True,
        "autoMemoryEnabled": False,
        "permissions": {
            # --restricted keeps the file tools in the workspace. The setting blockReadsOutsideWorkingDirectories
            # is left out: with the sandbox on, Claude Code 2.1.310 never starts.
            "allow": ["Edit(./**)", "WebSearch", "WebFetch"],
            "deny": [f"Read(/{ROOT}/**)", "Read(~/.aws/**)", "Read(~/.claude/**)", "Read(~/.claude.json)",
                     "Read(~/.ssh/**)", "Read(~/.modal.toml)"],
        },
        "sandbox": {
            "enabled": True,
            "autoAllowBashIfSandboxed": True,  # any shell command may run, but only inside the sandbox
            "allowUnsandboxedCommands": False,
            "filesystem": {"denyRead": ["~/"], "allowRead": ["."]},
            "network": {"allowedDomains": SHELL_DOMAINS},
        },
    }


def command(prompt: str, settings_file: Path, model: str | None, max_dollars: float, session: str | None = None,
            resume: bool = False) -> list[str]:
    """``session`` names the session, a UUID. With ``resume``, the prompt is a new message in that session. The session
    has no limit on its turns: ``max_dollars`` and the campaign's deadline for the iteration bound it."""
    named = (["--resume", session] if resume else ["--session-id", session]) if session else []
    arguments = ["claude", "-p", prompt, *named, "--restricted", "--tools", TOOLS,
                 # With the environment scrub on, Claude Code ignores the permission mode and runs only the tools
                 # that are allowed by name.
                 "--allowedTools", *TOOLS.split(","),
                 "--disallowedTools", "mcp__*", "Agent", "NotebookEdit",
                 "--disable-slash-commands", "--strict-mcp-config", "--mcp-config", '{"mcpServers":{}}',
                 "--settings", str(settings_file), "--permission-mode", "dontAsk", "--permission-prompts", "none",
                 # The whole stream of the session: what the agent wrote, its tool calls and their results.
                 "--output-format", "stream-json", "--verbose", "--max-budget-usd", str(max_dollars)]
    return arguments + ["--model", model or AGENT_MODEL, "--effort", AGENT_EFFORT]


def environment() -> dict:
    env = {key: value for key, value in os.environ.items() if key in KEPT or key == LOGIN or key.startswith("LC_")}
    if user := other_user():
        env |= {"HOME": user.pw_dir, "USER": user.pw_name, "LOGNAME": user.pw_name}
    # The sandbox cannot read the user's git settings, so git is told to use none.
    env |= {"GIT_CONFIG_GLOBAL": "/dev/null", "GIT_CONFIG_NOSYSTEM": "1"}
    # The scrub keeps Claude Code's own login out of the shell commands.
    return env | {"CLAUDE_CODE_SUBPROCESS_ENV_SCRUB": "1", "CLAUDE_CODE_DISABLE_CLAUDE_MDS": "1",
                  "CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1", "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS": "1", "BASH_DEFAULT_TIMEOUT_MS": str(BASH_TIMEOUT_MS),
                  "BASH_MAX_TIMEOUT_MS": str(BASH_TIMEOUT_MS)}


def start(workspace: Path, prompt: str, log: Path, model: str | None = None, max_dollars: float = 20.0,
          arguments: list[str] | None = None, session: str | None = None, resume: bool = False) -> subprocess.Popen:
    """Starts the session, or with ``resume`` sends ``prompt`` to the session ``session`` again. The session writes
    its stream to the transcript of ``log``, and a resumed session adds to it. ``finish`` then writes the results to
    ``log``. ``arguments`` replaces the Claude Code command line, for tests: a resumed one gets
    ``--resume <session> <prompt>`` after it."""
    settings_file = log.with_suffix(".settings.json")
    settings_file.write_text(json.dumps(settings(workspace), indent=2))
    if arguments:
        line = arguments + (["--resume", session, prompt] if resume else [])
    else:
        line = command(prompt, settings_file, model, max_dollars, session, resume)
    give(workspace)
    user = other_user()
    identity = {"user": user.pw_uid, "group": user.pw_gid, "extra_groups": []} if user else {}
    return subprocess.Popen(line, cwd=workspace, env=environment(), stdin=subprocess.DEVNULL,
                            stdout=transcript(log).open("a" if resume else "w"), stderr=subprocess.STDOUT, **identity)


def transcript(log: Path) -> Path:
    """The file that holds the whole stream of the sessions whose results ``log`` holds."""
    return log.with_suffix(".transcript.jsonl")


def results_of(text: str) -> str:
    """The result objects of a stream, one per line: one per run of the session. Text that has none, such as the
    error of a Claude Code that did not start, stays as it is."""
    found = []
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict) and event.get("type") == "result":
            found.append(line)
    return "\n".join(found) + "\n" if found else text


def finish(log: Path) -> list[dict]:
    """Writes the results of the transcript to ``log``, and returns them, oldest first."""
    text = results_of(transcript(log).read_text(errors="replace"))
    log.write_text(text)
    found = []
    for line in text.splitlines():
        try:
            event = json.loads(line)
        except ValueError:
            continue
        if isinstance(event, dict):
            found.append(event)
    return found or [outcome_of(text)]


def outcome(log: Path) -> dict:
    """The result object that Claude Code printed: the last line of the log that is a JSON object."""
    return outcome_of(log.read_text())


def outcome_of(text: str) -> dict:
    """``outcome`` of the text of a log."""
    for line in reversed(text.splitlines()):
        try:
            found = json.loads(line)
        except ValueError:
            continue
        if isinstance(found, dict):
            return found
    return {"is_error": True, "result": text[-2000:], "total_cost_usd": 0.0}
