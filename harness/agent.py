"""What every backend of the coding agent shares: the harness's commands in the workspace, the hosts that its shell
may reach, and the user that it runs as. ``harness.backends`` holds the backends.

When the harness runs as root and ``HARNESS_AGENT_USER`` names a user, the session runs as that user. The user owns
only the workspace, so it cannot write the harness's files and cannot read the environment of the harness, which
holds the keys.
"""

import os
import pwd
import shutil
import subprocess
from pathlib import Path

from harness.workspace import PRIVATE

COMMANDS = ("test", "profile", "kb", "note", "scratch", "directions", "direction", "project", "checkpoint",
            "end-project", "handoff")
# The hosts that a shell command can reach: code, packages, papers and documentation. Claude Code has no setting
# that opens every host to the sandbox.
SHELL_DOMAINS = ["github.com", "*.github.com", "*.githubusercontent.com", "pypi.org", "files.pythonhosted.org",
                 "pytorch.org", "*.pytorch.org", "huggingface.co", "*.huggingface.co", "*.nvidia.com", "arxiv.org"]
USER_ENV = "HARNESS_AGENT_USER"


def install_commands(workspace: Path) -> None:
    home = workspace / PRIVATE
    shutil.rmtree(home / "bin", ignore_errors=True)  # a campaign that continues in its folder drops old commands
    for folder in ("bin", "requests", "answers"):
        (home / folder).mkdir(parents=True, exist_ok=True)
    for command in COMMANDS:
        shutil.copy(Path(__file__).parent / "client.py", home / "bin" / command)
        (home / "bin" / command).chmod(0o755)
    # Claude Code removes GIT_CONFIG_GLOBAL from a shell command's environment, and the sandbox cannot read the
    # settings in the home folder. So the agent gets a git that reads none of them.
    (home / "bin" / "git").write_text('#!/bin/sh\nGIT_CONFIG_GLOBAL=/dev/null GIT_CONFIG_NOSYSTEM=1 exec git "$@"\n')
    (home / "bin" / "git").chmod(0o755)
    # The module that a scratch script imports, to read: the agent's machine does not have the harness.
    shutil.copy(Path(__file__).parent / "gpu" / "bench.py", home / "bench.py")


def other_user() -> pwd.struct_passwd | None:
    """The user that the session runs as, when that is not the user of the harness."""
    name = os.environ.get(USER_ENV)
    return pwd.getpwnam(name) if name and os.geteuid() == 0 else None


def give(workspace: Path) -> None:
    """Makes the session's user the owner of every file in the workspace, after the harness has written there."""
    if user := other_user():
        subprocess.run(["chown", "-R", f"{user.pw_uid}:{user.pw_gid}", str(workspace)], check=True)
