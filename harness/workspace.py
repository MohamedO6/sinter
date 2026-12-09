"""The folder that the agent edits: a git repository that starts as a copy of the starting code.

The folder ``.harness`` inside it holds the agent's commands, ``scratch`` the agent's scripts for scratch runs and
``directions.md`` a list of directions that the agent writes. Git does not track them.
"""

import shutil
import subprocess
import tempfile
import time
from pathlib import Path

from harness import strategy
from harness.adapter import starting_code

PRIVATE = ".harness"
SCRATCH = "scratch"  # the agent's scripts for scratch runs: git ignores them, and a test never sees them
BRANCH = "campaign"
# The harness may run as root on a workspace that the agent's user owns, so git is told to trust every folder.
IDENTITY = ("-c", "user.name=harness", "-c", "user.email=harness@localhost", "-c", "safe.directory=*")


def git(folder: Path, *arguments: str) -> str:
    """Runs git in ``folder``. While another git command, such as the agent's, holds the index lock, it tries again
    for a few seconds."""
    for wait in (0.1, 0.2, 0.4, 0.8, 1.6, None):
        done = subprocess.run(["git", *IDENTITY, *arguments], cwd=folder, capture_output=True, text=True)
        if wait is None or not done.returncode or "index.lock" not in done.stderr:
            break
        time.sleep(wait)
    if done.returncode:
        raise RuntimeError(f"git {' '.join(arguments)}: {done.stderr.strip()}")
    return done.stdout


def configure(folder: Path) -> None:
    git(folder, "config", "user.name", "agent")
    git(folder, "config", "user.email", "agent@localhost")
    git(folder, "config", "core.excludesFile", "/dev/null")  # the agent's sandbox cannot read the user's own
    (folder / ".git" / "info" / "exclude").write_text(f"{PRIVATE}/\n/{SCRATCH}/\n/{strategy.FILE}\n__pycache__/\n")


def create(folder: Path, target: str) -> str:
    """Makes the workspace. Returns the commit of the starting code."""
    shutil.copytree(starting_code(target), folder)
    git(folder, "init", "-q", "-b", BRANCH)
    configure(folder)
    git(folder, "add", "-A")
    git(folder, "commit", "-q", "-m", "starting code")
    return head(folder)


def apply(folder: Path, patches: str) -> str:
    """Adds commits to the workspace from patches in the form of ``git format-patch``. Returns the new head.

    A patch whose change the code has already, such as a commit that was later merged into the starting code, is
    skipped."""
    am = lambda *arguments, given=None: subprocess.run(["git", *IDENTITY, "am", "-q", *arguments], cwd=folder,
                                                      input=given, text=True, capture_output=True)
    done = am(given=patches)
    while done.returncode:
        current = am("--show-current-patch=diff")
        merged = subprocess.run(["git", *IDENTITY, "apply", "--reverse", "--check", "-"], cwd=folder,
                                input=current.stdout, text=True, capture_output=True)
        if current.returncode or not current.stdout.strip() or merged.returncode:
            am("--abort")
            raise RuntimeError(f"git am: {done.stderr.strip()}")
        done = am("--skip")
    return head(folder)


def bundle(folder: Path) -> bytes:
    """The commits of the workspace as one file, so that another machine can continue from them."""
    with tempfile.TemporaryDirectory() as parent:
        git(folder, "bundle", "create", "-q", f"{parent}/bundle", BRANCH)
        return Path(parent, "bundle").read_bytes()


def restore(folder: Path, bundled: bytes) -> None:
    """Makes the workspace from the file that ``bundle`` made."""
    with tempfile.TemporaryDirectory() as parent:
        Path(parent, "bundle").write_bytes(bundled)
        folder.parent.mkdir(parents=True, exist_ok=True)
        git(folder.parent, "clone", "-q", "-b", BRANCH, f"{parent}/bundle", str(folder))
    git(folder, "remote", "remove", "origin")
    configure(folder)


def head(folder: Path) -> str:
    return git(folder, "rev-parse", "HEAD").strip()


def is_clean(folder: Path) -> bool:
    return not git(folder, "status", "--porcelain").strip()


def drop_placeholders(folder: Path) -> None:
    """Removes the empty files that the shell sandbox of Claude Code leaves in the folder.

    On Linux the sandbox blocks writes to names such as ``.bashrc`` and ``.gitconfig`` with an empty file of that name.
    Such a file is untracked, empty and at the top level, and it is not part of the agent's change.
    """
    for name in filter(None, git(folder, "ls-files", "-z", "--others", "--exclude-standard").split("\0")):
        path = folder / name
        if "/" not in name and path.is_file() and not path.is_symlink() and path.stat().st_size == 0:
            path.unlink()


def tree(folder: Path, commit: str) -> str:
    """The git tree of ``commit``: the same for the same files."""
    return git(folder, "rev-parse", f"{commit}^{{tree}}").strip()


def subject(folder: Path, commit: str) -> str:
    return git(folder, "log", "-1", "--format=%s", commit).strip()


def diff(folder: Path, base: str, commit: str) -> str:
    return git(folder, "diff", base, commit)


def apply_diff(folder: Path, change: str) -> bool:
    """Applies a diff to the files of the working tree. False, with no file changed, when it does not apply."""
    done = subprocess.run(["git", *IDENTITY, "apply", "--whitespace=nowarn", "-"], cwd=folder, input=change, text=True,
                          capture_output=True)
    return done.returncode == 0


def export(folder: Path, commit: str, destination: Path) -> Path:
    """The files of one commit, in a new folder."""
    destination.mkdir(parents=True)
    archive = subprocess.run(["git", *IDENTITY, "archive", commit], cwd=folder, capture_output=True, check=True).stdout
    subprocess.run(["tar", "-x", "-C", str(destination)], input=archive, check=True)
    return destination


def snapshot(folder: Path, destination: Path) -> Path:
    """The files of the working tree as they are now, committed or not, in a new folder.

    A symbolic link stays a link, as in ``export``: the harness never copies a file that a link points to, which may
    be outside the workspace.
    """
    names = git(folder, "ls-files", "-z", "--cached", "--others", "--exclude-standard").split("\0")
    for name in filter(None, names):
        path = folder / name
        if path.is_symlink() or path.is_file():
            (destination / name).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, destination / name, follow_symlinks=False)
    return destination


def reset(folder: Path, commit: str) -> None:
    git(folder, "reset", "-q", "--hard", commit)
    git(folder, "clean", "-q", "-fd")
