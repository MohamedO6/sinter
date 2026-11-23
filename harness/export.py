"""Puts the kept commits of a campaign on a branch of this repository, for review on GitHub."""

import subprocess
import tempfile
from pathlib import Path

from harness import workspace
from harness.config import ROOT


def code_patches(ref: str, target: str, repo: Path | None = None, onto: str = "main") -> str:
    """The commits of a branch of this repository that are not on ``onto``, as patches to the target's code folder.

    It is the reverse of ``export_branch``: a new campaign can start from the kept commits of an earlier one.
    """
    return workspace.git(repo or ROOT, "format-patch", "--stdout", f"--relative=targets/{target}/code",
                         f"{onto}..{ref}")


def export_branch(state: dict, folder: Path, repo: Path | None = None, onto: str = "main") -> str | None:
    """Makes the branch ``campaign/<id>`` from ``onto``, with each kept commit applied to the target's starting code.

    ``state`` is the state of the campaign, and ``folder`` is its workspace. The default of ``repo`` is this
    repository.
    """
    if state["best"] == state["base"]:
        return None
    repo = repo or ROOT
    patches = workspace.git(folder, "format-patch", "--stdout", f"{state['base']}..{state['best']}")
    branch = f"campaign/{state['id']}"
    with tempfile.TemporaryDirectory() as parent:
        tree = str(Path(parent) / "tree")
        workspace.git(repo, "worktree", "add", "-q", "-b", branch, tree, onto)
        try:
            subprocess.run(["git", *workspace.IDENTITY, "am", "-q", f"--directory=targets/{state['target']}/code"],
                           cwd=tree, input=patches, text=True, check=True, capture_output=True)
        finally:
            workspace.git(repo, "worktree", "remove", "--force", tree)
    return branch
