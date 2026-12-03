import re
from pathlib import Path

from harness.config import AWS_KEYS, ROOT, default_campaigns
from harness.hosts import PASSED


def test_the_default_campaign_folder_is_outside_the_home_folder_on_macos_and_on_linux():
    assert default_campaigns("darwin") == Path("/Users/Shared/inference-campaigns")
    linux = default_campaigns("linux")
    assert Path.home() not in linux.parents and linux.parent.is_dir()  # the harness can make the folder


def test_env_example_names_every_variable_that_the_harness_reads():
    sources = [*(ROOT / "harness").rglob("*.py"), *(ROOT / "targets" / "shared").glob("*.py"),
               *(ROOT / "targets").glob("*/adapter.py")]
    # os.environ["X"], os.environ.get("X"), X_ENV = "X", LOGIN = "X", and the names that scratch.py sets for a script
    read = re.compile(r"""environ(?:\[|\.get\()["'](\w+)|(?:_ENV|LOGIN) = "(\w+)"|"([A-Z_]+)": "[a-z]+",""")
    names = {name for path in sources for match in read.findall(path.read_text()) for name in match if name}
    names = (names | {*AWS_KEYS, *PASSED}) - {"PATH", "HOME"}
    listed = set(re.findall(r"\b[A-Z][A-Z0-9_]{2,}\b", (ROOT / ".env.example").read_text()))
    assert {"PRACTICE_STORE", "CLAUDE_CODE_OAUTH_TOKEN"} <= names and not names - listed
