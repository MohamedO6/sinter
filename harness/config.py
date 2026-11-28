"""Settings that are the same for every target."""

import os
from pathlib import Path

from harness.store import STORE_ENV

ROOT = Path(__file__).resolve().parent.parent
MODAL_APP = "inference-testing"
# Campaign folders are outside the home folder: the agent's sandbox may read nothing under the home folder, and
# tools such as git and Python fail in a folder whose parents they cannot read.
CAMPAIGNS = Path(os.environ.get("HARNESS_CAMPAIGNS", "/Users/Shared/inference-campaigns"))
WEIGHTS_VOLUME = "hf-cache"
AGENT_MODEL = "claude-fable-5-2"  # the agent's model, unless a command names another with --model
AGENT_EFFORT = "high"  # the agent's effort level
TESTS_PER_ITERATION = 4  # each test is a paid GPU run
QUICK_REPEATS = 3  # how many times a practice case runs in the quick stage of a test
STEPS_PER_CHANGE = 4  # how many attempts one change may take; together they count as one failure
STEPS_PER_PROJECT = 15  # how many iterations one project may take; together they count as one failure
PROJECT_MISSES = 3  # a project whose steps end this many times in a row with no correct checkpoint is closed
HANDOFFS_SHOWN = 5  # the handoff notes of this many recent iterations are in the briefing
HANDOFF_CHARS = 2000  # the longest handoff note, and the cut of a closing message that stands in for one
STRATEGY_EVERY = 5  # after this many failures in a row, and once at the start from an earlier best: a strategy session
SCRATCH_RUNS_PER_ITERATION = 8  # the agent's scripts on the GPU; each is a paid run
SCRATCH_SECONDS = 300  # the time limit of one script
SCRATCH_IDLE_S = 90  # the sandbox of the scripts ends after this long with no script
AWS_KEYS = ("AWS_ACCESS_KEY_ID", "AWS_SECRET_ACCESS_KEY", "AWS_DEFAULT_REGION")
# Modal's price of one GPU, in dollars per second. Read from https://modal.com/pricing on 2026-11-19.
GPU_DOLLARS_PER_SECOND = {"B200": 0.001736, "H200": 0.001261, "H100": 0.001097, "L40S": 0.000542, "cpu": 0.0}


def load_env(path: Path = ROOT / ".env") -> None:
    """Reads KEY=VALUE lines into the environment. A variable that is already set wins."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        key, separator, value = line.strip().partition("=")
        if separator and key and not key.startswith("#"):
            os.environ.setdefault(key, value.strip().strip("'\""))


def store_uri() -> str:
    return os.environ.get(STORE_ENV) or f"s3://{os.environ['BENCH_S3_BUCKET']}/harness"
