import json
import os
import shutil
import socket
import sys
from pathlib import Path

import pytest

from bench import worker

FIXTURES = Path(__file__).parent / "fixtures"


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("localhost", 0))
        return s.getsockname()[1]


class FakeVllm:
    """Puts tests/fake_vllm.py on PATH as `vllm`. Uploads go to `self.s3` instead of S3."""

    def __init__(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        bin_dir = tmp_path / "bin"
        bin_dir.mkdir()
        script = bin_dir / "vllm"
        script.write_text(f"#!/bin/sh\nexec {sys.executable} {Path(__file__).parent / 'fake_vllm.py'} \"$@\"\n")
        script.chmod(0o755)
        smi = bin_dir / "nvidia-smi"
        smi.write_text(
            "#!/bin/sh\n"
            'case "$1" in\n'
            '  --query-gpu=*) echo "NVIDIA H100 80GB HBM3, GPU-abc, 00000000:18:00.0, 570.1, 81559, 1980, 1980, 2619, 700.00, Enabled, Enabled";;\n'
            '  *) echo "Insufficient permissions" >&2; exit 4;;\n'
            "esac\n"
        )
        smi.chmod(0o755)
        self.calls_path = tmp_path / "calls.jsonl"
        self.s3 = tmp_path / "s3"
        monkeypatch.setenv("PATH", f"{bin_dir}:{os.environ['PATH']}")
        monkeypatch.setenv("FAKE_VLLM_CALLS", str(self.calls_path))
        monkeypatch.setattr(worker, "PORT", _free_port())
        monkeypatch.setattr(worker, "POLL_INTERVAL_S", 0.05)
        monkeypatch.setattr(worker, "SERVER_READY_TIMEOUT_S", 20)
        monkeypatch.setattr(worker, "OUT_ROOT", tmp_path / "out")
        monkeypatch.setattr(worker, "upload_dir", self._upload)
        self.monkeypatch = monkeypatch

    def _upload(self, local: Path, bucket: str, prefix: str) -> None:
        shutil.copytree(local, self.s3 / bucket / prefix, dirs_exist_ok=True)

    def mode(self, mode: str) -> None:
        self.monkeypatch.setenv("FAKE_VLLM_MODE", mode)

    def calls(self) -> list[list[str]]:
        if not self.calls_path.exists():
            return []
        return [json.loads(line) for line in self.calls_path.read_text().splitlines()]

    def run_dir(self, run_id: str, bucket: str = "bucket") -> Path:
        return self.s3 / bucket / "runs" / run_id


@pytest.fixture
def fake_vllm(tmp_path, monkeypatch) -> FakeVllm:
    return FakeVllm(tmp_path, monkeypatch)
