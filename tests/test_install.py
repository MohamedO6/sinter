import json

import pytest

from harness import install, machine
from harness.cli import main


@pytest.fixture
def target(tmp_path, monkeypatch):
    """A target with a runtime of its own, and a machine folder in tmp_path."""
    folder = tmp_path / "targets" / "gpu"
    folder.mkdir(parents=True)
    runtime = {"python": "3.12", "pip": ["torch==2.11.0", "numpy==2.3.5"], "extra_index_url": "https://example/cu130",
               "kernel_tools": {"apt": ["g++"], "pip": ["ninja==1.13.2"], "cuda": "cu13",
                                "commands": ["git clone x /opt/cutlass"]}}
    (folder / "runtime.json").write_text(json.dumps(runtime))
    monkeypatch.setattr(install, "TARGETS", tmp_path / "targets")
    monkeypatch.setenv(machine.DATA_ENV, str(tmp_path / "data"))
    monkeypatch.setattr(install, "uv", lambda: "uv")
    return "gpu"


def test_the_gpu_python_has_the_runtimes_packages_and_its_kernel_tools_in_its_own_folder(target):
    folder = install.env_folder(target)
    commands = install.python_commands(json.loads(install.runtime_file(target).read_text()), folder)
    assert commands[0].startswith(f"UV_PYTHON_INSTALL_DIR={machine.data() / 'python' / 'interpreters'} uv venv")
    assert "--python 3.12" in commands[0] and str(folder) in commands[0]
    assert "--extra-index-url https://example/cu130 'torch==2.11.0' 'numpy==2.3.5'" in commands[1]
    assert any(f"-c {folder}/pinned.txt ninja==1.13.2" in command for command in commands)
    assert any(f"{folder}/cuda/lib64" in command for command in commands)
    assert not any("cutlass" in command for command in commands)  # the system's part runs apart


def test_setup_runs_the_system_part_as_root_and_a_failure_there_is_a_warning(target, monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(install, "shell", lambda command, folder: ran.append(command) or ("cutlass" in command))
    monkeypatch.setattr(install.os, "geteuid", lambda: 0)
    assert install.gpu_python(target) is None
    install.install(target)
    assert ran[-2].startswith("apt-get update && apt-get install -y --no-install-recommends g++")
    assert "WARNING: not done: git clone x /opt/cutlass" in capsys.readouterr().out
    assert install.gpu_python(target) == install.env_folder(target) / "bin" / "python"
    ran.clear()
    install.install(target)  # once it is there, nothing runs again
    assert ran == []


def test_setup_leaves_the_system_alone_when_not_root(target, monkeypatch, capsys):
    ran = []
    monkeypatch.setattr(install, "shell", lambda command, folder: ran.append(command) or 0)
    monkeypatch.setattr(install.os, "geteuid", lambda: 1000)
    install.install(target)
    assert not any("apt-get" in command or "cutlass" in command for command in ran)
    assert "WARNING: not done: git clone x /opt/cutlass" in capsys.readouterr().out


def test_a_failed_python_step_stops_the_setup_and_marks_nothing_ready(target, monkeypatch):
    monkeypatch.setattr(install, "shell", lambda command, folder: "pip install" in command)
    with pytest.raises(SystemExit, match="failed at: pip install"):
        install.install(target)
    assert install.gpu_python(target) is None


def test_a_new_runtime_gets_a_new_gpu_python(target):
    before = install.env_folder(target)
    path = install.runtime_file(target)
    path.write_text(path.read_text().replace("2.3.5", "2.3.6"))
    assert install.env_folder(target) != before and install.env_folder(target).parent == before.parent


def test_a_target_without_a_runtime_needs_no_setup():
    with pytest.raises(SystemExit, match="needs no setup"):
        main(["setup", "--target", "fake"])


def test_the_weights_go_to_the_machines_folder_named_by_the_runtime(target, monkeypatch):
    path = install.runtime_file(target)
    path.write_text(json.dumps(json.loads(path.read_text()) | {"weights": {
        "repo": "org/model", "folder": "model", "files": ["*.safetensors"], "revision": "abc"}}))
    monkeypatch.setattr(install, "gpu_python", lambda target: "/gpu/python")
    monkeypatch.setattr(install, "load_target", lambda target, option: type("T", (), {"weights": lambda self, w: w})())
    ran = []
    monkeypatch.setattr(install.subprocess, "run", lambda line: ran.append(line) or type("D", (), {"returncode": 0}))
    assert install.weights(target) == machine.weights_dir() / "model"
    python, flag, script, repo, files, folder, revision = ran[0]
    assert (python, flag, repo, json.loads(files), folder, revision) == (
        "/gpu/python", "-c", "org/model", ["*.safetensors"], str(machine.weights_dir() / "model"), "abc")
    assert "snapshot_download" in script
