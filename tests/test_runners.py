import json

from harness.adapter import TARGETS
from harness.runners import tool_commands


def test_the_kernel_tools_install_next_to_the_pinned_packages():
    commands = tool_commands({"pip": ["ninja==1.13.2", "cuda-toolkit[nvcc]==13.0.2"], "cuda": "cu13"})
    install = next(command for command in commands if command.startswith("pip install"))
    assert "-c /opt/pinned.txt" in install and "'cuda-toolkit[nvcc]==13.0.2'" in install
    # The build fails when a package that was there before has another version after.
    assert commands.index(install) < next(index for index, command in enumerate(commands) if "/opt/tools.txt" in
                                          command and command.startswith("python"))
    assert any("/usr/local/cuda" in command and "cu13" in command for command in commands)


def test_the_commands_of_the_kernel_tools_run_last():
    commands = tool_commands({"pip": ["ninja==1.13.2"], "cuda": "cu13", "commands": ["apt-get install -y x"]})
    assert commands[-1] == "apt-get install -y x"


def test_every_kernel_tool_of_flux3_klein_is_pinned():
    tools = json.loads((TARGETS / "flux3_klein" / "runtime.json").read_text())["kernel_tools"]
    assert all("==" in package for package in tools["pip"])
    names = " ".join(tools["pip"])
    for wanted in ("nvcc", "ninja", "nvidia-cutlass-dsl", "flash-attn-4", "quack-kernels"):
        assert wanted in names
    assert "g++" in tools["apt"]
