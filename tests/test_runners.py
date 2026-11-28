from harness.runners import tool_commands


def test_the_kernel_tools_install_next_to_the_pinned_packages():
    commands = tool_commands({"pip": ["ninja==1.13.2", "cuda-toolkit[nvcc]==13.0.2"], "cuda": "cu13"})
    install = next(command for command in commands if command.startswith("pip install"))
    assert "-c /opt/pinned.txt" in install and "'cuda-toolkit[nvcc]==13.0.2'" in install
    # The build fails when a package that was there before has another version after.
    assert commands.index(install) < next(index for index, command in enumerate(commands) if "/opt/tools.txt" in
                                          command and command.startswith("python"))
    assert any("/usr/local/cuda" in command and "cu13" in command for command in commands)

