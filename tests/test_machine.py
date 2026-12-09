import os
import subprocess
import sys

import pytest

from harness import machine


@pytest.mark.parametrize("printed, name", [
    ("NVIDIA B200", "B200"), ("NVIDIA H100 80GB HBM3", "H100"), ("NVIDIA H100 NVL", "H100"), ("NVIDIA L40S", "L40S"),
    ("NVIDIA H200", "H200"), ("NVIDIA A100-SXM4-80GB", "A100-SXM4-80GB"), ("NVIDIA GeForce RTX 4090", "GeForce-RTX-4090")])
def test_a_gpu_name_of_nvidia_smi_becomes_the_name_that_originals_and_limits_are_kept_under(printed, name):
    assert machine.normal_name(printed) == name


def test_several_gpus_are_one_name_with_their_count_and_cuda_visible_devices_narrows_them(monkeypatch):
    eight = lambda: "NVIDIA B200\n" * 8
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert machine.gpu_name(lambda: "NVIDIA B200\n") == "B200"
    assert machine.gpu_name(eight) == "B200:8"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "0")
    assert machine.gpu_name(eight) == "B200"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert machine.gpu_name(eight) == "B200:2"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa")
    assert machine.gpu_name(eight) == "B200"
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "")
    assert machine.gpu_name(eight) is None


def test_a_machine_without_nvidia_smi_has_no_gpu(monkeypatch):
    def missing():
        raise FileNotFoundError("nvidia-smi")

    def failing():
        raise subprocess.CalledProcessError(9, "nvidia-smi")

    assert machine.gpu_name(missing) is None and machine.gpu_name(failing) is None


@pytest.mark.skipif(os.geteuid() != 0, reason="needs root")
def test_root_of_a_user_namespace_is_not_root_of_the_machine():
    from harness.gpu.arm import isolated, machine_root, offline

    if not isolated():
        pytest.skip("this machine allows no user namespaces")
    inside = subprocess.run(offline([sys.executable, "-c", "from harness.gpu.arm import machine_root; print(machine_root())"]),
                            capture_output=True, text=True, check=True).stdout.split()[-1]
    assert machine_root() and inside == "False"
