from harness.adapter import starting_code
from harness.gpu.torch_profile import busy_between, merged
from harness.profiler import profile_job, read_profile, summary
from harness.runners import LocalRunner


def test_overlapping_intervals_merge():
    busy = merged([(0, 2), (1, 3), (5, 6)])
    assert busy == [(0, 3), (5, 6)]
    assert busy_between(busy, 2, 5.5) == 1.5


def test_the_fake_model_gives_a_profile_summary(tmp_path):
    runner = LocalRunner(str(tmp_path))
    runner.run([profile_job("fake", "cpu", "profiles/1", starting_code("fake"))])
    text = summary(read_profile(str(tmp_path), "profiles/1"))
    assert "generate" in text and "100%" in text


def test_a_gpu_profile_lists_operations_and_idle_time():
    profile = {"total_seconds": 2.0, "gpu_busy_seconds": 1.5, "width": 1024, "height": 1024, "device": "B200",
               "peak_memory_bytes": 26 * 2**30,
               "stages": [{"name": "denoise", "seconds": 1.8, "gpu_busy_seconds": 1.44}],
               "operations": [{"name": "aten::_scaled_mm", "gpu_seconds": 1.0, "calls": 3744}], "kernels": [],
               "idle_gaps": [{"seconds": 0.004, "at_seconds": 0.5}]}
    text = summary(profile)
    assert "idle for 0.500 s" in text and "aten::_scaled_mm" in text and "80%" in text and "4.0 ms at 0.50 s" in text
