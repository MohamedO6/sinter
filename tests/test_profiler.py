import threading
import time

from harness.adapter import starting_code
from harness.gpu.stacks import sampled
from harness.gpu.torch_profile import busy_between, merged
from harness.profiler import comparison, load_profile_job, load_summary, profile_job, read_profile, summary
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


def test_a_load_profile_times_one_copy_and_two_copies(tmp_path):
    runner = LocalRunner(str(tmp_path))
    runner.run([load_profile_job("fake", "cpu", "profiles/2", starting_code("fake"))])
    profile = read_profile(str(tmp_path), "profiles/2", "load_profile.json")
    assert [len(row["seconds"]) for row in profile["rounds"]] == [1, 1, 2]
    assert "2 copies at the same time" in load_summary(profile) and (tmp_path / "profiles/2/load_stacks.txt").exists()


def test_a_sampled_call_shows_where_each_thread_waits(tmp_path):
    def slow_part():
        time.sleep(0.3)

    def call():
        other = threading.Thread(target=slow_part)
        other.start()
        slow_part()
        other.join()

    functions = {row["name"].split(" ")[0]: row for row in sampled(call, str(tmp_path / "stacks.txt"))}
    assert 0.2 < functions["slow_part"]["own_seconds"] < 0.5 and functions["call"]["own_seconds"] < 0.1
    lines = (tmp_path / "stacks.txt").read_text().splitlines()
    assert any(line.startswith("caller;call ") and ";slow_part " in line for line in lines)
    assert any(line.startswith("other;") and ";slow_part " in line for line in lines)


def test_a_summary_lists_the_top_operations_of_a_long_profile():
    operations = [{"name": f"op{index}", "gpu_seconds": 1.0 / (index + 1), "calls": 1} for index in range(40)]
    text = summary({"total_seconds": 5.0, "stages": [], "operations": operations})
    assert "op14" in text and "op15" not in text


def test_a_comparison_lists_stages_gpu_time_and_the_rows_that_changed_most():
    def made(scale: float, extra: dict) -> dict:
        kernels = [{"name": f"kernel{index}", "gpu_seconds": 0.01 * (index + 1), "calls": 2} for index in range(8)]
        return {"total_seconds": 0.5 * scale, "gpu_busy_seconds": 0.4 * scale, "kind": "3", "width": 64, "height": 128,
                "stages": [{"name": "text_encode", "seconds": 0.01}, {"name": "denoise", "seconds": 0.45 * scale}],
                "operations": [], "kernels": kernels + [extra]}
    best = made(1.0, {"name": "slow_norm", "gpu_seconds": 0.2, "calls": 112})
    candidate = made(0.8, {"name": "fused_norm", "gpu_seconds": 0.1, "calls": 56})
    text = comparison({"best": best, "candidate": candidate})
    assert "kind 3, 64x128" in text and "Operations" not in text
    lines = text.splitlines()
    assert lines[2].split() == ["500.0", "400.0", "-100.0", "image"]
    assert ["400.0", "320.0", "-80.0", "GPU", "busy"] in [line.split() for line in lines]
    assert "-90.0" in next(line for line in lines if "stage denoise" in line)
    kernels = [line.split()[-1] for line in lines[lines.index("Kernels with the largest difference in GPU time:") + 1:]]
    assert kernels[:2] == ["slow_norm", "fused_norm"] and len(kernels) == 5
    assert "112 > 0" in text and "0 > 56" in text
    assert comparison({"best": best}) == ""
