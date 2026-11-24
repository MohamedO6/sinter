import threading
import time

from harness.adapter import starting_code
from harness.gpu.stacks import sampled
from harness.gpu.torch_profile import busy_between, merged
from harness.profiler import load_profile_job, load_summary, profile_job, read_profile, summary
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
