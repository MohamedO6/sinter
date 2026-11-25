from harness.briefing import INSTRUCTIONS, packages


def test_the_briefing_names_the_pinned_packages():
    assert "torch==" in packages("flux3_klein")
    assert packages("fake") == "not listed"
    assert "{packages}" in INSTRUCTIONS and "{hosts}" in INSTRUCTIONS


def test_the_briefing_puts_the_profile_before_the_techniques_page():
    assert INSTRUCTIONS.index("Start from the profile") < INSTRUCTIONS.index("The techniques page")


def test_the_message_of_the_campaign_is_in_the_briefing():
    from harness.briefing import briefing
    from harness.compare import Limits

    state = {"target": "fake", "gpu": "cpu", "iterations": 0, "streak": 0, "gpu_dollars": 0.0,
             "caps": {"max_failures_in_a_row": 3, "gpu_dollars": 1.0}}
    assert "From the person" not in briefing(state, [], "", Limits(1.0, 2.0))
    page = briefing(state | {"message": "Try a CUDA graph first."}, [], "", Limits(1.0, 2.0))
    assert "Try a CUDA graph first." in page and page.index("# Rules") < page.index("Try a CUDA graph first.")


def test_the_briefing_explains_the_profile_of_a_test():
    assert "under the profiler" in INSTRUCTIONS and "profile <test id>" in INSTRUCTIONS


def test_the_briefing_explains_scratch_runs_with_an_example_that_compiles():
    from harness.briefing import briefing
    from harness.compare import Limits

    state = {"target": "fake", "gpu": "L40S", "iterations": 0, "streak": 0, "gpu_dollars": 0.0,
             "caps": {"max_failures_in_a_row": 3, "gpu_dollars": 1.0}}
    page = briefing(state, [], "", Limits(1.0, 2.0))
    assert "`.harness/bin/scratch <script.py> [arguments]`" in page and "# Scratch runs" in page
    assert "on a L40S GPU" in page and "120 s per script" in page and "8 runs in one iteration" in page
    compile(page.split("```python\n")[1].split("```")[0], "example", "exec")
