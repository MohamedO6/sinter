from harness.briefing import INSTRUCTIONS, packages


def test_the_briefing_names_the_pinned_packages():
    assert "torch==" in packages("flux3_klein")
    assert packages("fake") == "not listed"
    assert "{packages}" in INSTRUCTIONS and "{hosts}" in INSTRUCTIONS


def test_the_briefing_puts_the_profile_before_the_techniques_page():
    assert INSTRUCTIONS.index("Start from the profile") < INSTRUCTIONS.index("The techniques page")
