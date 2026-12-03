from pathlib import Path

from harness.config import default_campaigns


def test_the_default_campaign_folder_is_outside_the_home_folder_on_macos_and_on_linux():
    assert default_campaigns("darwin") == Path("/Users/Shared/inference-campaigns")
    linux = default_campaigns("linux")
    assert Path.home() not in linux.parents and linux.parent.is_dir()  # the harness can make the folder
