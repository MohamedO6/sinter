import modal

from harness.hosts import harness_packages


def test_the_harness_packages_pin_modal_to_the_version_on_this_machine():
    packages = harness_packages()
    assert [package for package in packages if package.startswith("modal")] == [f"modal=={modal.__version__}"]
    assert any(package.startswith("numpy") for package in packages)
