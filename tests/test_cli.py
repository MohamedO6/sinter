from conftest import FAST, HIDDEN, edited

from harness.cases import dumps
from harness.cli import main
from harness.store import LocalStore


def test_originals_then_submit_on_this_machine(tmp_path, capsys):
    store = LocalStore(tmp_path / "store")
    store.put("targets/fake/kinds/hidden.json", dumps(HIDDEN).encode())
    common = ["--target", "fake", "--local", "--store", str(store.root)]
    main(["originals", *common])
    assert "6 originals" in capsys.readouterr().out
    main(["submit", *common, "--candidate", str(edited(tmp_path, "fast", *FAST))])
    out = capsys.readouterr().out
    assert '"correct": {' in out and '"hidden": true' in out
    assert "worst spot" in out and "128x64" in out  # the table of the kinds, for a person
