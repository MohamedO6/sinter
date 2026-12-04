import pytest

from harness.cases import Case, loads
from harness.store import LocalStore
from targets.shared import command

KEY = "targets/model/kinds/hidden.json"


def draw():
    return [Case(f"{group[0]}01", "", 7, group, "1", {"batch": 2}) for group in ("practice", "hidden")]


@pytest.fixture
def store(tmp_path, monkeypatch) -> LocalStore:
    """A store in a folder, and a folder of targets with one target, named model, that has no cases yet."""
    monkeypatch.setattr(command, "TARGETS", tmp_path / "targets")
    monkeypatch.setattr(command, "load_env", lambda: None)
    local = LocalStore(tmp_path / "store")
    monkeypatch.setattr(command, "open_store", lambda uri: local)
    (tmp_path / "targets" / "model").mkdir(parents=True)
    return local


def test_it_writes_the_practice_cases_and_puts_the_hidden_ones_in_the_store(store, tmp_path):
    command.main("model", draw, "the table", [])
    practice = loads((tmp_path / "targets" / "model" / "cases" / "practice.json").read_text())
    assert [case.group for case in practice] == ["practice"]
    assert [case.group for case in loads(store.get(KEY).decode())] == ["hidden"]


def test_it_makes_the_hidden_cases_once_unless_asked_again(store):
    store.put(KEY, b"[]")
    with pytest.raises(SystemExit, match="made once"):
        command.main("model", draw, "the table", [], again=True)
    command.main("model", draw, "the table", ["again"], again=True)
    assert len(loads(store.get(KEY).decode())) == 1
    with pytest.raises(SystemExit):  # a target without 'again' does not take it
        command.main("model", draw, "the table", ["again"])


def test_table_prints_the_table(store, capsys):
    command.main("model", draw, "the table", ["table"])
    assert capsys.readouterr().out == "the table\n" and not store.exists(KEY)
