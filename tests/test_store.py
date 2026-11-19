from harness.store import LocalStore, open_store


def test_a_local_store_keeps_and_lists_objects(tmp_path):
    store = open_store(str(tmp_path))
    assert isinstance(store, LocalStore)
    store.put("attempts/1/result.json", b"{}")
    store.put("attempts/2/result.json", b"[]")
    assert store.get("attempts/1/result.json") == b"{}"
    assert store.exists("attempts/2/result.json")
    assert not store.exists("attempts/3/result.json")
    assert store.keys("attempts/") == ["attempts/1/result.json", "attempts/2/result.json"]
