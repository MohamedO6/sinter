import io

import pytest

from harness.store import PART, LocalStore, S3Store, open_store


def test_a_local_store_keeps_and_lists_objects(tmp_path):
    store = open_store(str(tmp_path))
    assert isinstance(store, LocalStore)
    store.put("attempts/1/result.json", b"{}")
    store.put("attempts/2/result.json", b"[]")
    assert store.get("attempts/1/result.json") == b"{}"
    assert store.exists("attempts/2/result.json")
    assert not store.exists("attempts/3/result.json")
    assert store.keys("attempts/") == ["attempts/1/result.json", "attempts/2/result.json"]
    store.delete("attempts/1/result.json")
    store.delete("attempts/3/result.json")  # a key that is not there
    assert store.keys("attempts/") == ["attempts/2/result.json"]


def test_a_local_store_that_makes_its_folder_keeps_it_private(tmp_path):
    store = LocalStore(tmp_path / "store")
    store.put("a/b.json", b"{}")
    assert (tmp_path / "store").stat().st_mode & 0o777 == 0o700


class FakeS3:
    """The calls of S3 that the store makes, on objects in memory."""

    def __init__(self):
        self.objects, self.ranges = {}, []

    def upload_fileobj(self, file, bucket, key, Config):
        self.objects[key] = file.read()

    def get_object(self, Bucket, Key, Range, IfMatch=None):
        from botocore.exceptions import ClientError

        data = self.objects[Key]
        start, end = map(int, Range[len("bytes="):].split("-"))
        if start >= len(data):
            raise ClientError({"Error": {"Code": "InvalidRange"}}, "GetObject")
        assert IfMatch in (None, "etag")
        self.ranges.append(start)
        return {"Body": io.BytesIO(data[start:end + 1]), "ContentRange": f"bytes {start}-{end}/{len(data)}",
                "ETag": "etag"}

    def delete_object(self, Bucket, Key):
        self.objects.pop(Key, None)


@pytest.mark.parametrize("size", [0, 1, PART, PART + 1, 3 * PART + 5])
def test_an_s3_store_reads_an_object_back_in_parts(size):
    client = FakeS3()
    store = S3Store("bucket", "runs", client=client)
    data = (bytes(range(251)) * (size // 251 + 1))[:size]
    store.put("a.npy", data)
    assert store.get("a.npy") == data
    assert sorted(client.ranges) == list(range(0, size, PART))  # the parts come in parallel, in any order


def test_an_s3_store_deletes_an_object_under_its_prefix():
    client = FakeS3()
    store = S3Store("bucket", "runs", client=client)
    store.put("a.json", b"{}")
    store.delete("a.json")
    assert client.objects == {}
