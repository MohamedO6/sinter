"""Where run outputs are kept: an S3 bucket, or a local folder for tests."""

import os
from pathlib import Path

STORE_ENV = "HARNESS_STORE"  # "s3://<bucket>/<prefix>" or a local path


class LocalStore:
    """A folder. A root that the store makes is readable by its owner only, so that code under test that runs as
    another user cannot read the hidden cases."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def put(self, key: str, data: bytes) -> None:
        if not self.root.exists():
            self.root.mkdir(mode=0o700, parents=True)
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)

    def get(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def exists(self, key: str) -> bool:
        return (self.root / key).is_file()

    def keys(self, prefix: str) -> list[str]:
        base = self.root / prefix
        return sorted(str(path.relative_to(self.root)) for path in base.rglob("*") if path.is_file())


class S3Store:
    def __init__(self, bucket: str, prefix: str = ""):
        import boto3

        self.client, self.bucket = boto3.client("s3"), bucket
        self.prefix = prefix.strip("/") + "/" if prefix.strip("/") else ""

    def put(self, key: str, data: bytes) -> None:
        self.client.put_object(Bucket=self.bucket, Key=self.prefix + key, Body=data)

    def get(self, key: str) -> bytes:
        return self.client.get_object(Bucket=self.bucket, Key=self.prefix + key)["Body"].read()

    def exists(self, key: str) -> bool:
        return self.prefix + key in self._keys(key)

    def keys(self, prefix: str) -> list[str]:
        return sorted(key[len(self.prefix):] for key in self._keys(prefix))

    def _keys(self, prefix: str) -> list[str]:
        pages = self.client.get_paginator("list_objects_v2").paginate(Bucket=self.bucket, Prefix=self.prefix + prefix)
        return [item["Key"] for page in pages for item in page.get("Contents", [])]


def open_store(uri: str | None = None) -> LocalStore | S3Store:
    uri = uri or os.environ[STORE_ENV]
    if uri.startswith("s3://"):
        bucket, _, prefix = uri[len("s3://"):].partition("/")
        return S3Store(bucket, prefix)
    return LocalStore(uri)
