"""Where run outputs are kept: an S3 bucket, or a local folder for tests."""

import io
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

STORE_ENV = "HARNESS_STORE"  # "s3://<bucket>/<prefix>" or a local path
# One stream to S3 is as fast as the round trip allows: about 100 MB/s from a Modal sandbox in the bucket's region,
# 4 to 20 MB/s from one in another continent. Modal places a sandbox in any region, so an object moves in parts of
# PART bytes, PART_THREADS at a time.
PART = 8 << 20
PART_THREADS = 32
PARTIAL = ".partial"  # the suffix of a local file that is being written


class LocalStore:
    """A folder. A root that the store makes is readable by its owner only, so that code under test that runs as
    another user cannot read the hidden cases."""

    def __init__(self, root: str | Path):
        self.root = Path(root)

    def put(self, key: str, data: bytes) -> None:
        if not self.root.exists():
            self.root.mkdir(mode=0o700, parents=True, exist_ok=True)  # several threads can put at once
        path = self.root / key
        path.parent.mkdir(parents=True, exist_ok=True)
        # Written under another name and renamed, so that a reader sees the old file or the new one, never a part.
        partial = path.with_name(f"{path.name}.{secrets.token_hex(4)}{PARTIAL}")
        try:
            partial.write_bytes(data)
            partial.replace(path)
        finally:
            partial.unlink(missing_ok=True)

    def get(self, key: str) -> bytes:
        return (self.root / key).read_bytes()

    def exists(self, key: str) -> bool:
        return (self.root / key).is_file()

    def keys(self, prefix: str) -> list[str]:
        base = self.root / prefix
        return sorted(str(path.relative_to(self.root)) for path in base.rglob("*")
                      if path.is_file() and path.suffix != PARTIAL)


class S3Store:
    def __init__(self, bucket: str, prefix: str = "", client=None):
        import boto3
        from boto3.s3.transfer import TransferConfig
        from botocore.config import Config

        self.client = client or boto3.client("s3", config=Config(max_pool_connections=64))
        self.bucket, self.prefix = bucket, prefix.strip("/") + "/" if prefix.strip("/") else ""
        self.transfer = TransferConfig(multipart_threshold=PART, multipart_chunksize=PART, max_concurrency=PART_THREADS)

    def put(self, key: str, data: bytes) -> None:
        self.client.upload_fileobj(io.BytesIO(data), self.bucket, self.prefix + key, Config=self.transfer)

    def get(self, key: str) -> bytes:
        """The first part tells the size; the other parts come in parallel, from the same version of the object."""
        from botocore.exceptions import ClientError

        read = lambda start, **more: self.client.get_object(Bucket=self.bucket, Key=self.prefix + key,
                                                            Range=f"bytes={start}-{start + PART - 1}", **more)
        try:
            first = read(0)
        except ClientError as error:
            if error.response["Error"]["Code"] == "InvalidRange":  # an empty object has no first byte
                return b""
            raise
        size = int(first["ContentRange"].rpartition("/")[2])
        parts = [first["Body"].read()]
        if size > PART:
            with ThreadPoolExecutor(PART_THREADS) as pool:
                parts += pool.map(lambda start: read(start, IfMatch=first["ETag"])["Body"].read(),
                                  range(PART, size, PART))
        return b"".join(parts)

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
