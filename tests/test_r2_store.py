"""Unit tests for audiofactory.r2_store (paginated listing & atomic JSON/bytes roundtrip)."""

from __future__ import annotations

import io
from typing import Any

from audiofactory.r2_store import R2ShardStore


class _FakeS3Client:
    def __init__(self) -> None:
        self.objects: dict[str, bytes] = {}

    def put_object(self, *, Bucket: str, Key: str, Body: bytes, **_: Any) -> None:
        self.objects[f"{Bucket}/{Key}"] = Body

    def get_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        return {"Body": io.BytesIO(self.objects[f"{Bucket}/{Key}"])}

    def head_object(self, *, Bucket: str, Key: str) -> dict[str, Any]:
        if f"{Bucket}/{Key}" not in self.objects:
            raise KeyError(Key)
        return {"ContentLength": len(self.objects[f"{Bucket}/{Key}"])}

    def list_objects_v2(
        self, *, Bucket: str, Prefix: str = "", ContinuationToken: str | None = None
    ) -> dict[str, Any]:
        all_keys = sorted(
            k.split("/", 1)[1]
            for k in self.objects
            if k.startswith(f"{Bucket}/{Prefix}")
        )
        # Force 2-item pages to exercise pagination
        start = int(ContinuationToken) if ContinuationToken else 0
        page = all_keys[start : start + 2]
        is_trunc = (start + 2) < len(all_keys)
        out: dict[str, Any] = {
            "Contents": [{"Key": k} for k in page],
            "IsTruncated": is_trunc,
        }
        if is_trunc:
            out["NextContinuationToken"] = str(start + 2)
        return out


def test_r2_shard_store_pagination_and_roundtrip() -> None:
    fake = _FakeS3Client()
    store = R2ShardStore(
        bucket="audio-bible-s2st-corpus",
        endpoint_url="https://example.r2.cloudflarestorage.com",
        access_key_id="k",
        secret_access_key="s",
        client=fake,
    )
    for i in range(5):
        store.put_json(f"shards/test/lang_{i}.json", {"i": i})

    keys = store.list_keys("shards/test/")
    assert len(keys) == 5
    assert store.exists("shards/test/lang_3.json")
    assert not store.exists("shards/test/missing.json")
    assert store.get_json("shards/test/lang_4.json") == {"i": 4}
