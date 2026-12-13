"""Durable S3/Cloudflare R2 shard store for World-2500 Speech-BPE datasets & checkpoints."""

from __future__ import annotations

import gzip
import io
import json
import os
from pathlib import Path
from typing import Any


class R2ShardStore:
    """Thin S3-compatible wrapper around Cloudflare R2 for atomic per-language shards."""

    def __init__(
        self,
        *,
        bucket: str,
        endpoint_url: str,
        access_key_id: str,
        secret_access_key: str,
        client: Any = None,
    ) -> None:
        self.bucket = bucket
        self.endpoint_url = endpoint_url
        if client is not None:
            self._s3 = client
        else:
            import boto3

            self._s3 = boto3.client(
                "s3",
                endpoint_url=endpoint_url,
                aws_access_key_id=access_key_id,
                aws_secret_access_key=secret_access_key,
                region_name="auto",
            )

    @classmethod
    def from_env(cls, *, bucket: str | None = None) -> R2ShardStore:
        ep = os.environ.get("R2_ENDPOINT_URL", "").strip()
        if not ep:
            acct = os.environ.get("CLOUDFLARE_ACCOUNT_ID", "6a80496d1e59948a9cbaa3c643ba81d7").strip()
            ep = f"https://{acct}.r2.cloudflarestorage.com"
        bkt = (bucket or os.environ.get("R2_BUCKET", "audio-bible-s2st-corpus")).strip()
        ak = os.environ.get("R2_ACCESS_KEY_ID", "").strip()
        sk = os.environ.get("R2_SECRET_ACCESS_KEY", "").strip()
        if not ak or not sk:
            raise ValueError("R2_ACCESS_KEY_ID and R2_SECRET_ACCESS_KEY must be set in environment")
        return cls(bucket=bkt, endpoint_url=ep, access_key_id=ak, secret_access_key=sk)

    def list_keys(self, prefix: str = "") -> set[str]:
        """Return every key under prefix using full pagination (handles >1,000 objects)."""
        keys: set[str] = set()
        token: str | None = None
        while True:
            kwargs: dict[str, Any] = {"Bucket": self.bucket, "Prefix": prefix}
            if token:
                kwargs["ContinuationToken"] = token
            resp = self._s3.list_objects_v2(**kwargs)
            for item in resp.get("Contents", []):
                keys.add(str(item["Key"]))
            if not resp.get("IsTruncated"):
                break
            token = resp.get("NextContinuationToken")
        return keys

    def exists(self, key: str) -> bool:
        try:
            self._s3.head_object(Bucket=self.bucket, Key=key)
            return True
        except (KeyError, OSError, RuntimeError) as exc:
            _ = exc
            return False
        except Exception as exc:
            if exc.__class__.__name__ == "ClientError":
                return False
            raise

    def put_bytes(self, key: str, data: bytes, *, content_type: str = "application/octet-stream") -> int:
        self._s3.put_object(Bucket=self.bucket, Key=key, Body=data, ContentType=content_type)
        return len(data)

    def get_bytes(self, key: str) -> bytes:
        resp = self._s3.get_object(Bucket=self.bucket, Key=key)
        return bytes(resp["Body"].read())

    def put_json(self, key: str, obj: Any) -> int:
        raw = json.dumps(obj, indent=2, ensure_ascii=False).encode("utf-8")
        return self.put_bytes(key, raw, content_type="application/json")

    def get_json(self, key: str) -> Any:
        return json.loads(self.get_bytes(key).decode("utf-8"))

    def upload_pt_gz(self, key: str, obj: Any) -> int:
        """Serialize a PyTorch/numpy dict with gzip compression and upload atomically."""
        import torch

        buf = io.BytesIO()
        with gzip.GzipFile(fileobj=buf, mode="wb", compresslevel=5) as gz:
            torch.save(obj, gz)
        return self.put_bytes(key, buf.getvalue(), content_type="application/gzip")

    def download_pt_gz(self, key: str) -> Any:
        """Download and deserialize a gzip-compressed PyTorch shard."""
        import torch

        raw = self.get_bytes(key)
        with gzip.GzipFile(fileobj=io.BytesIO(raw), mode="rb") as gz:
            return torch.load(gz, map_location="cpu", weights_only=False)

    def upload_file(self, local_path: Path | str, key: str) -> None:
        self._s3.upload_file(str(local_path), self.bucket, key)

    def download_file(self, key: str, local_path: Path | str) -> Path:
        p = Path(local_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        self._s3.download_file(self.bucket, key, str(p))
        return p
