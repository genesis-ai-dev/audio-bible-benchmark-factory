"""Strict Downloadable-Only Bible Brain v4 API client."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audiofactory.config import redact_secrets


class NonDownloadableError(PermissionError):
    """Raised when attempting to download a fileset outside /api/download/list."""


@dataclass(frozen=True)
class DownloadResult:
    path: Path
    bytes_written: int
    sha256: str
    cached: bool


class BibleBrainClient:
    """HTTP client for Bible Brain v4 with strict downloadable-endpoint enforcement."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://4.dbt.io/api",
        timeout_s: float = 30.0,
        max_retries: int = 3,
        backoff_s: float = 0.8,
        downloadable_allowlist: Iterable[str] | None = None,
        user_agent: str = "audio-bible-benchmark-factory/0.1",
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("api_key must be non-empty")
        self._api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.user_agent = user_agent
        self._allowlist: frozenset[str] | None = (
            frozenset(downloadable_allowlist) if downloadable_allowlist is not None else None
        )

    def set_allowlist(self, fileset_ids: Iterable[str]) -> None:
        self._allowlist = frozenset(fileset_ids)

    def _assert_downloadable(self, fileset_id: str) -> None:
        if self._allowlist is not None and fileset_id not in self._allowlist:
            raise NonDownloadableError(
                f"Fileset {fileset_id!r} is NOT in the verified /api/download/list allowlist. "
                "Refusing download to respect Bible Brain downloadable-only boundaries."
            )

    def _get_json(self, path: str, params: dict[str, Any] | None = None) -> Any:
        query = {k: str(v) for k, v in (params or {}).items() if v is not None}
        query["v"] = "4"
        query["key"] = self._api_key
        url = f"{self.base_url}/{path.lstrip('/')}?{urllib.parse.urlencode(query)}"
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as exc:
                last_err = exc
                if exc.code in (400, 401, 403, 404):
                    body = exc.read().decode("utf-8", errors="replace")[:300]
                    raise RuntimeError(
                        f"Bible Brain HTTP {exc.code} on /{path}: {redact_secrets(body)}"
                    ) from None
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_err = exc

            if attempt < self.max_retries:
                time.sleep(self.backoff_s * (2 ** (attempt - 1)))

        raise RuntimeError(f"Bible Brain request failed for /{path}: {redact_secrets(str(last_err))}")

    def list_downloadable(
        self,
        *,
        max_workers: int = 10,
        progress_cb: Callable[[int, int], None] | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch the complete /api/download/list catalog concurrently."""
        first = self._get_json("download/list", {"page": 1})
        items = list(first.get("data", []))
        pag = first.get("meta", {}).get("pagination", {})
        total_pages = int(pag.get("total_pages", 1))
        if progress_cb:
            progress_cb(1, total_pages)

        if total_pages > 1:
            def _fetch(page: int) -> list[dict[str, Any]]:
                res = self._get_json("download/list", {"page": page})
                return list(res.get("data", []))

            done = 1
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                for chunk in pool.map(_fetch, range(2, total_pages + 1)):
                    items.extend(chunk)
                    done += 1
                    if progress_cb and (done % 20 == 0 or done == total_pages):
                        progress_cb(done, total_pages)
        return items

    def list_timestamp_filesets(self) -> set[str]:
        """Return all fileset IDs that publish verse-level timestamps."""
        raw = self._get_json("timestamps")
        rows = raw if isinstance(raw, list) else raw.get("data", [])
        return {str(row["fileset_id"]) for row in rows if isinstance(row, dict) and "fileset_id" in row}

    def get_download_fileset(self, fileset_id: str) -> dict[str, Any]:
        """Fetch chapter download manifest (signed chapter MP3s + optional full zip_file)."""
        self._assert_downloadable(fileset_id)
        return self._get_json(f"download/{fileset_id}")

    def get_chapter_timestamps(self, fileset_id: str, book: str, chapter: int) -> list[dict[str, Any]]:
        """Fetch verse start timestamps (in seconds) for a specific book/chapter."""
        raw = self._get_json(f"timestamps/{fileset_id}/{book.upper()}/{chapter}")
        if isinstance(raw, list):
            return raw
        if isinstance(raw, dict):
            return list(raw.get("data", []))
        return []

    def get_chapter_text(self, text_fileset_id: str, book: str, chapter: int) -> list[dict[str, Any]]:
        """Fetch verse-by-verse text for a downloadable text fileset."""
        self._assert_downloadable(text_fileset_id)
        raw = self._get_json(f"bibles/filesets/{text_fileset_id}/{book.upper()}/{chapter}")
        if isinstance(raw, dict):
            return list(raw.get("data", []))
        if isinstance(raw, list):
            return raw
        return []

    def download_file(self, url: str, dest: Path, *, overwrite: bool = False) -> DownloadResult:
        """Stream a file to disk atomically with SHA-256 hashing."""
        dest = dest.expanduser().resolve()
        if dest.is_file() and dest.stat().st_size > 0 and not overwrite:
            return DownloadResult(
                path=dest,
                bytes_written=dest.stat().st_size,
                sha256=_sha256_file(dest),
                cached=True,
            )

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        req = urllib.request.Request(url, headers={"User-Agent": self.user_agent})
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            hasher = hashlib.sha256()
            total = 0
            try:
                with urllib.request.urlopen(req, timeout=max(self.timeout_s, 60.0)) as resp, tmp.open("wb") as out:
                    while True:
                        chunk = resp.read(1024 * 128)
                        if not chunk:
                            break
                        out.write(chunk)
                        hasher.update(chunk)
                        total += len(chunk)
                tmp.replace(dest)
                return DownloadResult(path=dest, bytes_written=total, sha256=hasher.hexdigest(), cached=False)
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_err = exc
                if tmp.exists():
                    tmp.unlink(missing_ok=True)
                if attempt < self.max_retries:
                    time.sleep(self.backoff_s * (2 ** (attempt - 1)))

        raise RuntimeError(f"Download failed for {dest.name}: {redact_secrets(str(last_err))}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
