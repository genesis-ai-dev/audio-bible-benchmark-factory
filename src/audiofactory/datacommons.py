"""Data Commons Developer API v1 client (https://datacommons.bible/api/v1)."""

from __future__ import annotations

import hashlib
import json
import time
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audiofactory.config import redact_secrets


class DataCommonsError(RuntimeError):
    """Structured error from the Data Commons Developer API."""

    def __init__(
        self,
        status: int,
        code: str,
        message: str,
        field_errors: dict[str, list[str]] | None = None,
    ) -> None:
        self.status = status
        self.code = code
        self.message = message
        self.field_errors = field_errors or {}
        super().__init__(f"Data Commons HTTP {status} [{code}]: {message}")


@dataclass(frozen=True)
class DataCommonsDownload:
    dataset: str
    entry_path: str
    local_path: Path
    bytes_written: int
    sha256: str
    verified: bool
    cached: bool


class _NoRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Capture 302/307 explicitly so Bearer auth is never forwarded to signed storage hosts."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


class DataCommonsClient:
    """Read-only REST client for https://datacommons.bible/api/v1."""

    def __init__(
        self,
        api_key: str,
        *,
        base_url: str = "https://datacommons.bible/api/v1",
        timeout_s: float = 30.0,
        max_retries: int = 3,
        backoff_s: float = 0.8,
        user_agent: str = "audio-bible-benchmark-factory/0.1",
    ) -> None:
        if not api_key or not api_key.strip():
            raise ValueError("DATA_COMMONS_API_KEY must be non-empty")
        self._api_key = api_key.strip()
        self.base_url = base_url.rstrip("/")
        self.timeout_s = timeout_s
        self.max_retries = max_retries
        self.backoff_s = backoff_s
        self.user_agent = user_agent
        self._no_redirect_opener = urllib.request.build_opener(_NoRedirectHandler)

    def _auth_headers(self) -> dict[str, str]:
        return {
            "Authorization": f"Bearer {self._api_key}",
            "User-Agent": self.user_agent,
            "Accept": "application/json",
        }

    def _request_json(self, path_or_url: str, params: dict[str, Any] | None = None) -> Any:
        if path_or_url.startswith(("http://", "https://")):
            url = path_or_url
        else:
            url = f"{self.base_url}/{path_or_url.lstrip('/')}"
        if params:
            pairs: list[tuple[str, str]] = []
            for k, v in params.items():
                if v is None:
                    continue
                if isinstance(v, (list, tuple)):
                    for item in v:
                        pairs.append((k, str(item)))
                else:
                    pairs.append((k, str(v)))
            if pairs:
                sep = "&" if "?" in url else "?"
                url = f"{url}{sep}{urllib.parse.urlencode(pairs)}"

        last_err: Exception | None = None
        for attempt in range(1, self.max_retries + 1):
            cur_url = url
            try:
                for _ in range(5):  # follow 307 canonical-slug redirects on same API host
                    req = urllib.request.Request(cur_url, headers=self._auth_headers())
                    try:
                        with self._no_redirect_opener.open(req, timeout=self.timeout_s) as resp:
                            return json.loads(resp.read().decode("utf-8"))
                    except urllib.error.HTTPError as exc:
                        if exc.code in (301, 302, 307, 308):
                            loc = exc.headers.get("Location")
                            if not loc:
                                raise
                            cur_url = urllib.parse.urljoin(cur_url, loc)
                            continue
                        raise _parse_api_error(exc) from None
            except DataCommonsError as exc:
                if exc.status in (400, 401, 403, 404, 405, 422):
                    raise
                last_err = exc
            except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
                last_err = exc

            if attempt < self.max_retries:
                time.sleep(self.backoff_s * (2 ** (attempt - 1)))

        raise RuntimeError(f"Data Commons request failed: {redact_secrets(str(last_err))}")

    def list_datasets(
        self,
        *,
        search: str | None = None,
        org: str | None = None,
        license_code: str | None = None,
        languages: Iterable[str] | None = None,
        data_type: str | None = None,
        hosting: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """List all matching published datasets across cursor pages."""
        params: dict[str, Any] = {
            "search": search,
            "org": org,
            "license": license_code,
            "language": list(languages) if languages else None,
            "dataType": data_type,
            "hosting": hosting,
            "limit": min(max(1, int(limit)), 1000),
        }
        datasets: list[dict[str, Any]] = []
        cursor: str | None = None
        while True:
            page_params = dict(params)
            if cursor:
                page_params["cursor"] = cursor
            page = self._request_json("datasets", page_params)
            datasets.extend(page.get("datasets", []))
            cursor = page.get("nextCursor")
            if not cursor:
                break
        return datasets

    def get_dataset(self, org: str, slug: str) -> dict[str, Any]:
        """Fetch full metadata and dataset cardMarkdown for a dataset."""
        return self._request_json(f"datasets/{org}/{slug}")

    def list_files(
        self,
        org: str,
        slug: str,
        *,
        kind: str | None = "file",
        prefix: str | None = None,
        limit: int = 1000,
    ) -> list[dict[str, Any]]:
        """List all file/folder entries for a dataset across cursor pages."""
        entries: list[dict[str, Any]] = []
        cursor: str | None = None
        norm_prefix = prefix.lstrip("/") if prefix else None
        while True:
            params: dict[str, Any] = {
                "kind": kind,
                "limit": min(max(1, int(limit)), 1000),
            }
            if cursor:
                params["cursor"] = cursor
            page = self._request_json(f"datasets/{org}/{slug}/files", params)
            for entry in page.get("entries", []):
                if norm_prefix and not str(entry.get("path", "")).startswith(norm_prefix):
                    continue
                entries.append(entry)
            cursor = page.get("nextCursor")
            if not cursor:
                break
        entries.sort(key=lambda e: str(e.get("path", "")))
        return entries

    def resolve_download_redirect(self, download_url: str) -> str:
        """Request downloadUrl with Bearer auth, follow any 307 slug redirect, and return the 302 Location."""
        cur_url = download_url
        for _ in range(5):
            req = urllib.request.Request(cur_url, headers=self._auth_headers())
            try:
                with self._no_redirect_opener.open(req, timeout=self.timeout_s) as resp:
                    # Unexpected 200 direct bytes URL
                    return resp.geturl()
            except urllib.error.HTTPError as exc:
                if exc.code == 307:
                    loc = exc.headers.get("Location")
                    if not loc:
                        raise _parse_api_error(exc) from None
                    cur_url = urllib.parse.urljoin(cur_url, loc)
                    continue
                if exc.code in (301, 302, 303):
                    loc = exc.headers.get("Location")
                    if not loc:
                        raise _parse_api_error(exc) from None
                    return loc
                raise _parse_api_error(exc) from None
        raise RuntimeError("Too many redirects resolving Data Commons downloadUrl")

    def download_entry(
        self,
        dataset_identifier: str,
        entry: dict[str, Any],
        dest_root: Path,
        *,
        overwrite: bool = False,
    ) -> DataCommonsDownload:
        """Download one file entry via fresh 302 redirect (stripping Bearer on storage host) and verify SHA-256."""
        rel_path = str(entry["path"]).lstrip("/")
        expected_sha = entry.get("sha256")
        expected_size = entry.get("size")
        dest = (dest_root / rel_path).resolve()

        # Prevent path traversal outside dest_root
        dest_root_resolved = dest_root.resolve()
        if not str(dest).startswith(str(dest_root_resolved)):
            raise ValueError(f"Unsafe entry path outside destination root: {rel_path!r}")

        if dest.is_file() and not overwrite:
            existing_size = dest.stat().st_size
            if expected_sha:
                existing_sha = _sha256_file(dest)
                if existing_sha == expected_sha:
                    return DataCommonsDownload(
                        dataset=dataset_identifier,
                        entry_path=rel_path,
                        local_path=dest,
                        bytes_written=existing_size,
                        sha256=existing_sha,
                        verified=True,
                        cached=True,
                    )
            elif expected_size is not None and existing_size == int(expected_size):
                return DataCommonsDownload(
                    dataset=dataset_identifier,
                    entry_path=rel_path,
                    local_path=dest,
                    bytes_written=existing_size,
                    sha256=_sha256_file(dest),
                    verified=False,
                    cached=True,
                )

        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_suffix(dest.suffix + ".part")
        download_url = str(entry["downloadUrl"])
        last_err: Exception | None = None

        for attempt in range(1, self.max_retries + 1):
            hasher = hashlib.sha256()
            total = 0
            try:
                # Fresh 302 redirect on every attempt (signed storage URLs live 60s)
                target_url = self.resolve_download_redirect(download_url)
                # Do NOT send Data Commons Bearer header to third-party signed storage host
                req = urllib.request.Request(target_url, headers={"User-Agent": self.user_agent})
                with urllib.request.urlopen(req, timeout=max(self.timeout_s, 120.0)) as resp, tmp.open("wb") as out:
                    while True:
                        chunk = resp.read(1024 * 256)
                        if not chunk:
                            break
                        out.write(chunk)
                        hasher.update(chunk)
                        total += len(chunk)

                actual_sha = hasher.hexdigest()
                if expected_sha and actual_sha != expected_sha:
                    tmp.unlink(missing_ok=True)
                    raise ValueError(
                        f"SHA-256 mismatch for {dataset_identifier}/{rel_path}: "
                        f"expected {expected_sha}, got {actual_sha}"
                    )

                tmp.replace(dest)
                return DataCommonsDownload(
                    dataset=dataset_identifier,
                    entry_path=rel_path,
                    local_path=dest,
                    bytes_written=total,
                    sha256=actual_sha,
                    verified=bool(expected_sha),
                    cached=False,
                )
            except DataCommonsError as exc:
                if exc.status in (401, 403, 404):
                    raise
                last_err = exc
            except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
                last_err = exc
                if tmp.exists():
                    tmp.unlink(missing_ok=True)

            if attempt < self.max_retries:
                time.sleep(self.backoff_s * (2 ** (attempt - 1)))

        raise RuntimeError(f"Failed downloading {dataset_identifier}/{rel_path}: {redact_secrets(str(last_err))}")


def parse_dataset_ref(ref: str) -> tuple[str, str]:
    parts = [p.strip() for p in ref.strip().strip("/").split("/") if p.strip()]
    if len(parts) != 2:
        raise ValueError(f"Expected '<org>/<slug>' dataset identifier, got {ref!r}")
    return parts[0], parts[1]


def _parse_api_error(exc: urllib.error.HTTPError) -> DataCommonsError:
    raw = exc.read().decode("utf-8", errors="replace")
    try:
        payload = json.loads(raw)
        err = payload.get("error", {}) if isinstance(payload, dict) else {}
        return DataCommonsError(
            status=exc.code,
            code=str(err.get("code") or f"http_{exc.code}"),
            message=redact_secrets(str(err.get("message") or raw[:300])),
            field_errors=err.get("fieldErrors") if isinstance(err.get("fieldErrors"), dict) else None,
        )
    except json.JSONDecodeError:
        return DataCommonsError(
            status=exc.code,
            code=f"http_{exc.code}",
            message=redact_secrets(raw[:300] or exc.reason),
        )


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
