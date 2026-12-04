"""LangQuest CC0 oral Bible translation catalog and R2 audio ingestor.

Reads strictly non-PII language metadata, canonical USFM unit hierarchy,
verse marks (`v1.CardVerseSet`), and target recordings (`v1.RecordingAdded`)
through LangQuest's read-only SQL gate (`POST /ops/api/read`), then fetches
content-addressed CC0 audio blobs (`<org_id>/<stream_id>/<sha256>.<ext>`)
from Cloudflare R2 (`langquest-next-blobs`) with SHA-256 verification.

Never reads user profiles, emails, display names, private notes, or secrets.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audiofactory.config import redact_secrets

DEFAULT_READ_URL = "https://app.langquest.org/ops/api/read"
DEFAULT_R2_BUCKET = "langquest-next-blobs"
DEFAULT_LICENSE = "CC0-1.0"

# Matches e.g. "sub.langquest.langquest.bible.chapters/1CO.1" or ".../JUD.1"
_UNIT_CHAPTER_RE = re.compile(r"/([1-3]?[A-Z]{2,3})\.(\d+)$")
_UNIT_BOOK_RE = re.compile(r"/([1-3]?[A-Z]{2,3})$")
_CH_VERSE_RE = re.compile(r"^(\d+):(\d+)$")


@dataclass(frozen=True)
class UnitRef:
    """Canonical USFM book/chapter parsed from a LangQuest unit_id."""

    unit_id: str
    book: str | None
    chapter: int | None


@dataclass(frozen=True)
class LangQuestClip:
    """One CC0 oral Bible translation audio recording card."""

    language_code: str
    org_id: str
    stream_id: str
    unit_id: str
    book: str | None
    chapter: int | None
    verse_start: int | None
    verse_end: int | None
    vref: str | None
    sha256: str
    audio_format: str
    duration_ms: int
    r2_key: str
    license: str = DEFAULT_LICENSE

    def to_dict(self) -> dict[str, Any]:
        return {
            "language_code": self.language_code,
            "org_id": self.org_id,
            "stream_id": self.stream_id,
            "unit_id": self.unit_id,
            "book": self.book,
            "chapter": self.chapter,
            "verse_start": self.verse_start,
            "verse_end": self.verse_end,
            "vref": self.vref,
            "sha256": self.sha256,
            "audio_format": self.audio_format,
            "duration_ms": self.duration_ms,
            "r2_key": self.r2_key,
            "license": self.license,
        }


def parse_unit_id(unit_id: str) -> UnitRef:
    """Parse canonical USFM book and chapter from a LangQuest unit_id string."""
    m = _UNIT_CHAPTER_RE.search(unit_id)
    if m:
        return UnitRef(unit_id=unit_id, book=m.group(1), chapter=int(m.group(2)))
    mb = _UNIT_BOOK_RE.search(unit_id)
    if mb:
        return UnitRef(unit_id=unit_id, book=mb.group(1), chapter=None)
    return UnitRef(unit_id=unit_id, book=None, chapter=None)


def _parse_cv(cv: str | None) -> tuple[int, int] | None:
    if not cv:
        return None
    m = _CH_VERSE_RE.match(cv.strip())
    if not m:
        return None
    return int(m.group(1)), int(m.group(2))


def derive_card_verses(
    cards: list[dict[str, Any]],
    marks_by_hash: dict[str, dict[str, Any]],
    *,
    book: str | None,
    default_chapter: int | None,
) -> list[tuple[int | None, int | None, int | None, str | None]]:
    """Derive `(chapter, verse_start, verse_end, vref)` down a recording's ordered cards.

    Mirrors `packages/core/src/verses.ts` in langquest-next:
    - `set`: uses explicit `from`/`to` ("ch:v")
    - `join`: repeats the verse span of the card immediately above
    - `next`: increments verse by +1 from the last cursor
    - `none` / absent: unlabelled (`None`)
    """
    out: list[tuple[int | None, int | None, int | None, str | None]] = []
    prev_span: tuple[int, int, int] | None = None  # (chapter, vs, ve)
    cursor_ch: int | None = default_chapter
    cursor_v: int = 0

    for card in cards:
        h = str(card.get("hash") or "")
        m = marks_by_hash.get(h)
        if not m or m.get("mark") == "none":
            out.append((default_chapter, None, None, None))
            continue

        kind = str(m.get("mark") or "")
        span: tuple[int, int, int] | None = None
        if kind == "set":
            p_from = _parse_cv(m.get("from"))
            p_to = _parse_cv(m.get("to")) or p_from
            if p_from and p_to:
                span = (p_from[0], p_from[1], p_to[1])
        elif kind == "join" and prev_span is not None and out and out[-1][1] is not None:
            span = prev_span
        elif kind == "next" and cursor_ch is not None:
            nxt = cursor_v + 1
            span = (cursor_ch, nxt, nxt)

        if span is None:
            out.append((default_chapter, None, None, None))
            continue

        ch, vs, ve = span
        prev_span = span
        cursor_ch, cursor_v = ch, ve
        if book:
            vref = f"{book} {ch}:{vs}" if vs == ve else f"{book} {ch}:{vs}-{ve}"
        else:
            vref = None
        out.append((ch, vs, ve, vref))
    return out


class LangQuestReadGateClient:
    """Read-only HTTPS client for LangQuest's `/ops/api/read` SQL gate."""

    def __init__(
        self,
        read_token: str,
        *,
        read_url: str = DEFAULT_READ_URL,
        timeout_s: float = 30.0,
        min_interval_s: float = 1.05,
        max_retries: int = 4,
    ) -> None:
        self._token = read_token.strip()
        if not self._token:
            raise ValueError("LangQuest read token must be non-empty.")
        self.read_url = read_url.rstrip("/")
        self.timeout_s = timeout_s
        self.min_interval_s = max(0.0, float(min_interval_s))
        self.max_retries = max(0, int(max_retries))
        self._last_req_ts = 0.0

    def _scrub(self, msg: str) -> str:
        return redact_secrets(msg.replace(self._token, "REDACTED_LANGQUEST_TOKEN"))

    def query(self, sql: str, params: list[Any] | None = None) -> list[dict[str, Any]]:
        """Execute a single read-only SQL SELECT/WITH statement with 429 rate-limit backoff."""
        body = json.dumps({"sql": sql, "params": params or []}).encode("utf-8")
        payload: dict[str, Any] | None = None
        for attempt in range(self.max_retries + 1):
            wait_s = self.min_interval_s - (time.monotonic() - self._last_req_ts)
            if wait_s > 0:
                time.sleep(wait_s)
            req = urllib.request.Request(
                self.read_url,
                data=body,
                method="POST",
                headers={
                    "Authorization": f"Bearer {self._token}",
                    "Content-Type": "application/json",
                    "User-Agent": "audio-bible-benchmark-factory/0.1",
                },
            )
            self._last_req_ts = time.monotonic()
            try:
                with urllib.request.urlopen(req, timeout=self.timeout_s) as resp:
                    payload = json.loads(resp.read().decode("utf-8"))
                break
            except urllib.error.HTTPError as exc:
                detail = exc.read().decode("utf-8", errors="replace")[:400]
                if exc.code == 429 and attempt < self.max_retries:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    sleep_s = float(retry_after) if (retry_after and retry_after.isdigit()) else min(65.0, 15.0 * (attempt + 1))
                    time.sleep(sleep_s)
                    continue
                raise RuntimeError(self._scrub(f"LangQuest read gate HTTP {exc.code}: {detail}")) from None
            except urllib.error.URLError as exc:
                if attempt < self.max_retries:
                    time.sleep(2.0 * (attempt + 1))
                    continue
                raise RuntimeError(self._scrub(f"LangQuest read gate network error: {exc}")) from None

        assert payload is not None
        if "error" in payload:
            raise RuntimeError(self._scrub(f"LangQuest SQL error: {payload['error']}"))
        cols = payload.get("columns", [])
        rows = payload.get("rows", [])
        return [dict(zip(cols, r, strict=False)) for r in rows]

    def list_languages_summary(self, *, limit: int = 100) -> list[dict[str, Any]]:
        """Return CC0 language codes ranked by target recording & verse-mark counts (zero PII)."""
        return self.query(
            """
            WITH rec AS (
              SELECT e.org_id, e.stream_id,
                     count(*) FILTER (WHERE e.type = 'v1.RecordingAdded' AND e.payload->>'kind' = 'target') AS n_rec,
                     count(*) FILTER (WHERE e.type = 'v1.CardVerseSet') AS n_marks,
                     count(DISTINCT split_part(split_part(e.payload->>'unitId', '/', 2), '.', 1))
                       FILTER (WHERE e.type = 'v1.CardVerseSet') AS n_books
              FROM public.events e
              WHERE e.type IN ('v1.RecordingAdded', 'v1.CardVerseSet')
              GROUP BY 1, 2
            )
            SELECT l.code,
                   min(l.added_name) AS name,
                   count(DISTINCT l.language_id) AS n_projects,
                   coalesce(sum(rec.n_rec), 0) AS n_target_recordings,
                   coalesce(sum(rec.n_marks), 0) AS n_verse_marks,
                   coalesce(max(rec.n_books), 0) AS n_marked_books
            FROM public.languages l
            JOIN rec ON rec.org_id = l.org_id AND rec.stream_id = l.language_id
            WHERE l.code IS NOT NULL AND trim(l.code) <> ''
            GROUP BY l.code
            ORDER BY n_verse_marks DESC, n_target_recordings DESC
            LIMIT $1
            """,
            [int(limit)],
        )

    def fetch_language_clips(
        self,
        language_code: str,
        *,
        books: set[str] | None = None,
        max_events: int = 5000,
    ) -> list[LangQuestClip]:
        """Fetch canonical verse-mapped CC0 target audio clip records for one language code.

        Uses keyset pagination (`server_seq > $last_seq`, page size 900) to respect the
        read gate's 1,000-row per-query ceiling cleanly.
        """
        projects = self.query(
            "SELECT org_id, language_id, code FROM public.languages WHERE lower(code) = lower($1)",
            [language_code],
        )
        if not projects:
            return []

        clips: list[LangQuestClip] = []
        seen_keys: set[str] = set()

        for proj in projects:
            org_id = str(proj["org_id"])
            stream_id = str(proj["language_id"])
            code = str(proj["code"])

            book_filter_sql = ""
            book_list = sorted(books) if books else []
            if book_list:
                placeholders = ", ".join(f"${i}" for i in range(4, 4 + len(book_list)))
                book_filter_sql = (
                    f" AND upper(split_part(split_part(payload->>'unitId', '/', 2), '.', 1)) IN ({placeholders})"
                )

            # 1. Fetch CardVerseSet marks for this stream (keyset paged, book-filtered in SQL)
            marks_by_unit: dict[str, dict[str, dict[str, Any]]] = {}
            last_seq = 0
            fetched = 0
            while fetched < max_events:
                params: list[Any] = [org_id, stream_id, last_seq, *book_list]
                rows = self.query(
                    f"""
                    SELECT server_seq,
                           payload->>'unitId' AS unit_id,
                           payload->>'hash' AS hash,
                           payload->>'mark' AS mark,
                           payload->>'from' AS v_from,
                           payload->>'to' AS v_to
                    FROM public.events
                    WHERE org_id = $1 AND stream_id = $2
                      AND type = 'v1.CardVerseSet'
                      AND server_seq > $3
                      {book_filter_sql}
                    ORDER BY server_seq ASC
                    LIMIT 900
                    """,
                    params,
                )
                if not rows:
                    break
                for r in rows:
                    last_seq = int(r["server_seq"])
                    uid = str(r["unit_id"] or "")
                    h = str(r["hash"] or "")
                    if uid and h:
                        marks_by_unit.setdefault(uid, {})[h] = {
                            "mark": r["mark"],
                            "from": r["v_from"],
                            "to": r["v_to"],
                        }
                fetched += len(rows)
                if len(rows) < 900:
                    break

            # 2. Fetch target RecordingAdded events (keyset paged, book-filtered in SQL)
            last_seq = 0
            fetched = 0
            while fetched < max_events:
                params = [org_id, stream_id, last_seq, *book_list]
                rows = self.query(
                    f"""
                    SELECT server_seq,
                           payload->>'unitId' AS unit_id,
                           payload->'cards' AS cards
                    FROM public.events
                    WHERE org_id = $1 AND stream_id = $2
                      AND type = 'v1.RecordingAdded'
                      AND payload->>'kind' = 'target'
                      AND server_seq > $3
                      {book_filter_sql}
                    ORDER BY server_seq ASC
                    LIMIT 900
                    """,
                    params,
                )
                if not rows:
                    break
                for r in rows:
                    last_seq = int(r["server_seq"])
                    uid = str(r["unit_id"] or "")
                    uref = parse_unit_id(uid)
                    if books and (uref.book is None or uref.book.upper() not in books):
                        continue
                    cards = r.get("cards") or []
                    if not isinstance(cards, list):
                        continue
                    derived = derive_card_verses(
                        cards,
                        marks_by_unit.get(uid, {}),
                        book=uref.book,
                        default_chapter=uref.chapter,
                    )
                    for card, (ch, vs, ve, vref) in zip(cards, derived, strict=False):
                        h = str(card.get("hash") or "").strip().lower()
                        if len(h) != 64:
                            continue
                        fmt = str(card.get("format") or "wav").strip().lower()
                        dur_ms = int(card.get("durationMs") or 0)
                        r2_key = f"{org_id}/{stream_id}/{h}.{fmt}"
                        if r2_key in seen_keys:
                            continue
                        seen_keys.add(r2_key)
                        clips.append(
                            LangQuestClip(
                                language_code=code,
                                org_id=org_id,
                                stream_id=stream_id,
                                unit_id=uid,
                                book=uref.book,
                                chapter=ch,
                                verse_start=vs,
                                verse_end=ve,
                                vref=vref,
                                sha256=h,
                                audio_format=fmt,
                                duration_ms=dur_ms,
                                r2_key=r2_key,
                            )
                        )
                fetched += len(rows)
                if len(rows) < 900:
                    break
        return clips


def verify_sha256(path: Path, expected_hex: str) -> bool:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest().lower() == expected_hex.lower()


def download_r2_clip_via_wrangler(
    clip: LangQuestClip,
    dest_dir: Path,
    *,
    bucket: str = DEFAULT_R2_BUCKET,
    account_id: str | None = None,
    overwrite: bool = False,
) -> Path:
    """Download one CC0 audio blob from Cloudflare R2 via `npx wrangler r2 object get --remote`."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    dst = dest_dir / f"{clip.sha256}.{clip.audio_format}"
    if dst.is_file() and not overwrite and verify_sha256(dst, clip.sha256):
        return dst

    wrangler = shutil.which("wrangler")
    cmd = (
        [wrangler] if wrangler else ["npx", "--yes", "wrangler"]
    ) + ["r2", "object", "get", f"{bucket}/{clip.r2_key}", "--file", str(dst), "--remote"]

    env = dict(os.environ)
    if account_id:
        env["CLOUDFLARE_ACCOUNT_ID"] = account_id

    proc = subprocess.run(cmd, check=False, capture_output=True, text=True, env=env)
    if proc.returncode != 0:
        raise RuntimeError(f"wrangler r2 get failed for {clip.r2_key}: {proc.stderr[:300]}")
    if not verify_sha256(dst, clip.sha256):
        dst.unlink(missing_ok=True)
        raise RuntimeError(f"SHA-256 verification failed for {clip.r2_key}")
    return dst


def download_clips_batch(
    clips: list[LangQuestClip],
    dest_dir: Path,
    *,
    bucket: str = DEFAULT_R2_BUCKET,
    account_id: str | None = None,
    workers: int = 4,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Download a batch of CC0 audio clips with content-hash verification."""
    results: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        futs = {
            pool.submit(
                download_r2_clip_via_wrangler,
                c,
                dest_dir,
                bucket=bucket,
                account_id=account_id,
                overwrite=overwrite,
            ): c
            for c in clips
        }
        for fut in as_completed(futs):
            clip = futs[fut]
            path = fut.result()
            results.append({**clip.to_dict(), "local_path": str(path), "verified": True})
    return results
