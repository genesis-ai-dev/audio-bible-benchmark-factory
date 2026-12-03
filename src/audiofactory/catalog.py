"""Local SQLite catalog of downloadable Bible Brain filesets, timestamps, and paired texts."""

from __future__ import annotations

import json
import sqlite3
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audiofactory.canon import parse_fileset_id
from audiofactory.client import BibleBrainClient

AUDIO_TYPES = frozenset({"audio", "audio_drama"})
TEXT_TYPES = frozenset({"text_plain", "text_json", "text_usx", "text_format"})
TEXT_TYPE_PRIORITY = {"text_plain": 0, "text_json": 1, "text_usx": 2, "text_format": 3}


@dataclass(frozen=True)
class FilesetRecord:
    fileset_id: str
    media_type: str
    language: str
    licensor: str
    iso3: str
    bible_id: str
    testament: str
    is_drama: bool | None
    codec: str
    has_timestamps: bool
    paired_text_fileset_id: str | None
    paired_text_match: str | None  # "same_bible" | "same_iso" | None


class DownloadableCatalog:
    """SQLite-backed index of /api/download/list joined with /api/timestamps."""

    def __init__(self, db_path: str | Path) -> None:
        self.db_path = Path(db_path).expanduser().resolve()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._init_schema()

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS catalog_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS filesets (
                    fileset_id TEXT PRIMARY KEY,
                    media_type TEXT NOT NULL,
                    language TEXT NOT NULL,
                    licensor TEXT NOT NULL,
                    iso3 TEXT NOT NULL,
                    bible_id TEXT NOT NULL,
                    testament TEXT NOT NULL,
                    is_drama INTEGER,
                    codec TEXT NOT NULL,
                    has_timestamps INTEGER NOT NULL DEFAULT 0,
                    paired_text_fileset_id TEXT,
                    paired_text_match TEXT
                );
                CREATE INDEX IF NOT EXISTS idx_filesets_iso3 ON filesets(iso3);
                CREATE INDEX IF NOT EXISTS idx_filesets_type ON filesets(media_type);
                CREATE INDEX IF NOT EXISTS idx_filesets_bible ON filesets(bible_id);
                CREATE INDEX IF NOT EXISTS idx_filesets_ts ON filesets(has_timestamps);
                """
            )

    def sync_from_client(
        self,
        client: BibleBrainClient,
        *,
        max_workers: int = 10,
        progress_cb=None,
    ) -> dict[str, Any]:
        items = client.list_downloadable(max_workers=max_workers, progress_cb=progress_cb)
        ts_ids = client.list_timestamp_filesets()
        return self.ingest(items, ts_ids)

    def ingest(self, items: Iterable[Mapping[str, Any]], timestamp_fileset_ids: Iterable[str]) -> dict[str, Any]:
        ts_set = frozenset(timestamp_fileset_ids)
        raw_list = list(items)

        text_by_bible: dict[str, list[tuple[int, str]]] = defaultdict(list)
        text_by_iso: dict[str, list[tuple[int, str]]] = defaultdict(list)

        parsed_rows: list[tuple[Mapping[str, Any], dict[str, Any]]] = []
        for item in raw_list:
            fs_id = str(item.get("fileset_id") or "").strip()
            if not fs_id:
                continue
            mtype = str(item.get("type") or "").strip()
            meta = parse_fileset_id(fs_id)
            parsed_rows.append((item, meta))
            if mtype in TEXT_TYPES:
                prio = TEXT_TYPE_PRIORITY.get(mtype, 9)
                # Prefer clean non-suffix plain text filesets over _ET when equal priority
                sub_prio = 0 if "_" not in fs_id else 1
                rank = prio * 10 + sub_prio
                text_by_bible[str(meta["bible_id"])].append((rank, fs_id))
                text_by_iso[str(meta["iso3"])].append((rank, fs_id))

        best_text_by_bible = {k: min(v)[1] for k, v in text_by_bible.items()}
        best_text_by_iso = {k: min(v)[1] for k, v in text_by_iso.items()}

        rows_to_insert = []
        for item, meta in parsed_rows:
            fs_id = str(meta["fileset_id"])
            mtype = str(item.get("type") or "").strip()
            iso3 = str(meta["iso3"])
            bible_id = str(meta["bible_id"])
            is_drama_val = meta["is_drama"]
            if is_drama_val is None and mtype in ("audio", "audio_drama"):
                is_drama_val = mtype == "audio_drama"
            drama_int = None if is_drama_val is None else (1 if is_drama_val else 0)

            paired_text = None
            paired_match = None
            if mtype in AUDIO_TYPES:
                if bible_id in best_text_by_bible:
                    paired_text = best_text_by_bible[bible_id]
                    paired_match = "same_bible"
                elif iso3 in best_text_by_iso:
                    paired_text = best_text_by_iso[iso3]
                    paired_match = "same_iso"

            rows_to_insert.append(
                (
                    fs_id,
                    mtype,
                    str(item.get("language") or "").strip(),
                    str(item.get("licensor") or "").strip(),
                    iso3,
                    bible_id,
                    str(meta["testament"]),
                    drama_int,
                    str(meta["codec"]),
                    1 if fs_id in ts_set else 0,
                    paired_text,
                    paired_match,
                )
            )

        now = datetime.now(timezone.utc).isoformat()
        with self._connect() as conn:
            conn.execute("DELETE FROM filesets")
            conn.executemany(
                """
                INSERT OR REPLACE INTO filesets (
                    fileset_id, media_type, language, licensor, iso3, bible_id,
                    testament, is_drama, codec, has_timestamps,
                    paired_text_fileset_id, paired_text_match
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                rows_to_insert,
            )
            conn.execute(
                "INSERT OR REPLACE INTO catalog_meta (key, value) VALUES ('synced_at', ?)",
                (now,),
            )
            conn.execute(
                "INSERT OR REPLACE INTO catalog_meta (key, value) VALUES ('timestamp_filesets_total', ?)",
                (str(len(ts_set)),),
            )
            conn.commit()

        return self.stats()

    def allowlist(self) -> set[str]:
        with self._connect() as conn:
            rows = conn.execute("SELECT fileset_id FROM filesets").fetchall()
        return {str(r["fileset_id"]) for r in rows}

    def get(self, fileset_id: str) -> FilesetRecord | None:
        with self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM filesets WHERE fileset_id = ?", (fileset_id,)
            ).fetchone()
        return _row_to_record(row) if row else None

    def query(
        self,
        *,
        media_types: Iterable[str] = ("audio", "audio_drama"),
        codec: str | None = "mp3",
        has_timestamps: bool | None = None,
        has_paired_text: bool | None = None,
        same_bible_text_only: bool = False,
        is_drama: bool | None = None,
        testament: str | None = None,
        iso3: str | None = None,
        licensor_contains: str | None = None,
        language_contains: str | None = None,
        limit: int | None = 100,
    ) -> list[FilesetRecord]:
        clauses: list[str] = []
        params: list[Any] = []

        mtypes = list(media_types)
        if mtypes:
            placeholders = ",".join("?" for _ in mtypes)
            clauses.append(f"media_type IN ({placeholders})")
            params.extend(mtypes)
        if codec is not None:
            clauses.append("codec = ?")
            params.append(codec.lower())
        if has_timestamps is not None:
            clauses.append("has_timestamps = ?")
            params.append(1 if has_timestamps else 0)
        if same_bible_text_only:
            clauses.append("paired_text_match = 'same_bible'")
        elif has_paired_text is True:
            clauses.append("paired_text_fileset_id IS NOT NULL")
        elif has_paired_text is False:
            clauses.append("paired_text_fileset_id IS NULL")
        if is_drama is not None:
            clauses.append("is_drama = ?")
            params.append(1 if is_drama else 0)
        if testament is not None:
            clauses.append("testament = ?")
            params.append(testament)
        if iso3 is not None:
            clauses.append("iso3 = ?")
            params.append(iso3.lower())
        if licensor_contains:
            clauses.append("LOWER(licensor) LIKE ?")
            params.append(f"%{licensor_contains.lower()}%")
        if language_contains:
            clauses.append("LOWER(language) LIKE ?")
            params.append(f"%{language_contains.lower()}%")

        sql = "SELECT * FROM filesets"
        if clauses:
            sql += " WHERE " + " AND ".join(clauses)
        sql += " ORDER BY iso3 ASC, fileset_id ASC"
        if limit is not None:
            sql += " LIMIT ?"
            params.append(int(limit))

        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        return [_row_to_record(r) for r in rows]

    def stats(self) -> dict[str, Any]:
        with self._connect() as conn:
            meta = {
                str(r["key"]): str(r["value"])
                for r in conn.execute("SELECT key, value FROM catalog_meta").fetchall()
            }
            rows = conn.execute("SELECT * FROM filesets").fetchall()

        by_type = Counter(str(r["media_type"]) for r in rows)
        mp3_audio = [r for r in rows if r["media_type"] in AUDIO_TYPES and r["codec"] == "mp3"]
        opus_audio = [r for r in rows if r["media_type"] in AUDIO_TYPES and r["codec"] != "mp3"]
        text_rows = [r for r in rows if r["media_type"] in TEXT_TYPES]
        ts_mp3 = [r for r in mp3_audio if r["has_timestamps"] == 1]
        triple_same_bible = [r for r in ts_mp3 if r["paired_text_match"] == "same_bible"]
        triple_same_iso = [r for r in ts_mp3 if r["paired_text_fileset_id"] is not None]
        non_drama_triple = [r for r in triple_same_bible if r["is_drama"] == 0]
        drama_triple = [r for r in triple_same_bible if r["is_drama"] == 1]
        pd_mp3 = [r for r in mp3_audio if "public domain" in str(r["licensor"]).lower()]

        return {
            "synced_at": meta.get("synced_at"),
            "total_downloadable_filesets": len(rows),
            "by_type": dict(by_type),
            "mp3_audio_filesets": len(mp3_audio),
            "opus_audio_filesets": len(opus_audio),
            "unique_audio_iso3": len({r["iso3"] for r in mp3_audio}),
            "unique_audio_bibles": len({r["bible_id"] for r in mp3_audio}),
            "unique_text_iso3": len({r["iso3"] for r in text_rows}),
            "mp3_audio_with_timestamps": len(ts_mp3),
            "unique_iso3_with_timestamps": len({r["iso3"] for r in ts_mp3}),
            "triple_same_bible_filesets": len(triple_same_bible),
            "triple_same_bible_iso3": len({r["iso3"] for r in triple_same_bible}),
            "triple_same_iso_filesets": len(triple_same_iso),
            "triple_same_iso_iso3": len({r["iso3"] for r in triple_same_iso}),
            "non_drama_triple_filesets": len(non_drama_triple),
            "non_drama_triple_iso3": len({r["iso3"] for r in non_drama_triple}),
            "drama_triple_filesets": len(drama_triple),
            "drama_triple_iso3": len({r["iso3"] for r in drama_triple}),
            "public_domain_mp3_filesets": len(pd_mp3),
            "top_licensors": Counter(str(r["licensor"]) for r in mp3_audio).most_common(12),
        }

    def export_summary_json(self, path: str | Path) -> Path:
        out = Path(path).expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(self.stats(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return out


def _row_to_record(row: sqlite3.Row) -> FilesetRecord:
    drama_raw = row["is_drama"]
    return FilesetRecord(
        fileset_id=str(row["fileset_id"]),
        media_type=str(row["media_type"]),
        language=str(row["language"]),
        licensor=str(row["licensor"]),
        iso3=str(row["iso3"]),
        bible_id=str(row["bible_id"]),
        testament=str(row["testament"]),
        is_drama=None if drama_raw is None else bool(drama_raw),
        codec=str(row["codec"]),
        has_timestamps=bool(row["has_timestamps"]),
        paired_text_fileset_id=row["paired_text_fileset_id"],
        paired_text_match=row["paired_text_match"],
    )
