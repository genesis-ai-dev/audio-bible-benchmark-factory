"""Davar Audio Bibles local catalog and sanctioned archive ingestor.

Parses Davar Audio Bible IDs (e.g. ``ASMBCS_DAVR_FB_N`` -> ISO ``asm``,
partner ``BCS``, scope ``FB``), summarizes local catalog manifests, and
unpacks user-downloaded or partner-delivered ``.zip`` / folder archives into
standardized chapter JSONL manifests ready for forced verse alignment and the
8-Gate Blind Audio Bible QA Battery.

This module intentionally does NOT attempt to bypass anti-bot/Cloudflare gates
on remote servers; place authorized Davar ``.zip`` archives or Data Commons
exports in ``data/davar/`` and run ``audiofactory davar-ingest``.
"""

from __future__ import annotations

import hashlib
import json
import re
import zipfile
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from audiofactory.canon import BOOK_RANK

AUDIO_EXTENSIONS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".opus"}

# Common USFM book codes / numeric prefixes found in Davar / DBS chapter filenames
_BOOK_RE = re.compile(r"(?:^|[_\-\s/])(?:\d{1,2}[_\-\s])?([A-Z0-9]{3})[_\-\s]?(\d{1,3})\b", re.IGNORECASE)


@dataclass(frozen=True)
class DavarBibleEntry:
    bible_id: str
    iso3: str
    partner: str
    scope: str
    title: str
    vernacular: str = ""
    download_url: str = ""
    player_url: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def parse_davar_bible_id(bible_id: str) -> dict[str, str]:
    """Parse a Davar/DBS Bible ID like ``ASMBCS_DAVR_FB_N`` or ``KFXTLF03314_DAVR_NT_N``."""
    raw = bible_id.strip()
    parts = raw.split("_")
    head = parts[0] if parts else raw
    iso3 = head[:3].lower() if len(head) >= 3 else head.lower()
    partner = head[3:] if len(head) > 3 else ""
    scope = parts[2].upper() if len(parts) >= 3 else ""
    voice_code = parts[3].upper() if len(parts) >= 4 else ""
    return {
        "bible_id": raw,
        "iso3": iso3,
        "partner": partner,
        "scope": scope,
        "voice_code": voice_code,
    }


def load_davar_catalog(catalog_path: str | Path) -> list[DavarBibleEntry]:
    """Load a local ``davar_catalog_seed.json`` or DBS ``index.json`` file."""
    p = Path(catalog_path)
    data = json.loads(p.read_text(encoding="utf-8"))
    rows = data["entries"] if isinstance(data, dict) and "entries" in data else data
    out: list[DavarBibleEntry] = []
    for row in rows:
        bid = str(row.get("id") or row.get("bible_id") or "").strip()
        if not bid:
            continue
        parsed = parse_davar_bible_id(bid)
        out.append(
            DavarBibleEntry(
                bible_id=bid,
                iso3=str(row.get("iso3") or row.get("iso") or parsed["iso3"]).lower(),
                partner=str(row.get("partner") or parsed["partner"]),
                scope=str(row.get("scope") or parsed["scope"]),
                title=str(row.get("title") or row.get("tt") or ""),
                vernacular=str(row.get("vernacular") or row.get("tv") or ""),
                download_url=str(row.get("download_url") or ""),
                player_url=str(row.get("player_url") or ""),
            )
        )
    return out


def summarize_davar_catalog(entries: list[DavarBibleEntry]) -> dict[str, Any]:
    """Return aggregate scope, partner, and ISO counts for a Davar catalog."""
    isos = sorted({e.iso3 for e in entries if e.iso3})
    scopes = Counter(e.scope or "UNKNOWN" for e in entries)
    partners = Counter(e.partner or "UNKNOWN" for e in entries)
    return {
        "total_bibles": len(entries),
        "unique_isos": len(isos),
        "scopes": dict(scopes.most_common()),
        "top_partners": partners.most_common(15),
    }


def _guess_book_chapter(filename: str) -> tuple[str | None, int | None]:
    stem = Path(filename).stem
    for m in _BOOK_RE.finditer(stem):
        cand_book = m.group(1).upper()
        cand_ch = int(m.group(2))
        if cand_book in BOOK_RANK:
            return cand_book, cand_ch
    return None, None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def ingest_davar_archive(
    source_path: str | Path,
    out_dir: str | Path,
    bible_id: str | None = None,
) -> dict[str, Any]:
    """Unpack a locally downloaded Davar ``.zip`` (or scan an extracted folder) into
    a deterministic chapter manifest JSONL + summary JSON.
    """
    src = Path(source_path)
    if not src.exists():
        raise FileNotFoundError(f"Davar archive not found: {src}")

    bid = bible_id or src.stem
    parsed = parse_davar_bible_id(bid)
    target_root = Path(out_dir) / bid
    audio_dir = target_root / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    audio_files: list[Path] = []
    if src.is_file() and src.suffix.lower() == ".zip":
        with zipfile.ZipFile(src, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                ext = Path(member.filename).suffix.lower()
                if ext not in AUDIO_EXTENSIONS:
                    continue
                safe_name = Path(member.filename).name
                dest = audio_dir / safe_name
                if not dest.exists():
                    with zf.open(member) as fin, dest.open("wb") as fout:
                        fout.write(fin.read())
                audio_files.append(dest)
    elif src.is_dir():
        for p in sorted(src.rglob("*")):
            if p.is_file() and p.suffix.lower() in AUDIO_EXTENSIONS:
                audio_files.append(p)
    else:
        raise ValueError(f"Unsupported Davar input (expected .zip or directory): {src}")

    audio_files.sort(key=lambda p: p.name)
    records: list[dict[str, Any]] = []
    books_seen: Counter[str] = Counter()
    total_bytes = 0
    for af in audio_files:
        book, chapter = _guess_book_chapter(af.name)
        sz = af.stat().st_size
        total_bytes += sz
        if book:
            books_seen[book] += 1
        records.append(
            {
                "source": "davar",
                "bible_id": bid,
                "iso3": parsed["iso3"],
                "partner": parsed["partner"],
                "scope": parsed["scope"],
                "book": book,
                "chapter": chapter,
                "filename": af.name,
                "audio_path": str(af.resolve()),
                "bytes": sz,
                "sha256": _sha256_file(af),
            }
        )

    manifest_path = target_root / "chapters.jsonl"
    with manifest_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    summary = {
        "source": "davar",
        "bible_id": bid,
        "iso3": parsed["iso3"],
        "partner": parsed["partner"],
        "scope": parsed["scope"],
        "n_audio_files": len(records),
        "n_books_detected": len(books_seen),
        "books": dict(books_seen),
        "total_mb": round(total_bytes / (1024 * 1024), 2),
        "manifest_path": str(manifest_path.resolve()),
    }
    (target_root / "ingest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    return summary


__all__ = [
    "DavarBibleEntry",
    "ingest_davar_archive",
    "load_davar_catalog",
    "parse_davar_bible_id",
    "summarize_davar_catalog",
]
