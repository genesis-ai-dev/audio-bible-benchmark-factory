"""Protestant canon book order and vref utilities (compatible with eBible vref.txt)."""

from __future__ import annotations

import re

OT_BOOKS_ORDER: tuple[str, ...] = (
    "GEN", "EXO", "LEV", "NUM", "DEU", "JOS", "JDG", "RUT", "1SA", "2SA",
    "1KI", "2KI", "1CH", "2CH", "EZR", "NEH", "EST", "JOB", "PSA", "PRO",
    "ECC", "SNG", "ISA", "JER", "LAM", "EZK", "DAN", "HOS", "JOL", "AMO",
    "OBA", "JON", "MIC", "NAM", "HAB", "ZEP", "HAG", "ZEC", "MAL",
)

NT_BOOKS_ORDER: tuple[str, ...] = (
    "MAT", "MRK", "LUK", "JHN", "ACT", "ROM", "1CO", "2CO", "GAL", "EPH",
    "PHP", "COL", "1TH", "2TH", "1TI", "2TI", "TIT", "PHM", "HEB", "JAS",
    "1PE", "2PE", "1JN", "2JN", "3JN", "JUD", "REV",
)

ALL_BOOKS_ORDER: tuple[str, ...] = OT_BOOKS_ORDER + NT_BOOKS_ORDER
OT_BOOKS = frozenset(OT_BOOKS_ORDER)
NT_BOOKS = frozenset(NT_BOOKS_ORDER)
BOOK_RANK: dict[str, int] = {code: idx for idx, code in enumerate(ALL_BOOKS_ORDER)}

_VREF_RE = re.compile(r"^(?P<book>[1-3]?[A-Z]{2,3})\s+(?P<chapter>\d+):(?P<verse>\d+(?:-\d+)?)$")


def format_vref(book: str, chapter: int, verse_start: int, verse_end: int | None = None) -> str:
    book_u = book.strip().upper()
    if verse_end is not None and verse_end != verse_start:
        return f"{book_u} {chapter}:{verse_start}-{verse_end}"
    return f"{book_u} {chapter}:{verse_start}"


def parse_vref(vref: str) -> tuple[str, int, int, int]:
    """Parse 'MRK 1:1' or 'MRK 1:1-2' into (book, chapter, verse_start, verse_end)."""
    m = _VREF_RE.match(vref.strip().upper())
    if not m:
        raise ValueError(f"Invalid vref: {vref!r}")
    book = m.group("book")
    chapter = int(m.group("chapter"))
    v_raw = m.group("verse")
    if "-" in v_raw:
        vs, ve = v_raw.split("-", 1)
        return book, chapter, int(vs), int(ve)
    v_int = int(v_raw)
    return book, chapter, v_int, v_int


def parse_fileset_id(fileset_id: str) -> dict[str, object]:
    """Decode structured conventions in Bible Brain fileset IDs (e.g. ABIWBTN1DA, AAAMLTN2DA-opus16)."""
    raw = fileset_id.strip()
    codec = "mp3"
    base = raw
    if "-" in raw:
        base, suffix = raw.split("-", 1)
        codec = suffix.lower()

    iso3 = base[:3].lower() if len(base) >= 3 else ""
    bible_id = base[:6].upper() if len(base) >= 6 else base.upper()
    rest = base[6:].upper() if len(base) > 6 else ""

    testament = "unknown"
    is_drama: bool | None = None
    if rest:
        t_code = rest[0]
        testament = {
            "N": "NT",
            "O": "OT",
            "C": "Complete",
            "P": "Portion",
            "S": "Story",
        }.get(t_code, "unknown")
        if len(rest) >= 2 and rest[1] in ("1", "2"):
            is_drama = rest[1] == "2"

    return {
        "fileset_id": raw,
        "base_fileset_id": base,
        "iso3": iso3,
        "bible_id": bible_id,
        "testament": testament,
        "is_drama": is_drama,
        "codec": codec,
    }
