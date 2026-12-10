"""Open-license Audio Bible corpora connectors (zero API key required).

Integrates two clean, single-speaker, studio-recorded ``CC BY-SA 4.0`` corpora:

1. **Snow Mountain** (``bridgeconn/snow-mountain`` on Hugging Face, Bridge Connectivity
   Solutions, Raju et al. 2022) — 15 Indian languages (10 North-Indian Himachal Pahari /
   Indo-Aryan New Testaments, Hindi OT, and 4 full 66-book Dravidian Bibles) pre-segmented
   into verse-level studio WAV clips with aligned Devanagari/Indic transcripts.
2. **BibleTTS** (OpenSLR SLR129, Meyer et al. 2022, Masakhane) — 6 Sub-Saharan African
   languages (Akuapem Twi, Asante Twi, Ewe, Hausa, Lingala, Yoruba) in 48 kHz 24-bit studio
   FLAC with verse-level transcripts and strict book-level ``train`` / ``dev`` (``EZR``) /
   ``test`` (``COL``) splits.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import tarfile
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from audiofactory.canon import BOOK_RANK

SNOW_MOUNTAIN_HF_BASE = "https://huggingface.co/datasets/bridgeconn/snow-mountain/resolve/main"
SNOW_MOUNTAIN_HF_API = "https://huggingface.co/api/datasets/bridgeconn/snow-mountain/tree/main"
BIBLETTS_OPENSLR_BASE = "https://openslr.trmal.net/resources/129"

_SM_WAV_RE = re.compile(r"^([A-Z0-9]{3})_(\d{1,3})_(\d{1,3})\.(?:wav|mp3|flac)$", re.IGNORECASE)
_BTTS_FLAC_RE = re.compile(
    r"^([A-Z0-9]{3})_(\d{1,3})_(?:Verse_)?(\d{1,3})\.(?:flac|wav|txt)$",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class SnowMountainLanguage:
    slug: str
    iso3: str
    name: str
    script: str
    scope: str
    n_books: int
    size_gb: float
    davar_tlf_overlap: bool = False
    license: str = "CC-BY-SA-4.0"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class BibleTTSLanguage:
    slug: str
    iso3: str
    name: str
    archive_filename: str
    datacommons_id: str
    sample_rate: int = 48000
    license: str = "CC-BY-SA-4.0"

    @property
    def archive_url(self) -> str:
        return f"{BIBLETTS_OPENSLR_BASE}/{self.archive_filename}"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["archive_url"] = self.archive_url
        return d


SNOW_MOUNTAIN_LANGUAGES: dict[str, SnowMountainLanguage] = {
    lang.slug: lang
    for lang in [
        SnowMountainLanguage("bhadrawahi", "bhd", "Bhadrawahi", "Deva", "NT", 27, 5.08, False),
        SnowMountainLanguage("bilaspuri", "kfs", "Bilaspuri", "Deva", "NT", 27, 5.72, True),
        SnowMountainLanguage("dogri", "dgo", "Dogri", "Deva", "NT", 27, 4.84, True),
        SnowMountainLanguage("gaddi", "gbk", "Gaddi", "Deva", "NT", 27, 4.83, True),
        SnowMountainLanguage("haryanvi", "bgc", "Haryanvi", "Deva", "NT", 27, 6.49, False),
        SnowMountainLanguage("hindi", "hin", "Hindi", "Deva", "OT", 39, 16.44, False),
        SnowMountainLanguage("kangri", "xnr", "Kangri", "Deva", "NT", 27, 4.79, False),
        SnowMountainLanguage("kannada", "kan", "Kannada", "Knda", "FB", 66, 22.39, False),
        SnowMountainLanguage("kulvi", "kfx", "Kulvi (Kullu Pahari)", "Deva", "NT", 27, 5.69, True),
        SnowMountainLanguage("kulvi_outer_seraji", "kfx", "Kulvi Outer Seraji", "Deva", "NT", 27, 5.20, True),
        SnowMountainLanguage("malayalam", "mal", "Malayalam", "Mlym", "FB", 66, 20.53, False),
        SnowMountainLanguage("mandeali", "mjl", "Mandeali", "Deva", "NT", 27, 5.75, False),
        SnowMountainLanguage("pahari_mahasui", "bfz", "Pahari Mahasui", "Deva", "NT", 27, 4.82, True),
        SnowMountainLanguage("tamil", "tam", "Tamil", "Taml", "FB", 66, 22.59, False),
        SnowMountainLanguage("telugu", "tel", "Telugu", "Telu", "FB", 66, 22.89, False),
    ]
}

BIBLETTS_LANGUAGES: dict[str, BibleTTSLanguage] = {
    lang.slug: lang
    for lang in [
        BibleTTSLanguage("akuapem-twi", "twi", "Akuapem Twi", "akuapem-twi.tgz", "masakhane/akuapem-twi-bibletts"),
        BibleTTSLanguage("asante-twi", "twi", "Asante Twi", "asante-twi.tgz", "masakhane/asante-twi-bibletts"),
        BibleTTSLanguage("ewe", "ewe", "Ewe", "ewe.tgz", "masakhane/ewe-bibletts"),
        BibleTTSLanguage("hausa", "hau", "Hausa", "hausa.tgz", "masakhane/hausa-bibletts"),
        BibleTTSLanguage("lingala", "lin", "Lingala", "lingala.tgz", "masakhane/lingala-bibletts"),
        BibleTTSLanguage("yoruba", "yor", "Yoruba", "yoruba.tgz", "masakhane/yoruba-bibletts"),
    ]
}


def resolve_snow_mountain_language(query: str) -> SnowMountainLanguage:
    """Resolve a Snow Mountain language by slug or ISO 639-3 code."""
    key = query.strip().lower().replace("-", "_")
    if key in SNOW_MOUNTAIN_LANGUAGES:
        return SNOW_MOUNTAIN_LANGUAGES[key]
    for lang in SNOW_MOUNTAIN_LANGUAGES.values():
        if lang.iso3 == key:
            return lang
    valid = ", ".join(sorted(SNOW_MOUNTAIN_LANGUAGES))
    raise ValueError(f"Unknown Snow Mountain language {query!r}. Valid slugs: {valid}")


def resolve_bibletts_language(query: str) -> BibleTTSLanguage:
    """Resolve a BibleTTS (OpenSLR 129) language by slug or ISO 639-3 code."""
    key = query.strip().lower().replace("_", "-")
    if key in BIBLETTS_LANGUAGES:
        return BIBLETTS_LANGUAGES[key]
    for lang in BIBLETTS_LANGUAGES.values():
        if lang.iso3 == key:
            return lang
    valid = ", ".join(sorted(BIBLETTS_LANGUAGES))
    raise ValueError(f"Unknown BibleTTS language {query!r}. Valid slugs: {valid}")


def parse_snow_mountain_vref(filename: str) -> tuple[str, int, int, str] | None:
    """Parse ``LUK_005_018.wav`` -> ``('LUK', 5, 18, 'LUK 5:18')``."""
    m = _SM_WAV_RE.match(Path(filename).name)
    if not m:
        return None
    book = m.group(1).upper()
    if book not in BOOK_RANK:
        return None
    ch, vs = int(m.group(2)), int(m.group(3))
    return book, ch, vs, f"{book} {ch}:{vs}"


def parse_bibletts_vref(filename: str) -> tuple[str, int, int, str] | None:
    """Parse ``EZR_010_Verse_010.flac`` (or ``EZR_010_010.flac``) -> ``('EZR', 10, 10, 'EZR 10:10')``."""
    m = _BTTS_FLAC_RE.match(Path(filename).name)
    if not m:
        return None
    book = m.group(1).upper()
    if book not in BOOK_RANK:
        return None
    ch, vs = int(m.group(2)), int(m.group(3))
    return book, ch, vs, f"{book} {ch}:{vs}"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _download_file(url: str, dest: Path, *, overwrite: bool = False, timeout: int = 120) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0 and not overwrite:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(url, headers={"User-Agent": "audio-bible-benchmark-factory/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)
    return dest


def _safe_member_name(name: str) -> str:
    """Return a clean basename if safe, rejecting traversal attempts."""
    p = Path(name)
    if ".." in p.parts:
        raise ValueError(f"Unsafe tar member path: {name!r}")
    return p.name


def list_snow_mountain_books(lang_slug: str) -> list[str]:
    """Query the Hugging Face dataset tree API for available book tarballs of a language."""
    lang = resolve_snow_mountain_language(lang_slug)
    url = f"{SNOW_MOUNTAIN_HF_API}/data/cleaned/{lang.slug}"
    req = urllib.request.Request(url, headers={"User-Agent": "audio-bible-benchmark-factory/1.0"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        items = json.loads(resp.read().decode("utf-8"))
    books: list[str] = []
    for item in items:
        fname = Path(str(item.get("path", ""))).name
        if fname.endswith(".tar.gz") and fname not in ("all_verses.tar.gz", "short_verses.tar.gz"):
            book = fname[:-7].upper()
            if book in BOOK_RANK:
                books.append(book)
    return sorted(books, key=lambda b: BOOK_RANK.get(b, 999))


def parse_snow_mountain_all_verses_tar(tar_path: str | Path) -> dict[str, str]:
    """Extract ``all_verses.csv`` from ``all_verses.tar.gz`` into ``{vref: sentence}``."""
    vref_to_text: dict[str, str] = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile() or not member.name.endswith(".csv"):
                continue
            _safe_member_name(member.name)
            fh = tf.extractfile(member)
            if fh is None:
                continue
            text_stream = io.TextIOWrapper(fh, encoding="utf-8", errors="replace", newline="")
            reader = csv.DictReader(text_stream)
            for row in reader:
                rel_path = (row.get("path") or "").strip()
                sentence = (row.get("sentence") or "").strip()
                parsed = parse_snow_mountain_vref(rel_path)
                if parsed and sentence:
                    vref_to_text[parsed[3]] = sentence
    return vref_to_text


def extract_snow_mountain_book_tar(
    tar_path: str | Path,
    dest_book_dir: str | Path,
) -> list[Path]:
    """Safely extract verse WAV files from a Snow Mountain book tarball into ``dest_book_dir``."""
    out_dir = Path(dest_book_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    extracted: list[Path] = []
    with tarfile.open(tar_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            fname = _safe_member_name(member.name)
            if parse_snow_mountain_vref(fname) is None:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            target = out_dir / fname
            target.write_bytes(fh.read())
            extracted.append(target)
    return sorted(extracted)


def build_snow_mountain_manifest(
    lang: SnowMountainLanguage,
    audio_root: str | Path,
    vref_to_text: dict[str, str],
    *,
    manifest_path: str | Path,
    compute_sha256: bool = False,
) -> dict[str, Any]:
    """Scan extracted Snow Mountain WAV files, join with verse text, and write JSONL manifest."""
    root = Path(audio_root)
    records: list[dict[str, Any]] = []
    for wav_path in sorted(root.rglob("*.wav")):
        parsed = parse_snow_mountain_vref(wav_path.name)
        if not parsed:
            continue
        book, ch, vs, vref = parsed
        rec: dict[str, Any] = {
            "vref": vref,
            "book": book,
            "chapter": ch,
            "verse": vs,
            "text": vref_to_text.get(vref, ""),
            "audio_path": str(wav_path.resolve()),
            "bytes": wav_path.stat().st_size,
            "language": lang.slug,
            "iso3": lang.iso3,
            "script": lang.script,
            "source": "bridgeconn/snow-mountain",
            "license": lang.license,
        }
        if compute_sha256:
            rec["sha256"] = _sha256_file(wav_path)
        records.append(rec)

    records.sort(key=lambda r: (BOOK_RANK.get(r["book"], 999), r["chapter"], r["verse"]))
    out_path = Path(manifest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    books = sorted({r["book"] for r in records}, key=lambda b: BOOK_RANK.get(b, 999))
    with_text = sum(1 for r in records if r["text"])
    return {
        "source": "bridgeconn/snow-mountain",
        "language": lang.slug,
        "iso3": lang.iso3,
        "name": lang.name,
        "license": lang.license,
        "davar_tlf_overlap": lang.davar_tlf_overlap,
        "books": books,
        "total_verses": len(records),
        "verses_with_text": with_text,
        "audio_root": str(root.resolve()),
        "manifest": str(out_path.resolve()),
    }


def download_snow_mountain(
    lang_query: str,
    *,
    dest_root: str | Path,
    books: list[str] | None = None,
    overwrite: bool = False,
    keep_archives: bool = False,
) -> dict[str, Any]:
    """Download selected Snow Mountain books + ``all_verses.tar.gz`` and emit verse JSONL."""
    lang = resolve_snow_mountain_language(lang_query)
    lang_root = Path(dest_root) / lang.slug
    archives_dir = lang_root / "_archives"
    audio_dir = lang_root / "wav"
    archives_dir.mkdir(parents=True, exist_ok=True)
    audio_dir.mkdir(parents=True, exist_ok=True)

    # 1. Fetch all_verses.tar.gz (~500 KB) for authoritative Devanagari/Indic transcripts
    all_verses_url = f"{SNOW_MOUNTAIN_HF_BASE}/data/cleaned/{lang.slug}/all_verses.tar.gz"
    all_verses_tar = _download_file(all_verses_url, archives_dir / "all_verses.tar.gz", overwrite=overwrite)
    vref_to_text = parse_snow_mountain_all_verses_tar(all_verses_tar)

    # 2. Resolve requested books (or discover all available books on HF)
    target_books = [b.strip().upper() for b in books if b.strip()] if books else list_snow_mountain_books(lang.slug)
    for book in target_books:
        book_url = f"{SNOW_MOUNTAIN_HF_BASE}/data/cleaned/{lang.slug}/{book}.tar.gz"
        tar_dest = archives_dir / f"{book}.tar.gz"
        _download_file(book_url, tar_dest, overwrite=overwrite)
        extract_snow_mountain_book_tar(tar_dest, audio_dir / book)
        if not keep_archives and tar_dest.exists():
            tar_dest.unlink()

    return build_snow_mountain_manifest(
        lang,
        audio_dir,
        vref_to_text,
        manifest_path=lang_root / "manifest.jsonl",
    )


def extract_bibletts_archive(
    archive_path: str | Path,
    dest_dir: str | Path,
    *,
    splits: set[str] | None = None,
    books: set[str] | None = None,
) -> int:
    """Safely extract selected splits/books from an OpenSLR 129 BibleTTS ``.tgz`` archive."""
    out_root = Path(dest_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    extracted = 0
    with tarfile.open(archive_path, "r:gz") as tf:
        for member in tf.getmembers():
            if not member.isfile():
                continue
            parts = Path(member.name).parts
            if ".." in parts:
                raise ValueError(f"Unsafe tar member path: {member.name!r}")
            # Expected layout: <lang>/<split>/<BOOK>/<BOOK>_<CH>_Verse_<VS>.{flac,txt}
            if len(parts) < 4:
                continue
            split_name = parts[-3].lower()
            book_name = parts[-2].upper()
            fname = parts[-1]
            if splits and split_name not in splits:
                continue
            if books and book_name not in books:
                continue
            if Path(fname).suffix.lower() not in {".flac", ".wav", ".txt"}:
                continue
            fh = tf.extractfile(member)
            if fh is None:
                continue
            target = out_root / split_name / book_name / fname
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(fh.read())
            extracted += 1
    return extracted


def index_bibletts_dir(
    lang: BibleTTSLanguage,
    root_dir: str | Path,
    *,
    manifest_path: str | Path,
) -> dict[str, Any]:
    """Scan an extracted BibleTTS directory and emit a standardized verse JSONL manifest."""
    root = Path(root_dir)
    records: list[dict[str, Any]] = []
    for audio_path in sorted(list(root.rglob("*.flac")) + list(root.rglob("*.wav"))):
        parsed = parse_bibletts_vref(audio_path.name)
        if not parsed:
            continue
        book, ch, vs, vref = parsed
        txt_path = audio_path.with_suffix(".txt")
        text = txt_path.read_text(encoding="utf-8", errors="replace").strip() if txt_path.exists() else ""
        # Infer split from parent hierarchy (<root>/<split>/<BOOK>/<file>)
        rel_parts = audio_path.relative_to(root).parts
        split = rel_parts[0].lower() if len(rel_parts) >= 3 and rel_parts[0].lower() in {"train", "dev", "test"} else "unknown"
        records.append(
            {
                "vref": vref,
                "book": book,
                "chapter": ch,
                "verse": vs,
                "split": split,
                "text": text,
                "audio_path": str(audio_path.resolve()),
                "bytes": audio_path.stat().st_size,
                "language": lang.slug,
                "iso3": lang.iso3,
                "sample_rate": lang.sample_rate,
                "source": "openslr-129-bibletts",
                "license": lang.license,
            }
        )

    records.sort(key=lambda r: (r["split"], BOOK_RANK.get(r["book"], 999), r["chapter"], r["verse"]))
    out_path = Path(manifest_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    splits_count: dict[str, int] = {}
    for r in records:
        splits_count[r["split"]] = splits_count.get(r["split"], 0) + 1
    books = sorted({r["book"] for r in records}, key=lambda b: BOOK_RANK.get(b, 999))
    return {
        "source": "openslr-129-bibletts",
        "language": lang.slug,
        "iso3": lang.iso3,
        "name": lang.name,
        "license": lang.license,
        "sample_rate": lang.sample_rate,
        "splits": splits_count,
        "books": books,
        "total_verses": len(records),
        "verses_with_text": sum(1 for r in records if r["text"]),
        "audio_root": str(root.resolve()),
        "manifest": str(out_path.resolve()),
    }


def download_bibletts(
    lang_query: str,
    *,
    dest_root: str | Path,
    splits: list[str] | None = None,
    books: list[str] | None = None,
    overwrite: bool = False,
    keep_archive: bool = True,
) -> dict[str, Any]:
    """Download an OpenSLR 129 BibleTTS archive, extract selected splits/books, and emit JSONL."""
    lang = resolve_bibletts_language(lang_query)
    lang_root = Path(dest_root) / lang.slug
    archive_path = lang_root / "_archives" / lang.archive_filename
    extract_root = lang_root / "audio"

    _download_file(lang.archive_url, archive_path, overwrite=overwrite, timeout=600)
    split_set = {s.strip().lower() for s in splits if s.strip()} if splits else None
    book_set = {b.strip().upper() for b in books if b.strip()} if books else None
    extract_bibletts_archive(archive_path, extract_root, splits=split_set, books=book_set)
    if not keep_archive and archive_path.exists():
        archive_path.unlink()

    return index_bibletts_dir(lang, extract_root, manifest_path=lang_root / "manifest.jsonl")
