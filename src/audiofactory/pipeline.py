"""Download, timestamp hygiene, ffmpeg verse slicing, and JSONL dataset materialization."""

from __future__ import annotations

import hashlib
import json
import shutil
import subprocess
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audiofactory.canon import BOOK_RANK, format_vref
from audiofactory.catalog import DownloadableCatalog
from audiofactory.client import BibleBrainClient
from audiofactory.panels import assign_chapter_splits


@dataclass(frozen=True)
class VerseSpan:
    book: str
    chapter: int
    verse_start: int
    verse_end: int
    vref: str
    start_s: float
    end_s: float
    duration_s: float
    is_header: bool
    anomaly_reasons: tuple[str, ...]

    @property
    def is_anomalous(self) -> bool:
        return len(self.anomaly_reasons) > 0


def probe_audio_duration(audio_path: Path) -> float:
    """Return exact duration in seconds using ffprobe."""
    if not shutil.which("ffprobe"):
        raise RuntimeError("ffprobe is required on PATH to probe audio duration.")
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(audio_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return float(proc.stdout.strip())


def compute_verse_spans(
    book: str,
    chapter: int,
    raw_timestamps: Sequence[dict[str, Any]],
    chapter_duration_s: float,
    *,
    verse_texts: dict[int, str] | None = None,
    min_duration_s: float = 0.35,
    max_duration_s: float = 45.0,
    min_chars_per_sec: float = 1.5,
    max_chars_per_sec: float = 45.0,
) -> list[VerseSpan]:
    """Convert Bible Brain start-only timestamps into validated (start_s, end_s) verse spans."""
    parsed: list[tuple[int, float]] = []
    for row in raw_timestamps:
        try:
            v_num = int(str(row.get("verse_start", "0")).split("-")[0])
            ts = float(row.get("timestamp", 0.0))
        except (TypeError, ValueError):
            continue
        parsed.append((v_num, ts))

    parsed.sort(key=lambda pair: (pair[0], pair[1]))
    spans: list[VerseSpan] = []

    for idx, (v_num, start_s) in enumerate(parsed):
        end_s = parsed[idx + 1][1] if idx + 1 < len(parsed) else chapter_duration_s
        duration_s = round(end_s - start_s, 4)
        is_header = v_num == 0
        reasons: list[str] = []

        if start_s < 0 or end_s > chapter_duration_s + 0.5:
            reasons.append("out_of_bounds")
        if duration_s <= 0:
            reasons.append("non_monotonic_or_zero_duration")
        elif not is_header:
            if duration_s < min_duration_s:
                reasons.append("too_short")
            if duration_s > max_duration_s:
                reasons.append("too_long")

        if not is_header and verse_texts is not None:
            text = (verse_texts.get(v_num) or "").strip()
            if not text:
                reasons.append("missing_text")
            elif duration_s > 0:
                cps = len(text) / duration_s
                if cps < min_chars_per_sec:
                    reasons.append("speaking_rate_too_slow")
                elif cps > max_chars_per_sec:
                    reasons.append("speaking_rate_too_fast")

        vref = f"{book.upper()} {chapter}:0" if is_header else format_vref(book, chapter, v_num)
        spans.append(
            VerseSpan(
                book=book.upper(),
                chapter=chapter,
                verse_start=v_num,
                verse_end=v_num,
                vref=vref,
                start_s=round(start_s, 4),
                end_s=round(min(end_s, chapter_duration_s), 4),
                duration_s=max(0.0, duration_s),
                is_header=is_header,
                anomaly_reasons=tuple(reasons),
            )
        )
    return spans


def slice_audio_clip(
    source_path: Path,
    dest_path: Path,
    *,
    start_s: float,
    end_s: float,
    sample_rate: int = 16000,
    channels: int = 1,
    pad_s: float = 0.05,
    max_end_s: float | None = None,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Slice a single verse clip with ffmpeg into clean PCM WAV/FLAC."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg is required on PATH to slice verse audio.")

    dest_path = dest_path.expanduser().resolve()
    actual_start = max(0.0, start_s - pad_s)
    actual_end = end_s + pad_s
    if max_end_s is not None:
        actual_end = min(max_end_s, actual_end)
    duration = max(0.05, actual_end - actual_start)

    if not (dest_path.is_file() and dest_path.stat().st_size > 0 and not overwrite):
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{actual_start:.4f}",
            "-t",
            f"{duration:.4f}",
            "-i",
            str(source_path),
            "-ac",
            str(channels),
            "-ar",
            str(sample_rate),
            str(dest_path),
        ]
        subprocess.run(cmd, check=True)

    sha = _sha256_file(dest_path)
    return {
        "audio_path": str(dest_path),
        "sample_rate": sample_rate,
        "channels": channels,
        "clipped_start_s": round(actual_start, 4),
        "clipped_end_s": round(actual_end, 4),
        "duration_s": round(duration, 4),
        "bytes": dest_path.stat().st_size,
        "sha256": sha,
    }


def materialize_fileset(
    *,
    client: BibleBrainClient,
    catalog: DownloadableCatalog,
    audio_fileset_id: str,
    data_dir: Path,
    books: Iterable[str] | None = None,
    max_chapters: int | None = None,
    text_fileset_id: str | None = None,
    english_anchor_fileset_id: str | None = None,
    slice_verses: bool = True,
    audio_format: str = "wav",
    sample_rate: int = 16000,
    include_headers: bool = False,
    drop_anomalous: bool = False,
    split_seed: int = 42,
) -> dict[str, Any]:
    """Download chapters, align timestamps + text (+ optional English anchor), slice verses, and emit manifests."""
    rec = catalog.get(audio_fileset_id)
    if rec is None:
        raise ValueError(
            f"Audio fileset {audio_fileset_id!r} not found in downloadable catalog. Run `audiofactory sync-catalog` first."
        )

    resolved_text_fs = text_fileset_id if text_fileset_id is not None else rec.paired_text_fileset_id
    dl_manifest = client.get_download_fileset(audio_fileset_id)
    chapters = list(dl_manifest.get("data", []))

    book_filter = {b.strip().upper() for b in books} if books else None
    if book_filter:
        chapters = [c for c in chapters if str(c.get("book_id", "")).upper() in book_filter]

    chapters.sort(
        key=lambda c: (
            BOOK_RANK.get(str(c.get("book_id", "")).upper(), 999),
            int(c.get("chapter_start") or 0),
        )
    )
    if max_chapters is not None:
        chapters = chapters[:max_chapters]

    # Optionally prepare English anchor chapter map for S2ST parallel alignment
    anchor_chapters_map: dict[tuple[str, int], dict[str, Any]] = {}
    anchor_text_fs: str | None = None
    if english_anchor_fileset_id:
        anchor_rec = catalog.get(english_anchor_fileset_id)
        if anchor_rec:
            anchor_text_fs = anchor_rec.paired_text_fileset_id
        anchor_dl = client.get_download_fileset(english_anchor_fileset_id)
        for ch in anchor_dl.get("data", []):
            key = (str(ch.get("book_id", "")).upper(), int(ch.get("chapter_start") or 0))
            anchor_chapters_map[key] = ch

    raw_dir = data_dir / "raw" / audio_fileset_id
    clips_dir = data_dir / "clips" / audio_fileset_id
    out_dir = data_dir / "datasets" / audio_fileset_id
    out_dir.mkdir(parents=True, exist_ok=True)

    chapter_keys = [
        (str(c["book_id"]).upper(), int(c["chapter_start"])) for c in chapters if c.get("book_id")
    ]
    split_map = assign_chapter_splits(chapter_keys, seed=split_seed)

    all_records: list[dict[str, Any]] = []
    chapter_summaries: list[dict[str, Any]] = []

    for ch in chapters:
        book = str(ch["book_id"]).upper()
        chapter = int(ch["chapter_start"])
        ext = ".opus" if "opus" in rec.codec else ".mp3"
        raw_audio = raw_dir / f"{book}_{chapter:03d}{ext}"
        dl_res = client.download_file(str(ch["path"]), raw_audio)
        exact_dur = probe_audio_duration(dl_res.path)

        # Fetch paired text if available
        verse_texts: dict[int, str] = {}
        if resolved_text_fs:
            try:
                text_rows = client.get_chapter_text(resolved_text_fs, book, chapter)
                for row in text_rows:
                    vs = int(row.get("verse_start") or 0)
                    txt = str(row.get("verse_text") or "").strip()
                    if vs > 0 and txt:
                        verse_texts[vs] = txt
            except (RuntimeError, OSError, ValueError):
                verse_texts = {}

        # Optional English parallel anchor (text + audio clip)
        anchor_texts: dict[int, str] = {}
        anchor_spans_by_vref: dict[str, VerseSpan] = {}
        anchor_raw_path: Path | None = None
        anchor_dur: float | None = None
        if english_anchor_fileset_id and (book, chapter) in anchor_chapters_map:
            a_ch = anchor_chapters_map[(book, chapter)]
            anchor_raw_path = data_dir / "raw" / english_anchor_fileset_id / f"{book}_{chapter:03d}.mp3"
            a_dl = client.download_file(str(a_ch["path"]), anchor_raw_path)
            anchor_dur = probe_audio_duration(a_dl.path)
            if anchor_text_fs:
                try:
                    for row in client.get_chapter_text(anchor_text_fs, book, chapter):
                        vs = int(row.get("verse_start") or 0)
                        txt = str(row.get("verse_text") or "").strip()
                        if vs > 0 and txt:
                            anchor_texts[vs] = txt
                except (RuntimeError, OSError, ValueError):
                    anchor_texts = {}
            try:
                a_ts = client.get_chapter_timestamps(english_anchor_fileset_id, book, chapter)
                for sp in compute_verse_spans(book, chapter, a_ts, anchor_dur, verse_texts=anchor_texts or None):
                    if not sp.is_header and not sp.is_anomalous:
                        anchor_spans_by_vref[sp.vref] = sp
            except (RuntimeError, OSError, ValueError):
                anchor_spans_by_vref = {}

        # Fetch timestamps for target audio
        spans: list[VerseSpan] = []
        if rec.has_timestamps:
            raw_ts = client.get_chapter_timestamps(audio_fileset_id, book, chapter)
            spans = compute_verse_spans(
                book,
                chapter,
                raw_ts,
                exact_dur,
                verse_texts=verse_texts if resolved_text_fs else None,
            )

        split_name = split_map.get((book, chapter), "train")
        kept = 0
        anomalous = 0

        for sp in spans:
            if sp.is_header and not include_headers:
                continue
            if sp.is_anomalous:
                anomalous += 1
                if drop_anomalous:
                    continue

            clip_meta: dict[str, Any] | None = None
            if slice_verses and sp.duration_s > 0.05:
                clip_path = clips_dir / book / f"{book}_{chapter:03d}_{sp.verse_start:03d}.{audio_format}"
                clip_meta = slice_audio_clip(
                    dl_res.path,
                    clip_path,
                    start_s=sp.start_s,
                    end_s=sp.end_s,
                    sample_rate=sample_rate,
                    max_end_s=exact_dur,
                )

            anchor_clip_meta: dict[str, Any] | None = None
            if (
                slice_verses
                and english_anchor_fileset_id
                and anchor_raw_path is not None
                and anchor_dur is not None
                and sp.vref in anchor_spans_by_vref
            ):
                a_sp = anchor_spans_by_vref[sp.vref]
                a_clip_path = (
                    data_dir
                    / "clips"
                    / english_anchor_fileset_id
                    / book
                    / f"{book}_{chapter:03d}_{a_sp.verse_start:03d}.{audio_format}"
                )
                anchor_clip_meta = slice_audio_clip(
                    anchor_raw_path,
                    a_clip_path,
                    start_s=a_sp.start_s,
                    end_s=a_sp.end_s,
                    sample_rate=sample_rate,
                    max_end_s=anchor_dur,
                )

            text = verse_texts.get(sp.verse_start, "")
            cps = round(len(text) / sp.duration_s, 3) if text and sp.duration_s > 0 else None

            record: dict[str, Any] = {
                "id": f"{audio_fileset_id}:{sp.vref.replace(' ', '_')}",
                "split": split_name,
                "iso3": rec.iso3,
                "language": rec.language,
                "bible_id": rec.bible_id,
                "audio_fileset_id": audio_fileset_id,
                "text_fileset_id": resolved_text_fs,
                "is_drama": rec.is_drama,
                "licensor": rec.licensor,
                "book": book,
                "chapter": chapter,
                "verse_start": sp.verse_start,
                "verse_end": sp.verse_end,
                "vref": sp.vref,
                "is_header": sp.is_header,
                "start_s": sp.start_s,
                "end_s": sp.end_s,
                "duration_s": sp.duration_s,
                "text": text,
                "chars_per_sec": cps,
                "is_anomalous": sp.is_anomalous,
                "anomaly_reasons": list(sp.anomaly_reasons),
                "chapter_audio_path": str(dl_res.path),
                "chapter_audio_sha256": dl_res.sha256,
                "audio_path": clip_meta["audio_path"] if clip_meta else None,
                "audio_sha256": clip_meta["sha256"] if clip_meta else None,
                "sample_rate": clip_meta["sample_rate"] if clip_meta else None,
            }
            if english_anchor_fileset_id:
                record["english_anchor_fileset_id"] = english_anchor_fileset_id
                record["english_text"] = anchor_texts.get(sp.verse_start, "")
                record["english_audio_path"] = anchor_clip_meta["audio_path"] if anchor_clip_meta else None
                record["english_duration_s"] = (
                    anchor_spans_by_vref[sp.vref].duration_s if sp.vref in anchor_spans_by_vref else None
                )

            all_records.append(record)
            kept += 1

        chapter_summaries.append(
            {
                "book": book,
                "chapter": chapter,
                "split": split_name,
                "duration_s": round(exact_dur, 3),
                "bytes": dl_res.bytes_written,
                "sha256": dl_res.sha256,
                "cached": dl_res.cached,
                "verses_emitted": kept,
                "verses_anomalous": anomalous,
            }
        )

    # Write universal JSONL splits (no secrets, no signed URLs)
    by_split: dict[str, list[dict[str, Any]]] = {"train": [], "dev": [], "test": []}
    for row in all_records:
        by_split.setdefault(row["split"], []).append(row)

    _write_jsonl(out_dir / "all_verses.jsonl", all_records)
    for split_name, split_rows in by_split.items():
        _write_jsonl(out_dir / f"{split_name}.jsonl", split_rows)

    manifest = {
        "schema_version": 1,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "audio_fileset_id": audio_fileset_id,
        "text_fileset_id": resolved_text_fs,
        "english_anchor_fileset_id": english_anchor_fileset_id,
        "iso3": rec.iso3,
        "language": rec.language,
        "bible_id": rec.bible_id,
        "is_drama": rec.is_drama,
        "licensor": rec.licensor,
        "codec": rec.codec,
        "has_timestamps": rec.has_timestamps,
        "split_seed": split_seed,
        "chapters_materialized": len(chapter_summaries),
        "verses_total": len(all_records),
        "verses_clean": sum(1 for r in all_records if not r["is_anomalous"]),
        "verses_anomalous": sum(1 for r in all_records if r["is_anomalous"]),
        "total_audio_duration_s": round(sum(c["duration_s"] for c in chapter_summaries), 2),
        "split_counts": {k: len(v) for k, v in by_split.items()},
        "dataset_dir": str(out_dir),
        "chapters": chapter_summaries,
    }
    (out_dir / "dataset_manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8"
    )
    return manifest


def _write_jsonl(path: Path, rows: Sequence[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(1024 * 256)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()
