"""Outcome-independent multilingual audio panel selection and leak-proof chapter splits."""

from __future__ import annotations

import hashlib
import json
import random
from collections import defaultdict
from collections.abc import Iterable, Sequence
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from audiofactory.catalog import DownloadableCatalog, FilesetRecord


@dataclass(frozen=True)
class PanelEntry:
    iso3: str
    language: str
    bible_id: str
    audio_fileset_id: str
    text_fileset_id: str | None
    paired_text_match: str | None
    testament: str
    is_drama: bool | None
    codec: str
    has_timestamps: bool
    licensor: str


def select_language_panel(
    catalog: DownloadableCatalog,
    *,
    name: str,
    n_languages: int = 12,
    seed: int = 20261130,
    testament: str = "NT",
    is_drama: bool | None = False,
    require_timestamps: bool = True,
    require_same_bible_text: bool = True,
    exclude_iso3: Iterable[str] = ("eng",),
    licensor_contains: str | None = None,
    english_anchor_fileset: str = "ENGESVN1DA",
) -> dict[str, Any]:
    """Deterministically select one fileset per ISO-639-3 language, outcome-independently."""
    candidates = catalog.query(
        media_types=("audio", "audio_drama"),
        codec="mp3",
        has_timestamps=True if require_timestamps else None,
        same_bible_text_only=require_same_bible_text,
        is_drama=is_drama,
        testament=testament,
        licensor_contains=licensor_contains,
        limit=None,
    )
    excluded = {c.lower() for c in exclude_iso3}
    by_iso: dict[str, list[FilesetRecord]] = defaultdict(list)
    for rec in candidates:
        if rec.iso3 in excluded:
            continue
        by_iso[rec.iso3].append(rec)

    isos = sorted(by_iso.keys())
    rng = random.Random(seed)
    rng.shuffle(isos)
    chosen_isos = sorted(isos[:n_languages])

    entries: list[dict[str, Any]] = []
    for iso in chosen_isos:
        # Deterministic pick within language (sorted by fileset_id)
        rec = min(by_iso[iso], key=lambda r: r.fileset_id)
        entries.append(
            asdict(
                PanelEntry(
                    iso3=rec.iso3,
                    language=rec.language,
                    bible_id=rec.bible_id,
                    audio_fileset_id=rec.fileset_id,
                    text_fileset_id=rec.paired_text_fileset_id,
                    paired_text_match=rec.paired_text_match,
                    testament=rec.testament,
                    is_drama=rec.is_drama,
                    codec=rec.codec,
                    has_timestamps=rec.has_timestamps,
                    licensor=rec.licensor,
                )
            )
        )

    anchor_rec = catalog.get(english_anchor_fileset)
    anchor_info = (
        {
            "audio_fileset_id": anchor_rec.fileset_id,
            "text_fileset_id": anchor_rec.paired_text_fileset_id,
            "has_timestamps": anchor_rec.has_timestamps,
            "licensor": anchor_rec.licensor,
        }
        if anchor_rec
        else {"audio_fileset_id": english_anchor_fileset}
    )

    payload: dict[str, Any] = {
        "schema_version": 1,
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "selection_criteria": {
            "n_languages_requested": n_languages,
            "n_languages_selected": len(entries),
            "eligible_iso3_pool_size": len(by_iso),
            "seed": seed,
            "testament": testament,
            "is_drama": is_drama,
            "require_timestamps": require_timestamps,
            "require_same_bible_text": require_same_bible_text,
            "exclude_iso3": sorted(excluded),
            "licensor_contains": licensor_contains,
        },
        "english_anchor": anchor_info,
        "languages": entries,
    }
    digest = hashlib.sha256(
        json.dumps(payload["languages"], sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    payload["panel_sha256"] = digest
    return payload


def select_drama_contrast_panel(
    catalog: DownloadableCatalog,
    *,
    name: str = "audio-drama-contrast-v1",
    n_languages: int = 8,
    seed: int = 20261130,
    testament: str = "NT",
) -> dict[str, Any]:
    """Select Bibles that have BOTH non-drama (*1DA) and drama (*2DA) downloadable MP3s."""
    non_drama = catalog.query(
        media_types=("audio",),
        codec="mp3",
        is_drama=False,
        testament=testament,
        limit=None,
    )
    drama = catalog.query(
        media_types=("audio_drama",),
        codec="mp3",
        is_drama=True,
        testament=testament,
        limit=None,
    )
    drama_by_bible = {r.bible_id: r for r in drama}
    paired_by_iso: dict[str, tuple[FilesetRecord, FilesetRecord]] = {}
    for nd in non_drama:
        if nd.bible_id in drama_by_bible and nd.iso3 not in paired_by_iso:
            paired_by_iso[nd.iso3] = (nd, drama_by_bible[nd.bible_id])

    isos = sorted(paired_by_iso.keys())
    rng = random.Random(seed)
    rng.shuffle(isos)
    chosen = sorted(isos[:n_languages])

    pairs = []
    for iso in chosen:
        nd, dr = paired_by_iso[iso]
        pairs.append(
            {
                "iso3": iso,
                "language": nd.language,
                "bible_id": nd.bible_id,
                "non_drama_fileset_id": nd.fileset_id,
                "non_drama_has_timestamps": nd.has_timestamps,
                "drama_fileset_id": dr.fileset_id,
                "drama_has_timestamps": dr.has_timestamps,
                "text_fileset_id": nd.paired_text_fileset_id or dr.paired_text_fileset_id,
                "licensor": nd.licensor,
            }
        )

    payload = {
        "schema_version": 1,
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "eligible_paired_iso3": len(paired_by_iso),
        "seed": seed,
        "pairs": pairs,
    }
    payload["panel_sha256"] = hashlib.sha256(
        json.dumps(pairs, sort_keys=True, ensure_ascii=False).encode("utf-8")
    ).hexdigest()
    return payload


def save_panel(panel: dict[str, Any], out_dir: str | Path) -> Path:
    dest_dir = Path(out_dir).expanduser().resolve()
    dest_dir.mkdir(parents=True, exist_ok=True)
    panel_path = dest_dir / "panel.json"
    panel_path.write_text(json.dumps(panel, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return panel_path


def assign_chapter_splits(
    chapter_keys: Sequence[tuple[str, int]],
    *,
    seed: int = 42,
    train_frac: float = 0.8,
    dev_frac: float = 0.1,
) -> dict[tuple[str, int], str]:
    """Zero-leakage chapter-level split assignment.

    Every verse in a (book, chapter) receives the exact same split so acoustic room tone,
    narrator cadence, and narrative continuity never leak across train/dev/test.
    """
    unique = sorted(set(chapter_keys))
    if not unique:
        return {}
    if len(unique) == 1:
        return {unique[0]: "test"}
    if len(unique) == 2:
        return {unique[0]: "train", unique[1]: "test"}

    rng = random.Random(seed)
    shuffled = list(unique)
    rng.shuffle(shuffled)

    n = len(shuffled)
    n_train = max(1, round(n * train_frac))
    n_dev = max(1, round(n * dev_frac)) if n >= 3 else 0
    if n_train + n_dev >= n:
        n_train = max(1, n - 2)
        n_dev = 1

    mapping: dict[tuple[str, int], str] = {}
    for idx, key in enumerate(shuffled):
        if idx < n_train:
            mapping[key] = "train"
        elif idx < n_train + n_dev:
            mapping[key] = "dev"
        else:
            mapping[key] = "test"
    return mapping
