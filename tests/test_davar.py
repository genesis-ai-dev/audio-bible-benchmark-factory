"""Unit tests for Davar Audio Bibles catalog parsing and local archive ingestion."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

from audiofactory.davar import (
    ingest_davar_archive,
    load_davar_catalog,
    parse_davar_bible_id,
    summarize_davar_catalog,
)


def test_parse_davar_bible_id() -> None:
    p = parse_davar_bible_id("ASMBCS_DAVR_FB_N")
    assert p["iso3"] == "asm"
    assert p["partner"] == "BCS"
    assert p["scope"] == "FB"
    assert p["voice_code"] == "N"

    p2 = parse_davar_bible_id("KFXTLF03314_DAVR_NT_N")
    assert p2["iso3"] == "kfx"
    assert p2["partner"] == "TLF03314"
    assert p2["scope"] == "NT"


def test_load_catalog_and_ingest_zip(tmp_path: Path) -> None:
    cat_file = tmp_path / "seed.json"
    cat_file.write_text(
        json.dumps(
            {
                "entries": [
                    {"id": "ASMBCS_DAVR_FB_N", "title": "Assamese IRV"},
                    {"id": "DHITLF_DAVR_NT_N", "title": "Dhimal NT"},
                    {"id": "BIFITA_DAVR_NP_N", "title": "Biafada Luke"},
                ]
            }
        ),
        encoding="utf-8",
    )
    entries = load_davar_catalog(cat_file)
    assert len(entries) == 3
    summary = summarize_davar_catalog(entries)
    assert summary["unique_isos"] == 3
    assert summary["scopes"]["FB"] == 1

    # Build a synthetic Davar zip with 2 chapter audio files
    zp = tmp_path / "DHITLF_DAVR_NT_N.zip"
    with zipfile.ZipFile(zp, "w") as zf:
        zf.writestr("42_LUK_001.mp3", b"ID3fake-luke-1")
        zf.writestr("41_MRK_002.mp3", b"ID3fake-mark-2")
        zf.writestr("README.txt", b"ignore non-audio")

    out_dir = tmp_path / "ingested"
    res = ingest_davar_archive(zp, out_dir=out_dir)
    assert res["iso3"] == "dhi"
    assert res["n_audio_files"] == 2
    assert res["books"] == {"LUK": 1, "MRK": 1}
    manifest_lines = Path(res["manifest_path"]).read_text(encoding="utf-8").strip().splitlines()
    assert len(manifest_lines) == 2
    rec0 = json.loads(manifest_lines[0])
    assert rec0["book"] == "MRK" or rec0["book"] == "LUK"
    assert len(rec0["sha256"]) == 64
