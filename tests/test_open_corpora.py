"""Unit tests for open-license corpora connectors (Snow Mountain & BibleTTS)."""

from __future__ import annotations

import io
import json
import tarfile
from pathlib import Path

import pytest

from audiofactory.cli import build_parser
from audiofactory.open_corpora import (
    BIBLETTS_LANGUAGES,
    SNOW_MOUNTAIN_LANGUAGES,
    build_snow_mountain_manifest,
    extract_bibletts_archive,
    extract_snow_mountain_book_tar,
    index_bibletts_dir,
    parse_bibletts_vref,
    parse_snow_mountain_all_verses_tar,
    parse_snow_mountain_vref,
    resolve_bibletts_language,
    resolve_snow_mountain_language,
)


def _add_tar_bytes(tf: tarfile.TarFile, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name=name)
    info.size = len(data)
    tf.addfile(info, io.BytesIO(data))


def test_catalog_counts_and_resolution() -> None:
    assert len(SNOW_MOUNTAIN_LANGUAGES) == 15
    assert len(BIBLETTS_LANGUAGES) == 6

    dgo = resolve_snow_mountain_language("dgo")
    assert dgo.slug == "dogri"
    assert dgo.davar_tlf_overlap is True

    bfz = resolve_snow_mountain_language("pahari-mahasui")
    assert bfz.iso3 == "bfz"

    hau = resolve_bibletts_language("hau")
    assert hau.slug == "hausa"
    assert hau.archive_url.endswith("/hausa.tgz")

    with pytest.raises(ValueError):
        resolve_snow_mountain_language("nonexistent")
    with pytest.raises(ValueError):
        resolve_bibletts_language("nonexistent")


def test_vref_parsers() -> None:
    assert parse_snow_mountain_vref("mnt/lfs01/data/cleaned/dogri/LUK/LUK_005_018.wav") == (
        "LUK",
        5,
        18,
        "LUK 5:18",
    )
    assert parse_snow_mountain_vref("bad_file.wav") is None
    assert parse_bibletts_vref("EZR_010_Verse_010.flac") == ("EZR", 10, 10, "EZR 10:10")
    assert parse_bibletts_vref("COL_001_003.flac") == ("COL", 1, 3, "COL 1:3")
    assert parse_bibletts_vref("README.txt") is None


def test_snow_mountain_extraction_and_manifest(tmp_path: Path) -> None:
    # Build synthetic all_verses.tar.gz matching HF layout
    all_tar = tmp_path / "all_verses.tar.gz"
    csv_body = (
        b"Unnamed: 0,path,sentence\n"
        b"0,data/cleaned/dogri/LUK/LUK_001_001.wav,synthetic dogri luke one\n"
        b"1,data/cleaned/dogri/LUK/LUK_001_002.wav,synthetic dogri luke two\n"
    )
    with tarfile.open(all_tar, "w:gz") as tf:
        _add_tar_bytes(tf, "mnt/lfs01/data/speech-to-text/snow-mountain/data/cleaned/dogri/all_verses.csv", csv_body)

    texts = parse_snow_mountain_all_verses_tar(all_tar)
    assert texts == {
        "LUK 1:1": "synthetic dogri luke one",
        "LUK 1:2": "synthetic dogri luke two",
    }

    # Build synthetic book tarball
    luk_tar = tmp_path / "LUK.tar.gz"
    with tarfile.open(luk_tar, "w:gz") as tf:
        _add_tar_bytes(tf, "mnt/lfs01/data/cleaned/dogri/LUK/LUK_001_002.wav", b"RIFF0002")
        _add_tar_bytes(tf, "mnt/lfs01/data/cleaned/dogri/LUK/LUK_001_001.wav", b"RIFF0001")
        _add_tar_bytes(tf, "mnt/lfs01/data/cleaned/dogri/LUK/ignore.txt", b"ignored")

    audio_root = tmp_path / "wav"
    extracted = extract_snow_mountain_book_tar(luk_tar, audio_root / "LUK")
    assert [p.name for p in extracted] == ["LUK_001_001.wav", "LUK_001_002.wav"]

    manifest_path = tmp_path / "manifest.jsonl"
    summary = build_snow_mountain_manifest(
        resolve_snow_mountain_language("dogri"),
        audio_root,
        texts,
        manifest_path=manifest_path,
        compute_sha256=True,
    )
    assert summary["total_verses"] == 2
    assert summary["verses_with_text"] == 2
    assert summary["books"] == ["LUK"]

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert [r["vref"] for r in rows] == ["LUK 1:1", "LUK 1:2"]
    assert rows[0]["text"] == "synthetic dogri luke one"
    assert rows[0]["license"] == "CC-BY-SA-4.0"
    assert len(rows[0]["sha256"]) == 64


def test_snow_mountain_rejects_path_traversal(tmp_path: Path) -> None:
    bad_tar = tmp_path / "bad.tar.gz"
    with tarfile.open(bad_tar, "w:gz") as tf:
        _add_tar_bytes(tf, "../evil/LUK_001_001.wav", b"nope")

    with pytest.raises(ValueError, match="Unsafe tar member path"):
        extract_snow_mountain_book_tar(bad_tar, tmp_path / "out")


def test_bibletts_extract_filter_and_index(tmp_path: Path) -> None:
    archive = tmp_path / "ewe.tgz"
    with tarfile.open(archive, "w:gz") as tf:
        _add_tar_bytes(tf, "ewe/dev/EZR/EZR_010_Verse_010.flac", b"fLaCdev")
        _add_tar_bytes(tf, "ewe/dev/EZR/EZR_010_Verse_010.txt", b"synthetic ewe ezra 10:10\n")
        _add_tar_bytes(tf, "ewe/test/COL/COL_001_Verse_001.flac", b"fLaCtest")
        _add_tar_bytes(tf, "ewe/test/COL/COL_001_Verse_001.txt", b"synthetic ewe col 1:1\n")
        _add_tar_bytes(tf, "ewe/train/GEN/GEN_001_Verse_001.flac", b"fLaCtrain")
        _add_tar_bytes(tf, "ewe/train/GEN/GEN_001_Verse_001.txt", b"synthetic ewe gen 1:1\n")

    out_dir = tmp_path / "ewe_audio"
    n_files = extract_bibletts_archive(archive, out_dir, splits={"dev", "test"})
    assert n_files == 4  # 2 flac + 2 txt; train/GEN excluded

    manifest_path = tmp_path / "ewe_manifest.jsonl"
    summary = index_bibletts_dir(resolve_bibletts_language("ewe"), out_dir, manifest_path=manifest_path)
    assert summary["total_verses"] == 2
    assert summary["verses_with_text"] == 2
    assert summary["splits"] == {"dev": 1, "test": 1}
    assert summary["books"] == ["EZR", "COL"]

    rows = [json.loads(line) for line in manifest_path.read_text(encoding="utf-8").splitlines()]
    assert rows[0]["vref"] == "EZR 10:10"
    assert rows[0]["text"] == "synthetic ewe ezra 10:10"
    assert rows[1]["vref"] == "COL 1:1"
    assert rows[1]["split"] == "test"


def test_cli_parses_open_corpora_commands() -> None:
    parser = build_parser()
    a1 = parser.parse_args(["sm-list", "--davar-overlap-only", "--json"])
    assert a1.command == "sm-list" and a1.davar_overlap_only and a1.as_json

    a2 = parser.parse_args(["sm-download", "dogri", "--books", "LUK,ACT"])
    assert a2.command == "sm-download" and a2.language == "dogri" and a2.books == "LUK,ACT"

    a3 = parser.parse_args(["bibletts-list", "--json"])
    assert a3.command == "bibletts-list" and a3.as_json

    a4 = parser.parse_args(["bibletts-download", "hausa", "--splits", "dev,test"])
    assert a4.command == "bibletts-download" and a4.language == "hausa" and a4.splits == "dev,test"
