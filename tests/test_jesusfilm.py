"""Unit tests for the Jesus Film Project public GraphQL & VTT connector."""

from __future__ import annotations

from audiofactory.cli import build_parser
from audiofactory.jesusfilm import (
    FEATURED_VIDEOS,
    format_bible_citations,
    parse_vtt_cues,
    select_best_download_url,
)


def test_parse_vtt_cues_webvtt_and_srt() -> None:
    sample_vtt = """WEBVTT

00:22.600 --> 00:29.430
<i>First cue line one</i>
line two.

01:02:03.500 --> 01:02:08.000
Second cue with hours.

1
00:00:01,000 --> 00:00:03,250
SRT style comma timestamps.
"""
    cues = parse_vtt_cues(sample_vtt)
    assert len(cues) == 3
    assert cues[0].start_s == 22.6
    assert cues[0].end_s == 29.43
    assert cues[0].text == "First cue line one line two."
    assert cues[1].start_s == 3723.5
    assert cues[1].duration_s == 4.5
    assert cues[2].text == "SRT style comma timestamps."


def test_select_best_download_url_prefers_smallest_distro_low() -> None:
    downloads = [
        {"quality": "fhd", "size": 5000000, "url": "https://example.com/1080.mp4"},
        {"quality": "distroLow", "size": 200000, "url": "https://example.com/low.mp4"},
        {"quality": "sd", "size": 1000000, "url": "https://example.com/sd.mp4"},
    ]
    picked = select_best_download_url(downloads)
    assert picked is not None
    assert picked["quality"] == "distroLow"

    picked_sd = select_best_download_url(downloads, prefer_quality="sd")
    assert picked_sd is not None
    assert picked_sd["quality"] == "sd"


def test_format_bible_citations() -> None:
    citations = [
        {
            "bibleBook": {"id": "42", "osisId": "Luke"},
            "chapterStart": 1,
            "verseStart": 1,
            "chapterEnd": 2,
            "verseEnd": 20,
        },
        {
            "bibleBook": {"id": "42", "osisId": "Luke"},
            "chapterStart": 3,
            "verseStart": 1,
            "chapterEnd": 3,
            "verseEnd": 22,
        },
    ]
    assert format_bible_citations(citations) == ["Luke 1:1-2:20", "Luke 3:1-22"]
    assert "1_jf-0-0" in FEATURED_VIDEOS


def test_cli_parses_jesusfilm_commands() -> None:
    parser = build_parser()
    a1 = parser.parse_args(["jf-catalog", "--featured"])
    assert a1.command == "jf-catalog" and a1.featured

    a2 = parser.parse_args(["jf-languages", "1_jf-0-0", "--with-subtitles", "--iso", "eng"])
    assert a2.command == "jf-languages" and a2.with_subtitles and a2.iso == "eng"

    a3 = parser.parse_args(["jf-clips", "GOLukeCollection"])
    assert a3.command == "jf-clips" and a3.video_id == "GOLukeCollection"

    a4 = parser.parse_args(["jf-download", "1_jf6102-0-0", "--iso", "eng,fra", "--slice-vtt"])
    assert a4.command == "jf-download" and a4.slice_vtt and a4.iso == "eng,fra"
