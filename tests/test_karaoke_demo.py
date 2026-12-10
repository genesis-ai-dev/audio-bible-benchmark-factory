"""Unit tests for CTC word-level karaoke timestamp extraction, phonetic diffing, and HTML demo builder."""

from __future__ import annotations

from audiofactory.karaoke_demo import (
    TimedWord,
    build_karaoke_ab_demo_html,
    char_similarity,
    diff_timed_words_against_reference,
    extract_ctc_word_timestamps,
)


def test_extract_ctc_word_timestamps_collapses_blanks_and_repeats() -> None:
    id2tok = {0: "<pad>", 1: "|", 2: "u", 3: "j", 4: "e", 5: "s", 6: "o", 7: "a"}
    # 10 frames over 1.0s -> 0.1s per frame: "ujeso" [0.1..0.6], "|" [0.6], "a" [0.7..0.9]
    ids = [0, 2, 2, 3, 4, 5, 6, 1, 7, 7]
    probs = [0.9] * len(ids)
    words = extract_ctc_word_timestamps(ids, probs, id2tok, duration_s=1.0, blank_id=0, word_delim="|")
    assert len(words) == 2
    assert words[0].word == "ujeso"
    assert abs(words[0].t0 - 0.1) < 1e-6
    assert abs(words[0].t1 - 0.7) < 1e-6
    assert words[1].word == "a"
    assert abs(words[1].t0 - 0.8) < 1e-6
    assert abs(words[1].t1 - 1.0) < 1e-6


def test_diff_timed_words_and_html_demo() -> None:
    assert char_similarity("Ujeso", "ujeso") == 1.0
    assert 0.5 <= char_similarity("Ukristi", "ukrist") < 1.0
    assert char_similarity("Unim", "xyz") < 0.3

    hyp = [
        TimedWord("ujeso", 0.1, 0.5, 0.95),
        TimedWord("ukrist", 0.6, 1.1, 0.88),
        TimedWord("blarg", 1.2, 1.5, 0.51),
    ]
    diff = diff_timed_words_against_reference("Ujeso Ukristi Unim kpi", hyp)
    toks = diff["karaoke_tokens"]
    assert toks[0]["status"] == "exact"
    assert toks[1]["status"] == "close"
    assert toks[2]["status"] == "diff"
    assert len(diff["missed_words"]) == 1

    doc = build_karaoke_ab_demo_html(
        title="Test Davar Demo",
        subtitle="Holdout test",
        language_summaries=[{"iso": "btt", "name": "Bete-Bendi", "train_book": "LUK", "n_train_verses": 1000, "train_hours": 3.3, "holdout_book": "ACT", "n_holdout": 20}],
        verses=[
            {
                "id": "v1",
                "iso": "btt",
                "lang_name": "Bete-Bendi",
                "vref": "ACT 1:1",
                "target_text": "Ujeso Ukristi Unim kpi",
                "source_text": "Jesus Christ God",
                "tracks": {
                    "human": {"duration_s": 1.6, "audio_uri": "", "diff_vs_gold": diff},
                    "ft": {"duration_s": 1.6, "audio_uri": "", "diff_vs_gold": diff},
                },
            }
        ],
    )
    assert "Blind A/B Test" in doc
    assert "seekWord" in doc
