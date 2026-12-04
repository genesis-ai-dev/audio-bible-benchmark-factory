"""Unit tests for the LangQuest CC0 oral Bible translation connector."""

from __future__ import annotations

from audiofactory.langquest import (
    LangQuestReadGateClient,
    derive_card_verses,
    parse_unit_id,
)


def test_parse_unit_id_usfm_chapter_and_book() -> None:
    u1 = parse_unit_id("sub.langquest.langquest.bible.chapters/1CO.12")
    assert u1.book == "1CO"
    assert u1.chapter == 12

    u2 = parse_unit_id("sub.langquest.langquest.bible.chapters/JUD.1")
    assert u2.book == "JUD"
    assert u2.chapter == 1

    u3 = parse_unit_id("sub.langquest.langquest.bible.chapters/LUK")
    assert u3.book == "LUK"
    assert u3.chapter is None

    u4 = parse_unit_id("custom-non-bible-unit")
    assert u4.book is None
    assert u4.chapter is None


def test_derive_card_verses_set_join_next_none() -> None:
    cards = [
        {"hash": "a" * 64, "durationMs": 2000},
        {"hash": "b" * 64, "durationMs": 2500},
        {"hash": "c" * 64, "durationMs": 3000},
        {"hash": "d" * 64, "durationMs": 1500},
        {"hash": "e" * 64, "durationMs": 1800},
    ]
    marks = {
        "a" * 64: {"mark": "set", "from": "1:1", "to": "1:1"},
        "b" * 64: {"mark": "join", "from": None, "to": None},
        "c" * 64: {"mark": "next", "from": None, "to": None},
        "d" * 64: {"mark": "set", "from": "1:3", "to": "1:4"},
        "e" * 64: {"mark": "none", "from": None, "to": None},
    }
    derived = derive_card_verses(cards, marks, book="JUD", default_chapter=1)
    assert derived == [
        (1, 1, 1, "JUD 1:1"),
        (1, 1, 1, "JUD 1:1"),
        (1, 2, 2, "JUD 1:2"),
        (1, 3, 4, "JUD 1:3-4"),
        (1, None, None, None),
    ]


def test_langquest_client_redacts_token_on_error() -> None:
    secret = "lq_super_secret_token_987654321"
    client = LangQuestReadGateClient(secret, read_url="https://example.invalid/ops/api/read")
    scrubbed = client._scrub(f"auth failed with Bearer {secret} and ?token={secret}")
    assert secret not in scrubbed
    assert "REDACTED" in scrubbed
