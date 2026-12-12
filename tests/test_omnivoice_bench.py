"""Unit tests for OmniVoice vs. F5-TTS learning-curve benchmark utilities."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

UTILS_PATH = (
    Path(__file__).resolve().parents[1]
    / "experiments"
    / "omnivoice-vs-f5-learning-curve"
    / "bench_utils.py"
)
_SPEC = importlib.util.spec_from_file_location("omnivoice_bench_utils", UTILS_PATH)
assert _SPEC is not None and _SPEC.loader is not None
_MOD = importlib.util.module_from_spec(_SPEC)
sys.modules["omnivoice_bench_utils"] = _MOD
_SPEC.loader.exec_module(_MOD)


def test_romanize_devanagari_handles_virama_matras_nukta_and_digits() -> None:
    text = "हे प्रभु यीशु मसीह, १ पतरस ज़मीन पर।"
    rom = _MOD.romanize_devanagari(text)
    assert "prabhu" in rom
    assert "yiishu" in rom
    assert "masiih" in rom
    assert "1" in rom
    assert "pataras" in rom
    assert "zamiin" in rom
    assert rom.endswith(".")
    # Ensure no Devanagari block characters remain.
    assert not any("\u0900" <= ch <= "\u097F" for ch in rom)


def test_normalize_for_f5_vocab_strips_unknown_chars() -> None:
    vocab = set("abcdefghijklmnopqrstuvwxyz .,?'")
    out = _MOD.normalize_for_f5_vocab("हे भाई! 123", "gbk", vocab)
    assert out == "he bhaaii"
    btt_out = _MOD.normalize_for_f5_vocab("Wó-wo Ìgbamm’", "btt", vocab | set("óì-"))
    assert btt_out == "wó-wo ìgbamm'"


def test_select_cumulative_prefixes_are_strictly_nested() -> None:
    rows = [{"chapter": 1, "verse": i, "duration_s": 100.0} for i in range(1, 50)]
    prefixes = _MOD.select_cumulative_prefixes(
        rows,
        {"10m": 600.0, "30m": 1800.0, "60m": 3600.0, "full_luke": None},
    )
    assert len(prefixes["10m"]) == 6
    assert len(prefixes["30m"]) == 18
    assert len(prefixes["60m"]) == 36
    assert len(prefixes["full_luke"]) == 49
    assert prefixes["10m"] == prefixes["30m"][:6]
    assert prefixes["30m"] == prefixes["60m"][:18]
    assert prefixes["60m"] == prefixes["full_luke"][:36]
