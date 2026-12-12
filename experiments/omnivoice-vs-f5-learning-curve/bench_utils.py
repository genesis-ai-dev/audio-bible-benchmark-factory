"""Shared utilities for the OmniVoice vs. F5-TTS learning-curve benchmark."""

from __future__ import annotations

import unicodedata
from typing import Any

BUDGET_TARGETS_S: dict[str, float | None] = {
    "10m": 600.0,
    "30m": 1800.0,
    "60m": 3600.0,
    "full_luke": None,
}

ALL_BUDGETS: tuple[str, ...] = ("0m", "10m", "30m", "60m", "full_luke")
TRAIN_BUDGETS: tuple[str, ...] = ("10m", "30m", "60m", "full_luke")

_DEVA_INDEP_VOWELS = {
    "अ": "a",
    "आ": "aa",
    "इ": "i",
    "ई": "ii",
    "उ": "u",
    "ऊ": "uu",
    "ऋ": "ri",
    "ॠ": "ri",
    "ए": "e",
    "ऐ": "ai",
    "ओ": "o",
    "औ": "au",
    "ऑ": "o",
    "ॲ": "a",
    "ऍ": "e",
}

_DEVA_CONSONANTS = {
    "क": "k",
    "ख": "kh",
    "ग": "g",
    "घ": "gh",
    "ङ": "ng",
    "च": "ch",
    "छ": "chh",
    "ज": "j",
    "झ": "jh",
    "ञ": "ny",
    "ट": "t",
    "ठ": "th",
    "ड": "d",
    "ढ": "dh",
    "ण": "n",
    "त": "t",
    "थ": "th",
    "द": "d",
    "ध": "dh",
    "न": "n",
    "प": "p",
    "फ": "ph",
    "ब": "b",
    "भ": "bh",
    "म": "m",
    "य": "y",
    "र": "r",
    "ल": "l",
    "ळ": "l",
    "व": "v",
    "श": "sh",
    "ष": "sh",
    "स": "s",
    "ह": "h",
}

_DEVA_NUKTA_MAP = {
    "क": "q",
    "ख": "kh",
    "ग": "gh",
    "ज": "z",
    "ड": "r",
    "ढ": "rh",
    "फ": "f",
    "य": "y",
}

_DEVA_MATRAS = {
    "ा": "aa",
    "ि": "i",
    "ी": "ii",
    "ु": "u",
    "ू": "uu",
    "ृ": "ri",
    "ॄ": "ri",
    "े": "e",
    "ै": "ai",
    "ो": "o",
    "ौ": "au",
    "ॅ": "e",
    "ॉ": "o",
}

_DEVA_SIGNS = {
    "ं": "n",
    "ँ": "n",
    "ः": "h",
    "़": "",
    "ऽ": "'",
    "।": ".",
    "॥": ".",
    "\u200c": "",
    "\u200d": "",
    "‘": "'",
    "’": "'",
    "“": '"',
    "”": '"',
    "—": "-",
    "–": "-",
}

_DEVA_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def romanize_devanagari(text: str) -> str:
    """Deterministic phonetic Devanagari -> Latin romanization for F5-TTS vocab."""
    s = unicodedata.normalize("NFC", text).translate(_DEVA_DIGITS).strip()
    out: list[str] = []
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        # Consonant + nukta
        if ch in _DEVA_CONSONANTS:
            if i + 1 < n and s[i + 1] == "़":
                c = _DEVA_NUKTA_MAP.get(ch, _DEVA_CONSONANTS[ch])
                i += 2
            else:
                c = _DEVA_CONSONANTS[ch]
                i += 1

            if i < n and s[i] == "्":
                out.append(c)
                i += 1
            elif i < n and s[i] in _DEVA_MATRAS:
                out.append(c + _DEVA_MATRAS[s[i]])
                i += 1
            else:
                nxt_in_word = i < n and (
                    s[i] in _DEVA_CONSONANTS
                    or s[i] in _DEVA_INDEP_VOWELS
                    or s[i] in _DEVA_MATRAS
                    or s[i] in ("ं", "ँ", "ः")
                )
                out.append(c + "a" if nxt_in_word else c)
            continue

        if ch in _DEVA_INDEP_VOWELS:
            out.append(_DEVA_INDEP_VOWELS[ch])
            i += 1
            continue

        if ch in _DEVA_MATRAS:
            out.append(_DEVA_MATRAS[ch])
            i += 1
            continue

        if ch in _DEVA_SIGNS:
            out.append(_DEVA_SIGNS[ch])
            i += 1
            continue

        out.append(ch)
        i += 1

    return " ".join("".join(out).split())


def normalize_for_f5_vocab(text: str, iso: str, vocab_set: set[str]) -> str:
    """Normalize or phonetically romanize target text into F5-TTS character vocab."""
    s = romanize_devanagari(text) if iso == "gbk" else text.strip()
    repl = {"Ì": "ì", "Ò": "ò", "Ù": "ù", "\uf172": "", "\uf173": "", "’": "'", "‘": "'", "“": '"', "”": '"'}
    for k, v in repl.items():
        s = s.replace(k, v)
    s = s.lower()
    cleaned = "".join(ch if (ch in vocab_set or ch == " ") else "" for ch in s)
    return " ".join(cleaned.split())


def select_cumulative_prefixes(
    rows: list[dict[str, Any]],
    budgets_s: dict[str, float | None] | None = None,
) -> dict[str, list[dict[str, Any]]]:
    """Select nested cumulative prefixes from canonically sorted training rows."""
    targets = budgets_s or BUDGET_TARGETS_S
    ordered = sorted(rows, key=lambda r: (int(r["chapter"]), int(r["verse"])))
    prefixes: dict[str, list[dict[str, Any]]] = {}
    for bname, limit_s in targets.items():
        if limit_s is None:
            prefixes[bname] = list(ordered)
            continue
        chosen: list[dict[str, Any]] = []
        acc = 0.0
        for r in ordered:
            chosen.append(r)
            acc += float(r["duration_s"])
            if acc >= limit_s:
                break
        prefixes[bname] = chosen
    return prefixes
