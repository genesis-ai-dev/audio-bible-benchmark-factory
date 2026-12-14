"""Text, eBible VPL parsing, script romanization (for MMS_FA forced alignment),
and Bible Brain timestamp-shift detection utilities for the Davar OT Factory.
"""

from __future__ import annotations

import io
import re
import unicodedata
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

OT_BOOKS: tuple[str, ...] = (
    "GEN", "EXO", "LEV", "NUM", "DEU", "JOS", "JDG", "RUT", "1SA", "2SA",
    "1KI", "2KI", "1CH", "2CH", "EZR", "NEH", "EST", "JOB", "PSA", "PRO",
    "ECC", "SNG", "ISA", "JER", "LAM", "EZK", "DAN", "HOS", "JOL", "AMO",
    "OBA", "JON", "MIC", "NAM", "HAB", "ZEP", "HAG", "ZEC", "MAL",
)
OT_BOOK_SET: frozenset[str] = frozenset(OT_BOOKS)
OT_RANK: dict[str, int] = {b: i for i, b in enumerate(OT_BOOKS)}

LANGUAGE_SPECS: dict[str, dict[str, Any]] = {
    "ahr": {
        "iso": "ahr",
        "name": "Ahirani",
        "region": "India",
        "script": "Deva",
        "audio_fileset": "AHRDPIN1DA",
        "text_fileset": "AHRDPIN_ET",
        "nt_text_source": "bible_brain",
        "has_timestamps": True,
        "ebible_id": "ahr",
        "mms_lang": None,
        "license": "The Word for the World (Redist=True)",
    },
    "dhn": {
        "iso": "dhn",
        "name": "Dhanki / Dangi",
        "region": "India",
        "script": "Deva",
        "audio_fileset": "DHNDPIN1DA",
        "text_fileset": "DHNDPIN_ET",
        # eBible dhn_vpl.zip has Devanagari NT matching the Devanagari OT;
        # Bible Brain DHNDPIN_ET is Gujarati script.
        "nt_text_source": "ebible",
        "has_timestamps": False,
        "ebible_id": "dhn",
        "mms_lang": None,
        "license": "The Word for the World (Redist=True)",
    },
    "ukr": {
        "iso": "ukr",
        "name": "Ukrainian",
        "region": "Europe",
        "script": "Cyrl",
        "audio_fileset": "UKRBIBN1DA",
        "text_fileset": "UKRO30",
        "nt_text_source": "bible_brain",
        "has_timestamps": False,
        "ebible_id": "ukr1871",
        "mms_lang": None,
        "license": "Public Domain (ukr1871)",
    },
    "kdc": {
        "iso": "kdc",
        "name": "Kutu",
        "region": "Tanzania",
        "script": "Latn",
        "audio_fileset": "KDCPBTN1DA",
        "text_fileset": "KDCPBT",
        "nt_text_source": "bible_brain",
        "has_timestamps": True,
        "ebible_id": "kdc",
        "mms_lang": "kdc",
        "license": "Pioneer Bible Translators (Redist=True)",
    },
    "kde": {
        "iso": "kde",
        "name": "Makonde",
        "region": "Tanzania",
        "script": "Latn",
        "audio_fileset": "KDEPBTN1DA",
        "text_fileset": "KDEPBTN_ET",
        "nt_text_source": "bible_brain",
        "has_timestamps": True,
        "ebible_id": "kde",
        "mms_lang": "kde",
        "license": "Pioneer Bible Translators (Redist=True)",
    },
    "zaj": {
        "iso": "zaj",
        "name": "Zaramo",
        "region": "Tanzania",
        "script": "Latn",
        "audio_fileset": "ZAJUBSN1DA",
        "text_fileset": None,
        "nt_text_source": "ebible",
        "has_timestamps": False,
        "ebible_id": "zajp",
        "mms_lang": None,
        "license": "Pioneer Bible Translators (Redist=True)",
    },
    "mgh": {
        "iso": "mgh",
        "name": "Makua",
        "region": "Mozambique",
        "script": "Latn",
        "audio_fileset": "MGHWBTN1DA",
        "text_fileset": "MGHWBTN_ET",
        "nt_text_source": "bible_brain",
        "has_timestamps": False,
        "ebible_id": "mgh",
        "mms_lang": None,
        "license": "Wycliffe Bible Translators (Redist=True)",
    },
}

BATCH_C_AWAITING_ZIP: list[dict[str, Any]] = [
    {"iso": "vid", "name": "Vidunda", "davar_id": "VIDWFW_DAVR_NT_N", "ot_books": 24, "ot_verses": 14552},
    {"iso": "cwe", "name": "Kwere", "davar_id": "CWEWFW_DAVR_NT_N", "ot_books": 5, "ot_verses": 5852},
    {"iso": "tap", "name": "Taabwa", "davar_id": "TAPWFW_DAVR_NT_N", "ot_books": 11, "ot_verses": 4989},
]

_VPL_LINE_RE = re.compile(r"^([1-3]?[A-Z]{2,3})\s+(\d+):(\d+)\s+(.+)$")

_DEVA_INDEP_VOWELS = {
    "अ": "a", "आ": "aa", "इ": "i", "ई": "ii", "उ": "u", "ऊ": "uu",
    "ऋ": "ri", "ॠ": "ri", "ए": "e", "ऐ": "ai", "ओ": "o", "औ": "au",
    "ऑ": "o", "ॲ": "a", "ऍ": "e",
}
_DEVA_CONSONANTS = {
    "क": "k", "ख": "kh", "ग": "g", "घ": "gh", "ङ": "ng",
    "च": "ch", "छ": "chh", "ज": "j", "झ": "jh", "ञ": "ny",
    "ट": "t", "ठ": "th", "ड": "d", "ण": "n",
    "ढ": "dh", "त": "t", "थ": "th", "द": "d", "ध": "dh", "न": "n",
    "प": "p", "फ": "ph", "ब": "b", "भ": "bh", "म": "m",
    "य": "y", "र": "r", "ल": "l", "ळ": "l", "व": "v",
    "श": "sh", "ष": "sh", "स": "s", "ह": "h",
}
_DEVA_NUKTA_MAP = {
    "क": "q", "ख": "kh", "ग": "gh", "ज": "z", "ड": "r", "ढ": "rh", "फ": "f", "य": "y",
}
_DEVA_MATRAS = {
    "ा": "aa", "ि": "i", "ी": "ii", "ु": "u", "ू": "uu", "ृ": "ri",
    "ॄ": "ri", "े": "e", "ै": "ai", "ो": "o", "ौ": "au", "ॅ": "e", "ॉ": "o",
}
_DEVA_SIGNS = {"ं": "n", "ँ": "n", "ः": "h", "़": "", "ऽ": "'"}

_CYRILLIC_MAP = {
    "а": "a", "б": "b", "в": "v", "г": "h", "ґ": "g", "д": "d", "е": "e",
    "є": "ye", "ж": "zh", "з": "z", "и": "y", "і": "i", "ї": "yi", "й": "y",
    "к": "k", "л": "l", "м": "m", "н": "n", "о": "o", "п": "p", "р": "r",
    "с": "s", "т": "t", "у": "u", "ф": "f", "х": "kh", "ц": "ts", "ч": "ch",
    "ш": "sh", "щ": "shch", "ь": "", "ю": "yu", "я": "ya", "ъ": "", "ы": "y",
    "э": "e", "ё": "yo", "’": "'", "ʼ": "'",
}

_MMS_FA_ALLOWED = set("abcdefghijklmnopqrstuvwxyz'")


@dataclass(frozen=True)
class GateThresholds:
    min_rms: float = 0.005
    min_dur_ratio: float = 0.55
    max_dur_ratio: float = 1.65
    min_speaker_sim: float = 0.65
    max_gt_speaker_gap: float = 0.10
    min_qa_gates: float = 5.8
    min_chrf_abs: float = 45.0
    min_chrf_gt_ratio: float = 0.85


def romanize_devanagari_for_fa(text: str) -> str:
    """Phonetic Devanagari -> Latin transliteration for MMS_FA forced alignment."""
    s = unicodedata.normalize("NFC", text).strip()
    out: list[str] = []
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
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
    return "".join(out)


def romanize_cyrillic_for_fa(text: str) -> str:
    """Deterministic Ukrainian/Cyrillic -> ASCII Latin for MMS_FA forced alignment."""
    s = unicodedata.normalize("NFC", text).lower()
    return "".join(_CYRILLIC_MAP.get(ch, ch) for ch in s)


def text_to_mms_fa_tokens(text: str, script: str) -> list[str]:
    """Convert native text into clean MMS_FA lowercase ASCII word tokens."""
    if script == "Deva":
        s = romanize_devanagari_for_fa(text)
    elif script == "Cyrl":
        s = romanize_cyrillic_for_fa(text)
    else:
        s = text
    # Fold Latin diacritics (é -> e, ñ -> n, etc.)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if unicodedata.category(ch) != "Mn")
    s = s.lower().replace("’", "'").replace("‘", "'").replace("-", " ")
    tokens: list[str] = []
    for raw_tok in s.split():
        cleaned = "".join(ch for ch in raw_tok if ch in _MMS_FA_ALLOWED).strip("'")
        if cleaned:
            tokens.append(cleaned)
    return tokens


def parse_vpl_lines(lines: list[str]) -> dict[str, dict[int, dict[int, str]]]:
    """Parse eBible VPL lines -> {BOOK: {chapter: {verse: text}}}."""
    out: dict[str, dict[int, dict[int, str]]] = {}
    for line in lines:
        m = _VPL_LINE_RE.match(line.strip())
        if not m:
            continue
        book = m.group(1).upper()
        ch = int(m.group(2))
        vs = int(m.group(3))
        txt = m.group(4).strip()
        if not txt or ch <= 0 or vs <= 0:
            continue
        out.setdefault(book, {}).setdefault(ch, {})[vs] = txt
    return out


def download_and_parse_ebible_vpl(
    ebible_id: str,
    cache_dir: Path | None = None,
) -> dict[str, dict[int, dict[int, str]]]:
    """Download <ebible_id>_vpl.zip from ebible.org (with local cache) and parse it."""
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        zip_path = cache_dir / f"{ebible_id}_vpl.zip"
    else:
        zip_path = None

    if zip_path is not None and zip_path.exists() and zip_path.stat().st_size > 1000:
        raw = zip_path.read_bytes()
    else:
        url = f"https://ebible.org/Scriptures/{ebible_id}_vpl.zip"
        req = urllib.request.Request(url, headers={"User-Agent": "audio-bible-benchmark-factory/1.0"})
        with urllib.request.urlopen(req, timeout=45) as resp:
            raw = resp.read()
        if zip_path is not None:
            zip_path.write_bytes(raw)

    with zipfile.ZipFile(io.BytesIO(raw)) as zf:
        txt_names = [n for n in zf.namelist() if n.lower().endswith(".txt")]
        if not txt_names:
            raise ValueError(f"No .txt found inside {ebible_id}_vpl.zip")
        main_txt = max(txt_names, key=lambda n: zf.getinfo(n).file_size)
        lines = zf.read(main_txt).decode("utf-8", errors="replace").splitlines()
    return parse_vpl_lines(lines)


def detect_timestamp_offset(
    verse_records: list[tuple[int, float, str]],
) -> dict[str, Any]:
    """Detect +/-1 verse timestamp offsets using duration-vs-char-length correlation.

    Args:
        verse_records: List of (verse_num, duration_s, verse_text) sorted by verse_num.

    Returns:
        Dict with correlations r_minus1, r_0, r_plus1 and recommended offset (-1, 0, +1).
    """
    ordered = sorted(verse_records, key=lambda x: x[0])
    if len(ordered) < 12:
        return {"r_minus1": 0.0, "r_0": 1.0, "r_plus1": 0.0, "best_offset": 0, "is_shifted": False}

    durs = np.array([r[1] for r in ordered], dtype=np.float64)
    lens = np.array([max(1, len(r[2].strip())) for r in ordered], dtype=np.float64)

    def _corr(a: np.ndarray, b: np.ndarray) -> float:
        if len(a) < 8 or np.std(a) < 1e-6 or np.std(b) < 1e-6:
            return 0.0
        return float(np.corrcoef(a, b)[0, 1])

    r0 = _corr(durs, lens)
    # offset +1 means audio_i speaks text_{i+1}
    rp1 = _corr(durs[:-1], lens[1:])
    # offset -1 means audio_i speaks text_{i-1}
    rm1 = _corr(durs[1:], lens[:-1])

    best_off = 0
    best_r = r0
    for off, rv in ((-1, rm1), (1, rp1)):
        if rv > best_r + 0.15 and (r0 < 0.55 or rv > 0.72):
            best_off = off
            best_r = rv

    return {
        "r_minus1": round(rm1, 4),
        "r_0": round(r0, 4),
        "r_plus1": round(rp1, 4),
        "best_offset": best_off,
        "is_shifted": best_off != 0,
    }


def evaluate_holdout_gate(
    metrics: dict[str, Any],
    thresholds: GateThresholds | None = None,
) -> dict[str, Any]:
    """Evaluate PASS/FAIL on 20 held-out NT verses against explicit quality gates."""
    th = thresholds or GateThresholds()
    reasons: list[str] = []

    min_rms = float(metrics.get("min_rms", 0.0))
    if min_rms < th.min_rms:
        reasons.append(f"silent/low-RMS clip ({min_rms:.4f} < {th.min_rms})")

    dur_ratio = float(metrics.get("mean_dur_ratio", 1.0))
    if not (th.min_dur_ratio <= dur_ratio <= th.max_dur_ratio):
        reasons.append(f"duration ratio drift ({dur_ratio:.2f} outside [{th.min_dur_ratio}, {th.max_dur_ratio}])")

    sim = float(metrics.get("mean_speaker_sim", 0.0))
    gt_sim = float(metrics.get("gt_speaker_sim", sim))
    sim_floor = min(th.min_speaker_sim, gt_sim - th.max_gt_speaker_gap)
    if sim < sim_floor:
        reasons.append(f"speaker identity low ({sim:.3f} < {sim_floor:.3f})")

    qa_gates = float(metrics.get("mean_gates_passed", 0.0))
    if qa_gates < th.min_qa_gates:
        reasons.append(f"8-gate QA low ({qa_gates:.2f}/7 < {th.min_qa_gates})")

    mms_chrf = metrics.get("mean_mms_chrf")
    gt_chrf = metrics.get("gt_mms_chrf")
    if mms_chrf is not None and gt_chrf is not None:
        chrf_floor = max(th.min_chrf_abs, float(gt_chrf) * th.min_chrf_gt_ratio)
        if float(mms_chrf) < chrf_floor:
            reasons.append(f"blind MMS chrF++ low ({float(mms_chrf):.2f} < {chrf_floor:.2f})")

    return {
        "passed": len(reasons) == 0,
        "reasons": reasons,
    }
