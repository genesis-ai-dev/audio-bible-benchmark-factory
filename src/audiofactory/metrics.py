"""Audio & text evaluation metrics, duration-isomorphism QE, and language-clustered bootstrap."""

from __future__ import annotations

import math
import re
import unicodedata
from collections.abc import Mapping, Sequence

import numpy as np

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", re.UNICODE)


def normalize_text(text: str, *, strip_punct: bool = True) -> str:
    norm = unicodedata.normalize("NFKC", text or "").casefold()
    if strip_punct:
        norm = _PUNCT_RE.sub(" ", norm)
    return _WS_RE.sub(" ", norm).strip()


def _levenshtein(a: Sequence[str], b: Sequence[str]) -> int:
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        curr = [i]
        for j, cb in enumerate(b, 1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[j - 1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def cer(reference: str, hypothesis: str) -> float:
    """Character Error Rate (0.0 = exact, capped naturally by edit distance / len(ref))."""
    ref = normalize_text(reference)
    hyp = normalize_text(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return _levenshtein(list(ref), list(hyp)) / len(ref)


def wer(reference: str, hypothesis: str) -> float:
    """Word Error Rate."""
    ref_words = normalize_text(reference).split()
    hyp_words = normalize_text(hypothesis).split()
    if not ref_words:
        return 0.0 if not hyp_words else 1.0
    return _levenshtein(ref_words, hyp_words) / len(ref_words)


def chrf(reference: str, hypothesis: str, *, max_n: int = 6, beta: float = 2.0) -> float:
    """Sentence chrF (0..100). Uses sacrebleu when installed, pure-Python fallback otherwise."""
    try:
        import sacrebleu  # type: ignore

        return float(sacrebleu.sentence_chrf(hypothesis or "", [reference or ""]).score)
    except ImportError:
        return _chrf_fallback(reference, hypothesis, max_n=max_n, beta=beta)


def _chrf_fallback(reference: str, hypothesis: str, *, max_n: int = 6, beta: float = 2.0) -> float:
    # Match Popović (2015) / sacrebleu.sentence_chrf default: strip all whitespace before char n-grams.
    ref = _WS_RE.sub("", reference or "")
    hyp = _WS_RE.sub("", hypothesis or "")
    if not ref or not hyp:
        return 0.0

    precisions: list[float] = []
    recalls: list[float] = []
    for n in range(1, max_n + 1):
        r_ng = _char_ngrams(ref, n)
        h_ng = _char_ngrams(hyp, n)
        if not r_ng or not h_ng:
            continue
        overlap = sum(min(c, r_ng.get(g, 0)) for g, c in h_ng.items())
        precisions.append(overlap / sum(h_ng.values()))
        recalls.append(overlap / sum(r_ng.values()))

    if not precisions:
        return 0.0
    avg_p = sum(precisions) / len(precisions)
    avg_r = sum(recalls) / len(recalls)
    if avg_p + avg_r == 0:
        return 0.0
    b2 = beta * beta
    return 100.0 * (1 + b2) * avg_p * avg_r / (b2 * avg_p + avg_r)


def _char_ngrams(text: str, n: int) -> dict[str, int]:
    counts: dict[str, int] = {}
    if len(text) < n:
        return counts
    for i in range(len(text) - n + 1):
        g = text[i : i + n]
        counts[g] = counts.get(g, 0) + 1
    return counts


def duration_isomorphism_scores(
    target_durations_s: Sequence[float],
    anchor_durations_s: Sequence[float],
    target_char_lengths: Sequence[int] | None = None,
) -> dict[str, object]:
    """Reference-free audio anomaly score via cross-verse duration & speaking-rate isomorphism.

    Mirrors relational-geometry anomaly detection in the speech domain:
    a valid target audio verse should preserve the proportional duration profile of
    its parallel source anchor AND maintain consistent speaking rate (chars/sec)
    relative to other verses spoken by the same narrator.
    """
    tgt = np.asarray(target_durations_s, dtype=np.float64)
    anc = np.asarray(anchor_durations_s, dtype=np.float64)
    if len(tgt) != len(anc) or len(tgt) == 0:
        raise ValueError("target_durations_s and anchor_durations_s must be non-empty and equal length")

    eps = 1e-3
    log_ratio = np.log((tgt + eps) / (anc + eps))
    med = float(np.median(log_ratio))
    mad = float(np.median(np.abs(log_ratio - med)))
    scale = max(1.4826 * mad, 0.15)
    z_ratio = np.abs(log_ratio - med) / scale

    z_cps = np.zeros_like(z_ratio)
    if target_char_lengths is not None and len(target_char_lengths) == len(tgt):
        chars = np.asarray(target_char_lengths, dtype=np.float64)
        valid = (chars > 0) & (tgt > eps)
        if np.any(valid):
            log_cps = np.zeros_like(tgt)
            log_cps[valid] = np.log(chars[valid] / tgt[valid])
            c_med = float(np.median(log_cps[valid]))
            c_mad = float(np.median(np.abs(log_cps[valid] - c_med)))
            c_scale = max(1.4826 * c_mad, 0.15)
            z_cps[valid] = np.abs(log_cps[valid] - c_med) / c_scale

    combined_z = 0.6 * z_ratio + 0.4 * z_cps
    # Global Pearson correlation of log-durations across the chapter/set
    if len(tgt) >= 3 and np.std(tgt) > 0 and np.std(anc) > 0:
        corr = float(np.corrcoef(np.log(tgt + eps), np.log(anc + eps))[0, 1])
    else:
        corr = 0.0

    return {
        "log_duration_pearson": round(corr, 4),
        "median_duration_ratio": round(float(math.exp(med)), 4),
        "per_verse_anomaly_z": [round(float(z), 4) for z in combined_z],
        "per_verse_ratio_z": [round(float(z), 4) for z in z_ratio],
        "per_verse_cps_z": [round(float(z), 4) for z in z_cps],
    }


def language_clustered_bootstrap(
    scores_by_language: Mapping[str, Sequence[float]],
    *,
    n_boot: int = 2000,
    seed: int = 42,
    alpha: float = 0.05,
) -> dict[str, float]:
    """Hierarchical bootstrap with language as the top-level inferential unit."""
    langs = [lang for lang, vals in scores_by_language.items() if len(vals) > 0]
    if not langs:
        return {"mean": 0.0, "ci_low": 0.0, "ci_high": 0.0, "n_languages": 0}

    arrays = [np.asarray(scores_by_language[l], dtype=np.float64) for l in langs]
    point = float(np.mean([float(np.mean(a)) for a in arrays]))
    if len(langs) == 1 and len(arrays[0]) == 1:
        return {"mean": round(point, 4), "ci_low": round(point, 4), "ci_high": round(point, 4), "n_languages": 1}

    rng = np.random.default_rng(seed)
    n_langs = len(arrays)
    boot_means = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        lang_idx = rng.integers(0, n_langs, size=n_langs)
        sample_means = []
        for idx in lang_idx:
            arr = arrays[idx]
            verse_idx = rng.integers(0, len(arr), size=len(arr))
            sample_means.append(float(np.mean(arr[verse_idx])))
        boot_means[b] = float(np.mean(sample_means))

    lo = float(np.quantile(boot_means, alpha / 2))
    hi = float(np.quantile(boot_means, 1.0 - alpha / 2))
    return {
        "mean": round(point, 4),
        "ci_low": round(lo, 4),
        "ci_high": round(hi, 4),
        "n_languages": n_langs,
    }
