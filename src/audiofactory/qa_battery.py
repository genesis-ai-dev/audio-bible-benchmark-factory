"""Open 8-Gate Blind Audio Bible QA Battery (A01–A08).

Deterministic, language-agnostic, blind audio verification modeled on:
  1. Multi-gate blind CV/VLM auditing (structured PASS/WARN/FAIL verdicts,
     deterministic metrics, and zoomed flagged spans), and
  2. Strictly-indirect dual-side triangulation profiling (Audio-FastIso &
     Audio-FastNat), requiring ZERO target-language orthography or ASR.

All 8 gates work out of the box with pure numpy/scipy DSP + quantized acoustic
features, and automatically upgrade to high-precision backends when installed:
  - `pyloudnorm` (ITU-R BS.1770 studio loudness)
  - `parselmouth` (Praat F0, HNR, jitter, shimmer)
  - `speechbrain` (ECAPA-TDNN narrator verification)
  - `resemblyzer` (GE2E d-vector narrator verification)
  - Discrete SSL units (e.g. `xlsr2_1b_v2` / `Sylber`) when supplied.
"""

from __future__ import annotations

import math
import re
import wave
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

# Optional high-precision audio backends (graceful degradation).
try:
    import soundfile as _sf
except ImportError:  # pragma: no cover
    _sf = None

try:
    import pyloudnorm as _pyln
except ImportError:  # pragma: no cover
    _pyln = None

try:
    import parselmouth as _parselmouth
except ImportError:  # pragma: no cover
    _parselmouth = None


# ---------------------------------------------------------------------------
# Structured QA contracts (mirrors V01-V07 blind audit schema)
# ---------------------------------------------------------------------------


@dataclass
class FlaggedSpan:
    """A localized time span [t0, t1] in seconds flagged by a QA gate."""

    t0: float
    t1: float
    score: float
    reason: str
    gate: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "t0": round(float(self.t0), 3),
            "t1": round(float(self.t1), 3),
            "score": round(float(self.score), 4),
            "reason": self.reason,
            "gate": self.gate,
        }


@dataclass
class GateResult:
    """Single deterministic QA gate verdict & structured findings."""

    gate: str
    verdict: str  # "PASS" | "WARN" | "FAIL" | "SKIP"
    model: str
    metrics: dict[str, Any] = field(default_factory=dict)
    findings: list[str] = field(default_factory=list)
    flagged_spans: list[FlaggedSpan] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "gate": self.gate,
            "verdict": self.verdict,
            "model": self.model,
            "metrics": self.metrics,
            "findings": self.findings,
            "flagged_spans": [s.to_dict() for s in self.flagged_spans],
        }


@dataclass
class VerseAuditReport:
    """Complete 7-gate verse-level blind audit (A01-A07)."""

    item_id: str
    vref: str
    track: str
    language: str
    duration_s: float
    overall_verdict: str  # "PASS" | "WARN" | "FAIL"
    pass_count: int
    total_gates: int
    gates: list[GateResult]
    flagged_spans: list[FlaggedSpan] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "item_id": self.item_id,
            "vref": self.vref,
            "track": self.track,
            "language": self.language,
            "duration_s": round(float(self.duration_s), 3),
            "overall_verdict": self.overall_verdict,
            "pass_count": self.pass_count,
            "total_gates": self.total_gates,
            "gates": [g.to_dict() for g in self.gates],
            "flagged_spans": [s.to_dict() for s in self.flagged_spans],
        }


@dataclass
class ReferenceClip:
    """One reference studio clip (e.g. from the Book of Luke) used to calibrate QA."""

    vref: str
    wav: np.ndarray
    sr: int
    source_text: str = ""
    units: list[int] | None = None
    speaker_emb: np.ndarray | None = None


# ---------------------------------------------------------------------------
# Fast deterministic DSP & acoustic feature helpers (pure numpy)
# ---------------------------------------------------------------------------


def load_wav_mono(path: str | Path, target_sr: int = 16000) -> tuple[np.ndarray, int]:
    """Load an audio file as float32 mono in [-1, 1], resampling linearly if needed."""
    p = Path(path)
    if _sf is not None:
        data, sr = _sf.read(str(p), dtype="float32", always_2d=False)
        if data.ndim == 2:
            data = data.mean(axis=1)
    else:
        with wave.open(str(p), "rb") as wf:
            sr = wf.getframerate()
            nch = wf.getnchannels()
            sw = wf.getsampwidth()
            raw = wf.readframes(wf.getnframes())
        if sw == 2:
            arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sw == 4:
            arr = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        else:
            arr = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        if nch > 1:
            arr = arr.reshape(-1, nch).mean(axis=1)
        data = arr

    data = np.asarray(data, dtype=np.float32)
    if sr != target_sr and len(data) > 1:
        n_out = max(1, round(len(data) * target_sr / sr))
        x_old = np.linspace(0.0, 1.0, len(data), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        data = np.interp(x_new, x_old, data).astype(np.float32)
        sr = target_sr
    return data, sr


def _frame_signal(wav: np.ndarray, frame_len: int, hop_len: int) -> np.ndarray:
    """Slice 1D waveform into overlapping Hann-windowed frames [n_frames, frame_len]."""
    if len(wav) < frame_len:
        pad = np.zeros(frame_len, dtype=np.float32)
        pad[: len(wav)] = wav
        wav = pad
    n_frames = 1 + (len(wav) - frame_len) // hop_len
    idx = np.arange(frame_len)[None, :] + (np.arange(n_frames) * hop_len)[:, None]
    frames = wav[idx]
    window = np.hanning(frame_len).astype(np.float32)
    return frames * window[None, :]


def _mel_filterbank(sr: int, n_fft: int, n_mels: int = 24, fmin: float = 60.0, fmax: float | None = None) -> np.ndarray:
    fmax = fmax or min(7600.0, sr / 2.0)

    def hz_to_mel(hz: float) -> float:
        return 2595.0 * math.log10(1.0 + hz / 700.0)

    def mel_to_hz(mel: float) -> float:
        return 700.0 * (10.0 ** (mel / 2595.0) - 1.0)

    mels = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz = np.array([mel_to_hz(m) for m in mels])
    bins = np.floor((n_fft + 1) * hz / sr).astype(int)
    n_bins = n_fft // 2 + 1
    fb = np.zeros((n_mels, n_bins), dtype=np.float32)
    for m in range(1, n_mels + 1):
        left, center, right = bins[m - 1], bins[m], bins[m + 1]
        if center > left:
            fb[m - 1, left:center] = (np.arange(left, center) - left) / max(1, center - left)
        if right > center:
            fb[m - 1, center:right] = (right - np.arange(center, right)) / max(1, right - center)
    return fb


def compute_log_mel_and_mfcc(
    wav: np.ndarray,
    sr: int = 16000,
    n_fft: int = 512,
    hop_len: int = 160,
    n_mels: int = 24,
    n_mfcc: int = 13,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (log_mel [T, M], mfcc [T, C], power_spec [T, F])."""
    frames = _frame_signal(wav, n_fft, hop_len)
    spec = np.abs(np.fft.rfft(frames, n=n_fft)) ** 2
    fb = _mel_filterbank(sr, n_fft, n_mels=n_mels)
    mel = np.maximum(spec @ fb.T, 1e-10)
    log_mel = np.log(mel).astype(np.float32)
    # Type-II DCT for MFCCs (pure numpy)
    k = np.arange(n_mfcc)[:, None]
    n = np.arange(n_mels)[None, :]
    dct = np.cos(math.pi / n_mels * (n + 0.5) * k).astype(np.float32)
    mfcc = (log_mel @ dct.T).astype(np.float32)
    return log_mel, mfcc, spec.astype(np.float32)


def compute_vad_mask(wav: np.ndarray, sr: int = 16000, hop_ms: float = 10.0) -> tuple[np.ndarray, np.ndarray]:
    """Return (is_speech [T] bool, frame_rms_db [T])."""
    hop = max(1, int(sr * hop_ms / 1000.0))
    frame_len = max(hop * 2, int(sr * 0.025))
    frames = _frame_signal(wav, frame_len, hop)
    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    db = 20.0 * np.log10(rms + 1e-12)
    # Adaptive noise floor + absolute floor
    p15 = float(np.percentile(db, 15))
    p90 = float(np.percentile(db, 90))
    thresh = max(p15 + 8.0, p90 - 26.0, -52.0)
    mask = db > thresh
    # Smooth isolated 1-frame blips
    if len(mask) >= 3:
        smoothed = mask.copy()
        for i in range(1, len(mask) - 1):
            if mask[i - 1] == mask[i + 1]:
                smoothed[i] = mask[i - 1]
        mask = smoothed
    return mask, db


def estimate_f0_and_hnr(wav: np.ndarray, sr: int = 16000) -> dict[str, float]:
    """Estimate F0 pitch stats (Hz + semitone IQR) and HNR (dB). Uses Praat when installed."""
    if _parselmouth is not None and len(wav) >= int(0.15 * sr):
        try:
            snd = _parselmouth.Sound(wav.astype(np.float64), sampling_frequency=float(sr))
            pitch = snd.to_pitch(time_step=0.01, pitch_floor=65.0, pitch_ceiling=480.0)
            vals = pitch.selected_array["frequency"]
            voiced = vals[vals > 0]
            harm = snd.to_harmonicity(time_step=0.01, minimum_pitch=75.0)
            hvals = harm.values[0]
            hvals = hvals[hvals > -100.0]
            f0_med = float(np.median(voiced)) if len(voiced) >= 5 else 0.0
            if len(voiced) >= 5:
                st = 12.0 * np.log2(np.maximum(voiced, 1.0) / max(f0_med, 1.0))
                f0_iqr_st = float(np.percentile(st, 75) - np.percentile(st, 25))
                f0_p90_p10_st = float(np.percentile(st, 90) - np.percentile(st, 10))
            else:
                f0_iqr_st = 0.0
                f0_p90_p10_st = 0.0
            return {
                "backend": "praat",
                "f0_median_hz": round(f0_med, 2),
                "f0_iqr_st": round(f0_iqr_st, 3),
                "f0_p90_p10_st": round(f0_p90_p10_st, 3),
                "voiced_frac": round(float(len(voiced) / max(1, len(vals))), 4),
                "hnr_db": round(float(np.mean(hvals)) if len(hvals) > 0 else 0.0, 3),
            }
        except (RuntimeError, ValueError):
            # Fall back to pure-numpy autocorrelation when Praat fails on short/silent clips.
            _ = None

    # Pure-numpy autocorrelation fallback
    hop = int(sr * 0.01)
    win = int(sr * 0.04)
    frames = _frame_signal(wav, win, hop)
    min_lag = max(1, int(sr / 480.0))
    max_lag = min(win - 1, int(sr / 65.0))
    f0s: list[float] = []
    hnrs: list[float] = []
    for fr in frames:
        energy = float(np.dot(fr, fr))
        if energy < 1e-6:
            continue
        spec = np.fft.rfft(fr, n=win * 2)
        ac = np.fft.irfft(spec * np.conj(spec))[:win]
        ac = ac / max(ac[0], 1e-12)
        seg = ac[min_lag:max_lag]
        if len(seg) == 0:
            continue
        best = int(np.argmax(seg))
        r = float(seg[best])
        if r > 0.35:
            lag = min_lag + best
            f0s.append(sr / lag)
            r_clamped = min(max(r, 1e-4), 0.999)
            hnrs.append(10.0 * math.log10(r_clamped / (1.0 - r_clamped)))
    voiced_arr = np.array(f0s, dtype=np.float32)
    f0_med = float(np.median(voiced_arr)) if len(voiced_arr) >= 5 else 0.0
    if len(voiced_arr) >= 5:
        st = 12.0 * np.log2(np.maximum(voiced_arr, 1.0) / max(f0_med, 1.0))
        f0_iqr_st = float(np.percentile(st, 75) - np.percentile(st, 25))
        f0_p90_p10_st = float(np.percentile(st, 90) - np.percentile(st, 10))
    else:
        f0_iqr_st = 0.0
        f0_p90_p10_st = 0.0
    return {
        "backend": "numpy_autocorr",
        "f0_median_hz": round(f0_med, 2),
        "f0_iqr_st": round(f0_iqr_st, 3),
        "f0_p90_p10_st": round(f0_p90_p10_st, 3),
        "voiced_frac": round(float(len(f0s) / max(1, len(frames))), 4),
        "hnr_db": round(float(np.mean(hnrs)) if hnrs else 0.0, 3),
    }


def compute_loudness_lufs(wav: np.ndarray, sr: int = 16000) -> tuple[float, str]:
    """Compute integrated loudness in LUFS (pyloudnorm) or RMS dBFS fallback."""
    if _pyln is not None and len(wav) >= int(0.45 * sr):
        try:
            meter = _pyln.Meter(sr)
            lufs = float(meter.integrated_loudness(wav.astype(np.float64)))
            if math.isfinite(lufs):
                return lufs, "pyloudnorm:BS1770"
        except (RuntimeError, ValueError):
            # Fall back to pure-numpy autocorrelation when Praat fails on short/silent clips.
            _ = None
    rms = float(np.sqrt(np.mean(wav**2) + 1e-12))
    return 20.0 * math.log10(rms + 1e-12), "numpy:rms_dbfs"


def spectral_speaker_fingerprint(wav: np.ndarray, sr: int = 16000) -> np.ndarray:
    """Fast deterministic speaker+timbre vector (MFCC mean/std + delta mean/std + F0/LTAS).

    Used as the always-available deterministic fallback when neural ECAPA/GE2E
    embeddings are not pre-supplied.
    """
    log_mel, mfcc, _ = compute_log_mel_and_mfcc(wav, sr)
    vad, _ = compute_vad_mask(wav, sr)
    n = min(len(mfcc), len(vad))
    if n == 0:
        return np.zeros(64, dtype=np.float32)
    m = mfcc[:n][vad[:n]] if np.any(vad[:n]) else mfcc[:n]
    lm = log_mel[:n][vad[:n]] if np.any(vad[:n]) else log_mel[:n]
    dm = np.diff(m, axis=0) if len(m) > 1 else np.zeros_like(m)
    feat = np.concatenate(
        [
            m.mean(axis=0),
            m.std(axis=0),
            dm.std(axis=0),
            lm.mean(axis=0),
        ]
    ).astype(np.float32)
    norm = float(np.linalg.norm(feat)) + 1e-8
    return feat / norm


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na < 1e-10 or nb < 1e-10:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def detect_stutter_loops(
    mfcc: np.ndarray,
    vad: np.ndarray | None = None,
    hop_s: float = 0.01,
) -> tuple[float, list[FlaggedSpan]]:
    """Detect AI vocoder/TTS repetition loops via speech-only MFCC self-similarity ridges.

    Excludes c0 (raw loudness) and requires >=75% active speech inside BOTH the
    source and repeated windows so studio silence pauses never false-trigger.
    """
    step = 2  # 50 Hz (20 ms) keeps stutter phase aligned without aliasing
    x = mfcc[::step, 1:] if mfcc.shape[1] > 1 else mfcc[::step]
    dt = hop_s * step
    t_len = len(x)
    v_sub = vad[::step][:t_len].astype(np.float32) if vad is not None else np.ones(t_len, dtype=np.float32)
    min_lag = max(8, round(0.35 / dt))  # >= 0.35s repeat
    max_lag = min(t_len - 8, round(3.0 / dt))
    win = max(8, round(0.45 / dt))  # >= 0.45s sustained match
    if t_len < min_lag + win + 2 or max_lag <= min_lag:
        return 0.0, []

    x_norm = x - x.mean(axis=0, keepdims=True)
    norms = np.linalg.norm(x_norm, axis=1, keepdims=True) + 1e-8
    xn = x_norm / norms
    sim = xn @ xn.T  # [T, T]

    v_csum = np.cumsum(np.insert(v_sub, 0, 0.0))
    win_speech = (v_csum[win:] - v_csum[:-win]) / win  # active speech frac per window

    best_score = 0.0
    best_span: tuple[float, float, float] | None = None
    for lag in range(min_lag, max_lag):
        diag = np.diag(sim, k=lag)
        if len(diag) < win:
            continue
        csum = np.cumsum(np.insert(diag, 0, 0.0))
        ma = (csum[win:] - csum[:-win]) / win
        # Require BOTH windows [i..i+win] and [i+lag..i+lag+win] to be active speech!
        n_w = len(ma)
        valid = (win_speech[:n_w] >= 0.75) & (win_speech[lag : lag + n_w] >= 0.75)
        if not np.any(valid):
            continue
        masked_ma = np.where(valid, ma, -1.0)
        idx = int(np.argmax(masked_ma))
        sc = float(masked_ma[idx])
        if sc > best_score:
            best_score = sc
            t0 = idx * dt
            t1 = (idx + win + lag) * dt
            best_span = (t0, t1, sc)

    spans: list[FlaggedSpan] = []
    if best_span is not None and best_score >= 0.88:
        spans.append(
            FlaggedSpan(
                t0=best_span[0],
                t1=best_span[1],
                score=best_span[2],
                reason=f"Suspected repetition/stutter loop (speech diag cosine={best_span[2]:.3f})",
                gate="A02_studio_signal_and_artifacts",
            )
        )
    return best_score, spans


def estimate_syllable_rate(wav: np.ndarray, sr: int = 16000) -> float:
    """Estimate speaking rate (syllable-nucleus peaks per second of speech)."""
    vad, db = compute_vad_mask(wav, sr)
    speech_s = float(np.sum(vad) * 0.01)
    if speech_s < 0.25 or len(db) < 7:
        return 0.0
    # Smooth dB contour (~50 ms boxcar) and count prominent local maxima
    kernel = np.ones(5, dtype=np.float32) / 5.0
    sm = np.convolve(db, kernel, mode="same")
    peaks = 0
    last_peak = -12
    for i in range(6, len(sm) - 6):
        if not vad[i]:
            continue
        if i - last_peak < 10:  # min 100 ms between syllables
            continue
        if sm[i] > sm[i - 1] and sm[i] >= sm[i + 1] and sm[i] - min(sm[i - 6], sm[i + 6]) >= 2.5:
            peaks += 1
            last_peak = i
    return peaks / speech_s


# ---------------------------------------------------------------------------
# Strictly-indirect triangulation helpers (Audio-FastIso & Audio-FastNat)
# ---------------------------------------------------------------------------


def _tokenize_source(text: str) -> list[str]:
    return re.findall(r"[a-z0-9']+", text.lower())


def _char_ngrams(text: str, n: int = 4) -> Counter[str]:
    s = f" {text.lower().strip()} "
    if len(s) < n:
        return Counter([s])
    return Counter(s[i : i + n] for i in range(len(s) - n + 1))


def _seq_ngrams(seq: list[int], n: int = 3) -> Counter[tuple[int, ...]]:
    if len(seq) < n:
        return Counter([tuple(seq)]) if seq else Counter()
    return Counter(tuple(seq[i : i + n]) for i in range(len(seq) - n + 1))


def _counter_cosine(a: Counter[Any], b: Counter[Any], idf: dict[Any, float] | None = None) -> float:
    if not a or not b:
        return 0.0
    if idf is None:
        dot = sum(v * b[k] for k, v in a.items() if k in b)
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
    else:
        dot = sum((v * idf.get(k, 1.0)) * (b[k] * idf.get(k, 1.0)) for k, v in a.items() if k in b)
        na = math.sqrt(sum((v * idf.get(k, 1.0)) ** 2 for k, v in a.items()))
        nb = math.sqrt(sum((v * idf.get(k, 1.0)) ** 2 for k, v in b.items()))
    return dot / max(na * nb, 1e-12)


def _smooth_bleu_seq(hyp: list[Any], ref: list[Any], max_n: int = 3) -> float:
    """Fast length-calibrated smooth BLEU for both text tokens and discrete audio units."""
    if not hyp or not ref:
        return 0.0
    log_p = 0.0
    for n in range(1, max_n + 1):
        h_ng = Counter(tuple(hyp[i : i + n]) for i in range(max(0, len(hyp) - n + 1)))
        r_ng = Counter(tuple(ref[i : i + n]) for i in range(max(0, len(ref) - n + 1)))
        overlap = sum(min(c, r_ng[g]) for g, c in h_ng.items())
        total = sum(h_ng.values())
        log_p += math.log((overlap + 1.0) / (total + 1.0)) / max_n
    bp = 1.0 if len(hyp) >= len(ref) else math.exp(1.0 - len(ref) / max(1, len(hyp)))
    return bp * math.exp(log_p)


def _spearman(x: list[float], y: list[float]) -> float:
    n = len(x)
    if n < 3:
        return 0.0

    def _ranks(vals: list[float]) -> np.ndarray:
        order = np.argsort(vals)
        ranks = np.empty(n, dtype=np.float64)
        i = 0
        while i < n:
            j = i
            while j + 1 < n and vals[order[j + 1]] == vals[order[i]]:
                j += 1
            avg_r = 0.5 * (i + j)
            for k in range(i, j + 1):
                ranks[order[k]] = avg_r
            i = j + 1
        return ranks

    rx = _ranks(x)
    ry = _ranks(y)
    rx -= rx.mean()
    ry -= ry.mean()
    denom = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(rx, ry) / denom)


def _pearson(x: list[float], y: list[float]) -> float:
    if len(x) < 3:
        return 0.0
    ax = np.asarray(x, dtype=np.float64)
    ay = np.asarray(y, dtype=np.float64)
    ax -= ax.mean()
    ay -= ay.mean()
    denom = float(np.linalg.norm(ax) * np.linalg.norm(ay))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(ax, ay) / denom)


def _dedup_rle(seq: list[int]) -> list[int]:
    out: list[int] = []
    for tok in seq:
        if not out or out[-1] != tok:
            out.append(int(tok))
    return out


# ---------------------------------------------------------------------------
# Reference Narrator & Language Profile (calibrated strictly on Luke / D_L)
# ---------------------------------------------------------------------------


class NarratorReferenceProfile:
    """Reference acoustic + phonotactic + anchor profile fitted strictly on D_L.

    Zero target orthography required. Calibrates all 8 gates to the specific
    narrator, studio room, speaking rate, phonotactics, and source↔target
    triangulation geometry of the language.
    """

    def __init__(self, language: str, vq_k: int = 64) -> None:
        self.language = language
        self.vq_k = vq_k
        self.n_refs: int = 0

        # A01 baselines
        self.speech_rate_mean: float = 4.0
        self.speech_rate_std: float = 1.0
        self.dur_per_char_mean: float = 0.075
        self.dur_per_char_std: float = 0.025

        # A02 baselines
        self.lufs_mean: float = -18.0
        self.lufs_std: float = 3.0
        self.hnr_mean: float = 12.0
        self.hnr_std: float = 3.5

        # A03 narrator identity centroid & clean floor
        self.speaker_backend: str = "deterministic:SpectralMFCC"
        self.speaker_centroid: np.ndarray = np.zeros(64, dtype=np.float32)
        self.speaker_sim_mean: float = 0.85
        self.speaker_sim_std: float = 0.06
        self.speaker_sim_p05: float = 0.72

        # A04 room & prosody baselines
        self.ltas_centroid: np.ndarray = np.zeros(24, dtype=np.float32)
        self.ltas_sim_p05: float = 0.90
        self.f0_median_mean: float = 150.0
        self.f0_median_std: float = 25.0
        self.f0_iqr_mean: float = 3.5
        self.f0_iqr_std: float = 1.2

        # A05 phonotactic acoustic LM (Audio-FastNat)
        self.unit_mode: str = "vq_mfcc"  # "ssl_units" when discrete units provided
        self.vq_centroids: np.ndarray | None = None
        self.uni_counts: Counter[int] = Counter()
        self.bi_counts: Counter[tuple[int, int]] = Counter()
        self.tri_counts: Counter[tuple[int, int, int]] = Counter()
        self.total_units: int = 0
        self.vocab_size: int = 64
        self.nll_mean: float = 3.0
        self.nll_std: float = 0.5
        self.win_nll_mean: float = 3.0
        self.win_nll_std: float = 0.6

        # Optional background multilingual acoustic LM for foreign-leak contrast
        self.bg_bi_counts: Counter[tuple[int, int]] | None = None
        self.bg_uni_counts: Counter[int] | None = None
        self.bg_total_units: int = 0

        # A06 anchor bank for Audio-FastIso strictly-indirect triangulation
        self.anchors: list[dict[str, Any]] = []
        self.src_idf: dict[Any, float] = {}
        self.tgt_idf: dict[Any, float] = {}
        self.iso_spearman_mean: float = 0.25
        self.iso_spearman_std: float = 0.15

    def _fit_vq_codebook(self, mfcc_list: list[np.ndarray], seed: int = 42) -> np.ndarray:
        """Fit a lightweight deterministic k-means acoustic codebook over MFCCs."""
        pooled = np.concatenate([m[::2] for m in mfcc_list if len(m) > 0], axis=0)
        rng = np.random.default_rng(seed)
        if len(pooled) > 12000:
            idx = rng.choice(len(pooled), size=12000, replace=False)
            pooled = pooled[idx]
        k = min(self.vq_k, max(8, len(pooled) // 10))
        centroids = pooled[rng.choice(len(pooled), size=k, replace=False)].copy()
        for _ in range(12):
            dists = ((pooled[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
            labels = dists.argmin(axis=1)
            for c in range(k):
                pts = pooled[labels == c]
                if len(pts) > 0:
                    centroids[c] = pts.mean(axis=0)
        return centroids.astype(np.float32)

    def quantize_audio_to_units(self, wav: np.ndarray, sr: int = 16000, precomputed_units: list[int] | None = None) -> list[int]:
        if self.unit_mode == "ssl_units" and precomputed_units is not None:
            return _dedup_rle([int(u) for u in precomputed_units])
        _, mfcc, _ = compute_log_mel_and_mfcc(wav, sr)
        vad, _ = compute_vad_mask(wav, sr)
        n = min(len(mfcc), len(vad))
        m = mfcc[:n][vad[:n]] if (n > 0 and np.any(vad[:n])) else mfcc[:n]
        if len(m) == 0 or self.vq_centroids is None:
            return []
        # Subsample to 50 Hz (every 2nd 10 ms frame) before RLE dedup
        m_sub = m[::2]
        dists = ((m_sub[:, None, :] - self.vq_centroids[None, :, :]) ** 2).sum(axis=2)
        raw_ids = dists.argmin(axis=1).tolist()
        return _dedup_rle(raw_ids)

    def _unit_nll_trace(self, units: list[int], loo: bool = False) -> list[float]:
        """Smoothed interpolated 3-gram NLL per discrete acoustic unit.

        When ``loo=True``, subtracts the utterance's own n-gram counts so reference
        calibration matches true held-out clean human speech without in-sample bias.
        """
        if not units:
            return []
        v = max(1, self.vocab_size)
        u_self = Counter(units) if loo else None
        b_self = Counter((units[i - 1], units[i]) for i in range(1, len(units))) if loo else None
        t_self = Counter((units[i - 2], units[i - 1], units[i]) for i in range(2, len(units))) if loo else None
        tot_u = max(1, self.total_units - (len(units) if loo else 0))

        nlls: list[float] = []
        alpha_tri = 0.65
        alpha_bi = 0.25
        alpha_uni = 0.10
        for i, tok in enumerate(units):
            c_u = max(0, self.uni_counts.get(tok, 0) - (u_self[tok] if u_self is not None else 0))
            p_uni = (c_u + 0.5) / (tot_u + 0.5 * v)
            if i >= 1:
                prev = units[i - 1]
                c_b = max(0, self.bi_counts.get((prev, tok), 0) - (b_self[(prev, tok)] if b_self is not None else 0))
                c_prev = max(0, self.uni_counts.get(prev, 0) - (u_self[prev] if u_self is not None else 0))
                p_bi = (c_b + 0.2) / (c_prev + 0.2 * v)
            else:
                p_bi = p_uni
            if i >= 2:
                prev2 = (units[i - 2], units[i - 1])
                c_t = max(
                    0,
                    self.tri_counts.get((prev2[0], prev2[1], tok), 0)
                    - (t_self[(prev2[0], prev2[1], tok)] if t_self is not None else 0),
                )
                c_p2 = max(0, self.bi_counts.get(prev2, 0) - (b_self[prev2] if b_self is not None else 0))
                p_tri = (c_t + 0.1) / (c_p2 + 0.1 * v)
            else:
                p_tri = p_bi
            p = alpha_tri * p_tri + alpha_bi * p_bi + alpha_uni * p_uni
            nlls.append(-math.log(max(p, 1e-12)))
        return nlls

    def fit(
        self,
        refs: list[ReferenceClip],
        background_unit_seqs: list[list[int]] | None = None,
        speaker_backend_name: str = "deterministic:SpectralMFCC",
        extra_unit_anchors: list[tuple[str, str, list[int]]] | None = None,
    ) -> NarratorReferenceProfile:
        """Fit all 8-gate calibration distributions strictly from reference clips.

        ``extra_unit_anchors`` optionally adds a full-book pre-tokenized anchor bank
        (e.g. all ~1,050 Luke ``(vref, source_text, speech_bpe_units)`` tuples) into
        A05 (Audio-FastNat) and A06 (Audio-FastIso) without requiring raw WAVs for
        every anchor verse.
        """
        if not refs:
            raise ValueError("Cannot calibrate NarratorReferenceProfile on empty reference list.")
        self.n_refs = len(refs)
        self.speaker_backend = speaker_backend_name

        has_ssl = bool(extra_unit_anchors) or all(r.units is not None and len(r.units) > 0 for r in refs)
        self.unit_mode = "ssl_units" if has_ssl else "vq_mfcc"

        rates: list[float] = []
        dpc: list[float] = []
        lufs_vals: list[float] = []
        hnr_vals: list[float] = []
        spk_embs: list[np.ndarray] = []
        ltas_vecs: list[np.ndarray] = []
        f0_meds: list[float] = []
        f0_iqrs: list[float] = []
        mfcc_speech_all: list[np.ndarray] = []

        for r in refs:
            dur = len(r.wav) / max(1, r.sr)
            rate = estimate_syllable_rate(r.wav, r.sr)
            if rate > 0.5:
                rates.append(rate)
            if r.source_text and len(r.source_text.strip()) >= 10:
                dpc.append(dur / len(r.source_text.strip()))
            lufs, _ = compute_loudness_lufs(r.wav, r.sr)
            if math.isfinite(lufs) and lufs > -70.0:
                lufs_vals.append(lufs)
            pros = estimate_f0_and_hnr(r.wav, r.sr)
            if pros["hnr_db"] > 0:
                hnr_vals.append(pros["hnr_db"])
            if pros["f0_median_hz"] > 0:
                f0_meds.append(pros["f0_median_hz"])
            if pros["f0_iqr_st"] > 0:
                f0_iqrs.append(pros["f0_iqr_st"])

            emb = r.speaker_emb if r.speaker_emb is not None else spectral_speaker_fingerprint(r.wav, r.sr)
            emb = np.asarray(emb, dtype=np.float32)
            emb = emb / (float(np.linalg.norm(emb)) + 1e-8)
            spk_embs.append(emb)

            log_mel, mfcc, _ = compute_log_mel_and_mfcc(r.wav, r.sr)
            vad, _ = compute_vad_mask(r.wav, r.sr)
            n = min(len(log_mel), len(vad))
            lm_sp = log_mel[:n][vad[:n]] if (n > 0 and np.any(vad[:n])) else log_mel[:n]
            m_sp = mfcc[:n][vad[:n]] if (n > 0 and np.any(vad[:n])) else mfcc[:n]
            if len(lm_sp) > 0:
                lv = lm_sp.mean(axis=0)
                lv = lv / (float(np.linalg.norm(lv)) + 1e-8)
                ltas_vecs.append(lv)
            if len(m_sp) > 0:
                mfcc_speech_all.append(m_sp)

        self.speech_rate_mean = float(np.mean(rates)) if rates else 4.0
        self.speech_rate_std = max(0.5, float(np.std(rates))) if len(rates) > 2 else 1.0
        self.dur_per_char_mean = float(np.mean(dpc)) if dpc else 0.075
        self.dur_per_char_std = max(0.015, float(np.std(dpc))) if len(dpc) > 2 else 0.025
        self.lufs_mean = float(np.mean(lufs_vals)) if lufs_vals else -18.0
        self.lufs_std = max(1.5, float(np.std(lufs_vals))) if len(lufs_vals) > 2 else 3.0
        self.hnr_mean = float(np.mean(hnr_vals)) if hnr_vals else 12.0
        self.hnr_std = max(2.0, float(np.std(hnr_vals))) if len(hnr_vals) > 2 else 3.5

        # Speaker identity centroid & clean similarity floor
        centroid = np.mean(np.stack(spk_embs, axis=0), axis=0)
        self.speaker_centroid = (centroid / (float(np.linalg.norm(centroid)) + 1e-8)).astype(np.float32)
        sims = [_cosine(e, self.speaker_centroid) for e in spk_embs]
        self.speaker_sim_mean = float(np.mean(sims))
        self.speaker_sim_std = max(0.02, float(np.std(sims)))
        self.speaker_sim_p05 = float(np.percentile(sims, 5))

        # Room LTAS & prosody baselines
        if ltas_vecs:
            lc = np.mean(np.stack(ltas_vecs, axis=0), axis=0)
            self.ltas_centroid = (lc / (float(np.linalg.norm(lc)) + 1e-8)).astype(np.float32)
            lsims = [_cosine(v, self.ltas_centroid) for v in ltas_vecs]
            self.ltas_sim_p05 = float(np.percentile(lsims, 5))
        self.f0_median_mean = float(np.mean(f0_meds)) if f0_meds else 150.0
        self.f0_median_std = max(12.0, float(np.std(f0_meds))) if len(f0_meds) > 2 else 25.0
        self.f0_iqr_mean = float(np.mean(f0_iqrs)) if f0_iqrs else 3.5
        self.f0_iqr_std = max(0.6, float(np.std(f0_iqrs))) if len(f0_iqrs) > 2 else 1.2

        # Fit VQ codebook if discrete SSL units were not supplied
        if self.unit_mode == "vq_mfcc" and mfcc_speech_all:
            self.vq_centroids = self._fit_vq_codebook(mfcc_speech_all)

        # Fit A05 acoustic 3-gram LM and A06 anchor bank
        ref_units: list[list[int]] = []
        src_df: Counter[Any] = Counter()
        tgt_uni_df: Counter[Any] = Counter()
        tgt_bi_df: Counter[Any] = Counter()
        self.anchors = []

        anchor_items: list[tuple[str, str, list[int]]] = []
        seen_vrefs: set[str] = set()
        if extra_unit_anchors:
            for vref_a, src_a, u_a in extra_unit_anchors:
                if u_a:
                    anchor_items.append((vref_a, src_a, _dedup_rle([int(x) for x in u_a])))
                    seen_vrefs.add(vref_a)
        for r in refs:
            if r.vref in seen_vrefs:
                continue
            u = self.quantize_audio_to_units(r.wav, r.sr, precomputed_units=r.units)
            anchor_items.append((r.vref, r.source_text, u))

        for vref_a, src_a, u in anchor_items:
            ref_units.append(u)
            for i, tok in enumerate(u):
                self.uni_counts[tok] += 1
                self.total_units += 1
                if i >= 1:
                    self.bi_counts[(u[i - 1], tok)] += 1
                if i >= 2:
                    self.tri_counts[(u[i - 2], u[i - 1], tok)] += 1

            s_toks = _tokenize_source(src_a)
            s_ng = _char_ngrams(src_a, 4) if src_a else Counter()
            t_uni = Counter(u)
            t_bi = _seq_ngrams(u, 2)
            for k in s_ng:
                src_df[k] += 1
            for k in t_uni:
                tgt_uni_df[k] += 1
            for k in t_bi:
                tgt_bi_df[k] += 1
            self.anchors.append(
                {
                    "vref": vref_a,
                    "source_text": src_a,
                    "src_toks": s_toks,
                    "src_ng": s_ng,
                    "units": u,
                    "tgt_uni": t_uni,
                    "tgt_ng": t_bi,
                    "n_units": len(u),
                }
            )

        self.vocab_size = max(len(self.uni_counts), self.vq_k if self.unit_mode == "vq_mfcc" else 1024)
        n_docs = max(1, len(self.anchors))
        self.src_idf = {k: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for k, df in src_df.items()}
        self.tgt_uni_idf = {k: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for k, df in tgt_uni_df.items()}
        self.tgt_idf = {k: math.log((n_docs + 1.0) / (df + 1.0)) + 1.0 for k, df in tgt_bi_df.items()}

        # Calibrate clean A05 NLL distribution via exact leave-one-out subtraction
        verse_nlls: list[float] = []
        win_nlls: list[float] = []
        for u in ref_units:
            tr = self._unit_nll_trace(u, loo=len(ref_units) > 2)
            if tr:
                verse_nlls.append(float(np.mean(tr)))
                w = min(12, len(tr))
                cs = np.cumsum(np.insert(tr, 0, 0.0))
                ma = (cs[w:] - cs[:-w]) / w
                win_nlls.append(float(np.max(ma)))
        self.nll_mean = float(np.mean(verse_nlls)) if verse_nlls else 3.0
        self.nll_std = max(0.25, float(np.std(verse_nlls))) if len(verse_nlls) > 2 else 0.5
        self.win_nll_mean = float(np.mean(win_nlls)) if win_nlls else 3.5
        self.win_nll_std = max(0.30, float(np.std(win_nlls))) if len(win_nlls) > 2 else 0.6

        # Optional background multilingual acoustic LM (for foreign-language leak contrast)
        if background_unit_seqs:
            self.bg_uni_counts = Counter()
            self.bg_bi_counts = Counter()
            self.bg_total_units = 0
            for seq in background_unit_seqs:
                dseq = _dedup_rle(seq)
                for i, tok in enumerate(dseq):
                    self.bg_uni_counts[tok] += 1
                    self.bg_total_units += 1
                    if i >= 1:
                        self.bg_bi_counts[(dseq[i - 1], tok)] += 1

        return self


# ---------------------------------------------------------------------------
# The 8-Gate Blind Audio Bible Auditor (A01-A08)
# ---------------------------------------------------------------------------


class AudioBibleQABattery:
    """Runs deterministic blind gates A01-A07 on a verse and A08 on a passage."""

    def __init__(self, profile: NarratorReferenceProfile) -> None:
        self.profile = profile

    # --- A01: VAD, Pacing, & Source-Calibrated Duration ---
    def gate_a01_vad_pacing_and_duration(
        self, wav: np.ndarray, sr: int, source_text: str = ""
    ) -> GateResult:
        dur = len(wav) / max(1, sr)
        vad, _db = compute_vad_mask(wav, sr)
        speech_ratio = float(np.mean(vad)) if len(vad) > 0 else 0.0
        rate = estimate_syllable_rate(wav, sr)
        rate_z = (rate - self.profile.speech_rate_mean) / max(self.profile.speech_rate_std, 0.5)

        # Find longest internal silence gap
        max_sil_s = 0.0
        sil_spans: list[FlaggedSpan] = []
        sp_idx = np.where(vad)[0]
        if len(sp_idx) > 0:
            first_sp, last_sp = int(sp_idx[0]), int(sp_idx[-1])
            cur_start: int | None = None
            for i in range(first_sp, last_sp + 1):
                if not vad[i]:
                    if cur_start is None:
                        cur_start = i
                elif cur_start is not None:
                    gap_s = (i - cur_start) * 0.01
                    max_sil_s = max(max_sil_s, gap_s)
                    if gap_s >= 1.5:
                        sil_spans.append(
                            FlaggedSpan(
                                t0=cur_start * 0.01,
                                t1=i * 0.01,
                                score=gap_s,
                                reason=f"Dead-air gap ({gap_s:.2f}s)",
                                gate="A01_vad_pacing_and_duration",
                            )
                        )
                    cur_start = None

        # Edge cut check (high energy in very first/last 15 ms -> clipped utterance boundary)
        edge_samples = max(1, int(0.015 * sr))
        start_db = float(20.0 * math.log10(float(np.sqrt(np.mean(wav[:edge_samples] ** 2))) + 1e-12))
        end_db = float(20.0 * math.log10(float(np.sqrt(np.mean(wav[-edge_samples:] ** 2))) + 1e-12))

        dur_ratio = None
        dur_z = 0.0
        if source_text and len(source_text.strip()) >= 10:
            expected_dur = len(source_text.strip()) * self.profile.dur_per_char_mean
            dur_ratio = dur / max(expected_dur, 0.5)
            dpc = dur / len(source_text.strip())
            dur_z = (dpc - self.profile.dur_per_char_mean) / max(self.profile.dur_per_char_std, 0.015)

        findings: list[str] = []
        verdict = "PASS"
        if dur < 0.6 or speech_ratio < 0.18:
            verdict = "FAIL"
            findings.append(f"Empty or mostly silent clip (dur={dur:.2f}s, speech_ratio={speech_ratio:.2f})")
        if dur_ratio is not None and (dur_ratio < 0.48 or dur_ratio > 2.35):
            verdict = "FAIL"
            findings.append(
                f"Duration mismatch vs source length (ratio={dur_ratio:.2f}x, z={dur_z:+.2f}) — suspected truncation or runaway generation"
            )
        elif dur_ratio is not None and (dur_ratio < 0.62 or dur_ratio > 1.85):
            if verdict == "PASS":
                verdict = "WARN"
            findings.append(f"Borderline duration ratio ({dur_ratio:.2f}x vs Luke baseline)")
        if max_sil_s >= 3.2:
            verdict = "FAIL"
            findings.append(f"Long internal dead air ({max_sil_s:.2f}s)")
        elif max_sil_s >= 2.2 and verdict == "PASS":
            verdict = "WARN"
            findings.append(f"Long pause ({max_sil_s:.2f}s)")
        if abs(rate_z) > 3.2:
            if verdict == "PASS":
                verdict = "WARN"
            findings.append(f"Speaking rate anomaly ({rate:.2f} syl/s, z={rate_z:+.2f})")

        return GateResult(
            gate="A01_vad_pacing_and_duration",
            verdict=verdict,
            model="deterministic:EnergyVAD+NucleusRate",
            metrics={
                "duration_s": round(dur, 3),
                "speech_ratio": round(speech_ratio, 3),
                "syllable_rate_hz": round(rate, 2),
                "rate_z": round(rate_z, 2),
                "max_internal_silence_s": round(max_sil_s, 3),
                "start_edge_db": round(start_db, 1),
                "end_edge_db": round(end_db, 1),
                "dur_vs_source_ratio": round(dur_ratio, 3) if dur_ratio is not None else None,
                "dur_per_char_z": round(dur_z, 2) if dur_ratio is not None else None,
            },
            findings=findings,
            flagged_spans=sil_spans,
        )

    # --- A02: Studio Signal, Loudness, Clipping, HNR, & Stutter Loops ---
    def gate_a02_studio_signal_and_artifacts(self, wav: np.ndarray, sr: int) -> GateResult:
        lufs, lufs_model = compute_loudness_lufs(wav, sr)
        lufs_delta = lufs - self.profile.lufs_mean
        peak = float(np.max(np.abs(wav))) if len(wav) > 0 else 0.0
        peak_dbfs = 20.0 * math.log10(max(peak, 1e-12))
        clip_frac = float(np.mean(np.abs(wav) >= 0.985)) if len(wav) > 0 else 0.0
        dc_offset = float(np.mean(wav)) if len(wav) > 0 else 0.0

        vad, db = compute_vad_mask(wav, sr)
        sp_db = float(np.percentile(db[vad], 80)) if np.any(vad) else -60.0
        ns_db = float(np.percentile(db[~vad], 30)) if np.any(~vad) else float(np.percentile(db, 10))
        snr_est_db = sp_db - ns_db

        pros = estimate_f0_and_hnr(wav, sr)
        hnr_db = float(pros["hnr_db"])
        hnr_z = (hnr_db - self.profile.hnr_mean) / max(self.profile.hnr_std, 2.0)

        _, mfcc, spec = compute_log_mel_and_mfcc(wav, sr)
        # High-frequency spectral flatness (catches metallic vocoder buzz / white noise)
        hf_spec = np.maximum(spec[:, spec.shape[1] // 2 :], 1e-12)
        geom = np.exp(np.mean(np.log(hf_spec), axis=1))
        arith = np.mean(hf_spec, axis=1)
        hf_flatness = float(np.mean(geom / np.maximum(arith, 1e-12)))

        loop_sim, loop_spans = detect_stutter_loops(mfcc, vad=vad)

        findings: list[str] = []
        verdict = "PASS"
        if clip_frac >= 0.005:
            verdict = "FAIL"
            findings.append(f"Hard clipping detected (peak={peak_dbfs:.2f} dBFS, clipped={clip_frac*100:.2f}%)")
        if abs(lufs_delta) >= 7.5:
            verdict = "FAIL"
            findings.append(f"Loudness off-spec ({lufs:.1f} LUFS, delta={lufs_delta:+.1f} dB vs studio baseline)")
        elif abs(lufs_delta) >= 4.5 and verdict == "PASS":
            verdict = "WARN"
            findings.append(f"Loudness drift ({lufs:.1f} LUFS, delta={lufs_delta:+.1f} dB)")
        if snr_est_db < 12.0:
            verdict = "FAIL"
            findings.append(f"High noise floor / low SNR ({snr_est_db:.1f} dB)")
        if hnr_z < -2.8:
            verdict = "FAIL"
            findings.append(f"Degraded harmonicity / vocoder roughness (HNR={hnr_db:.1f} dB, z={hnr_z:+.2f})")
        if loop_sim >= 0.92:
            verdict = "FAIL"
            findings.append(f"Neural stutter/repetition loop detected (speech self-sim={loop_sim:.3f})")
        elif loop_sim >= 0.88 and verdict == "PASS":
            verdict = "WARN"
            findings.append(f"Possible repeated phrase loop (speech self-sim={loop_sim:.3f})")

        return GateResult(
            gate="A02_studio_signal_and_artifacts",
            verdict=verdict,
            model=f"deterministic:{lufs_model}+{pros['backend']}+LoopSSM",
            metrics={
                "lufs": round(lufs, 2),
                "lufs_delta_vs_ref": round(lufs_delta, 2),
                "peak_dbfs": round(peak_dbfs, 2),
                "clip_frac": round(clip_frac, 5),
                "dc_offset": round(dc_offset, 5),
                "snr_est_db": round(snr_est_db, 2),
                "hnr_db": round(hnr_db, 2),
                "hnr_z": round(hnr_z, 2),
                "hf_spectral_flatness": round(hf_flatness, 4),
                "max_loop_sim": round(loop_sim, 4),
            },
            findings=findings,
            flagged_spans=loop_spans,
        )

    # --- A03: Expected Narrator Voice Identity + Uninvited Speaker Check ---
    def gate_a03_narrator_voice_identity(
        self,
        wav: np.ndarray,
        sr: int,
        speaker_emb: np.ndarray | None = None,
        window_speaker_embs: list[tuple[float, float, np.ndarray]] | None = None,
    ) -> GateResult:
        emb = speaker_emb if speaker_emb is not None else spectral_speaker_fingerprint(wav, sr)
        emb = np.asarray(emb, dtype=np.float32)
        sim = _cosine(emb, self.profile.speaker_centroid)
        sim_z = (sim - self.profile.speaker_sim_mean) / max(self.profile.speaker_sim_std, 0.02)

        # Sliding-window "uninvited speaker" check (detects mid-verse voice swaps!)
        min_win_sim = sim
        uninvited_spans: list[FlaggedSpan] = []
        win_floor = self.profile.speaker_sim_p05 - 0.08
        if window_speaker_embs is not None:
            for t0, t1, wemb in window_speaker_embs:
                ws = _cosine(np.asarray(wemb, dtype=np.float32), self.profile.speaker_centroid)
                min_win_sim = min(min_win_sim, ws)
                if ws < win_floor:
                    uninvited_spans.append(
                        FlaggedSpan(
                            t0=t0,
                            t1=t1,
                            score=ws,
                            reason=f"Uninvited speaker / voice drift (sim={ws:.3f} < {win_floor:.3f})",
                            gate="A03_narrator_voice_identity",
                        )
                    )
        elif speaker_emb is None:
            # Pure-numpy sliding 1.5s windows
            win_n = int(1.5 * sr)
            hop_n = int(0.75 * sr)
            if len(wav) >= win_n + hop_n:
                for start in range(0, len(wav) - win_n + 1, hop_n):
                    seg = wav[start : start + win_n]
                    if float(np.sqrt(np.mean(seg**2))) < 0.005:
                        continue
                    wemb = spectral_speaker_fingerprint(seg, sr)
                    ws = _cosine(wemb, self.profile.speaker_centroid)
                    min_win_sim = min(min_win_sim, ws)
                    if ws < win_floor:
                        uninvited_spans.append(
                            FlaggedSpan(
                                t0=start / sr,
                                t1=(start + win_n) / sr,
                                score=ws,
                                reason=f"Local timbre/speaker shift (sim={ws:.3f} < {win_floor:.3f})",
                                gate="A03_narrator_voice_identity",
                            )
                        )

        fail_thresh = self.profile.speaker_sim_p05 - 0.06
        warn_thresh = self.profile.speaker_sim_p05 - 0.02
        findings: list[str] = []
        verdict = "PASS"
        if sim < fail_thresh:
            verdict = "FAIL"
            findings.append(
                f"Narrator voice mismatch (sim={sim:.3f} < floor {fail_thresh:.3f}, z={sim_z:+.2f}) — sounds like a different speaker"
            )
        elif sim < warn_thresh:
            verdict = "WARN"
            findings.append(f"Borderline narrator similarity (sim={sim:.3f}, z={sim_z:+.2f})")
        if uninvited_spans and verdict == "PASS":
            verdict = "WARN"
            findings.append(f"{len(uninvited_spans)} local window(s) drifted from narrator voice centroid")

        return GateResult(
            gate="A03_narrator_voice_identity",
            verdict=verdict,
            model=self.profile.speaker_backend,
            metrics={
                "narrator_sim": round(sim, 4),
                "narrator_sim_z": round(sim_z, 2),
                "clean_p05_floor": round(self.profile.speaker_sim_p05, 4),
                "min_window_sim": round(min_win_sim, 4),
                "uninvited_window_hits": len(uninvited_spans),
            },
            findings=findings,
            flagged_spans=uninvited_spans[:5],
        )

    # --- A04: Acoustic Room Lock & Prosodic Contour ---
    def gate_a04_acoustic_room_and_prosody_lock(self, wav: np.ndarray, sr: int) -> GateResult:
        log_mel, _, _ = compute_log_mel_and_mfcc(wav, sr)
        vad, _ = compute_vad_mask(wav, sr)
        n = min(len(log_mel), len(vad))
        lm_sp = log_mel[:n][vad[:n]] if (n > 0 and np.any(vad[:n])) else log_mel[:n]
        if len(lm_sp) > 0:
            lv = lm_sp.mean(axis=0)
            lv = lv / (float(np.linalg.norm(lv)) + 1e-8)
            ltas_sim = _cosine(lv, self.profile.ltas_centroid)
        else:
            ltas_sim = 0.0

        pros = estimate_f0_and_hnr(wav, sr)
        f0_med = float(pros["f0_median_hz"])
        f0_iqr = float(pros["f0_iqr_st"])
        f0_z = (f0_med - self.profile.f0_median_mean) / max(self.profile.f0_median_std, 12.0) if f0_med > 0 else -5.0
        iqr_z = (f0_iqr - self.profile.f0_iqr_mean) / max(self.profile.f0_iqr_std, 0.6)

        findings: list[str] = []
        verdict = "PASS"
        ltas_fail = self.profile.ltas_sim_p05 - 0.045
        ltas_warn = self.profile.ltas_sim_p05 - 0.015
        if ltas_sim < ltas_fail:
            verdict = "FAIL"
            findings.append(f"Room/EQ spectral lock drifted (LTAS cosine={ltas_sim:.4f} < {ltas_fail:.4f})")
        elif ltas_sim < ltas_warn:
            verdict = "WARN"
            findings.append(f"Mild room/EQ tilt drift (LTAS cosine={ltas_sim:.4f})")

        if f0_med <= 0 or abs(f0_z) > 3.2:
            verdict = "FAIL"
            findings.append(f"Pitch register mismatch (F0={f0_med:.1f} Hz vs ref {self.profile.f0_median_mean:.1f} Hz, z={f0_z:+.2f})")
        if f0_iqr < 0.75 or iqr_z < -2.4:
            verdict = "FAIL"
            findings.append(f"Robotic / flat monotone prosody (F0 IQR={f0_iqr:.2f} st, z={iqr_z:+.2f})")

        return GateResult(
            gate="A04_acoustic_room_and_prosody_lock",
            verdict=verdict,
            model=f"deterministic:LTAS24+{pros['backend']}",
            metrics={
                "ltas_cosine": round(ltas_sim, 4),
                "ltas_p05_floor": round(self.profile.ltas_sim_p05, 4),
                "f0_median_hz": f0_med,
                "f0_median_z": round(f0_z, 2),
                "f0_iqr_st": f0_iqr,
                "f0_iqr_z": round(iqr_z, 2),
                "voiced_frac": pros["voiced_frac"],
            },
            findings=findings,
        )

    # --- A05: Audio-FastNat — Phonotactic Nativeness & Foreign-Word Leak ---
    def gate_a05_phonotactic_nativeness_and_foreign_leak(
        self,
        wav: np.ndarray,
        sr: int,
        units: list[int] | None = None,
    ) -> GateResult:
        dur = len(wav) / max(1, sr)
        u = self.profile.quantize_audio_to_units(wav, sr, precomputed_units=units)
        tr = self.profile._unit_nll_trace(u)
        if not tr:
            return GateResult(
                gate="A05_phonotactic_nativeness_and_foreign_leak",
                verdict="FAIL",
                model=f"deterministic:AudioFastNat({self.profile.unit_mode})",
                metrics={"n_units": 0},
                findings=["Zero acoustic units extracted"],
            )

        mean_nll = float(np.mean(tr))
        nat_z = (mean_nll - self.profile.nll_mean) / max(self.profile.nll_std, 0.25)

        w = min(12, len(tr))
        cs = np.cumsum(np.insert(tr, 0, 0.0))
        ma = (cs[w:] - cs[:-w]) / w
        max_idx = int(np.argmax(ma))
        max_win_nll = float(ma[max_idx])
        max_span_z = (max_win_nll - self.profile.win_nll_mean) / max(self.profile.win_nll_std, 0.30)

        # Optional cross-language background contrast (foreign-word leak delta)
        leak_delta: float | None = None
        if self.profile.bg_uni_counts is not None and self.profile.bg_bi_counts is not None:
            v = max(1, self.profile.vocab_size)
            bg_nlls: list[float] = []
            for i, tok in enumerate(u):
                p_uni = (self.profile.bg_uni_counts.get(tok, 0) + 0.5) / (self.profile.bg_total_units + 0.5 * v)
                if i >= 1:
                    prev = u[i - 1]
                    p_bi = (self.profile.bg_bi_counts.get((prev, tok), 0) + 0.2) / (
                        self.profile.bg_uni_counts.get(prev, 0) + 0.2 * v
                    )
                else:
                    p_bi = p_uni
                bg_nlls.append(-math.log(max(0.7 * p_bi + 0.3 * p_uni, 1e-12)))
            # Positive leak_delta = target LM is MORE surprised than multilingual background!
            leak_delta = mean_nll - float(np.mean(bg_nlls))

        flagged: list[FlaggedSpan] = []
        if max_span_z >= 2.2:
            t0 = (max_idx / max(1, len(tr))) * dur
            t1 = min(dur, ((max_idx + w) / max(1, len(tr))) * dur)
            flagged.append(
                FlaggedSpan(
                    t0=t0,
                    t1=t1,
                    score=max_span_z,
                    reason=f"High phonotactic surprisal / possible foreign-word splice (z={max_span_z:+.2f})",
                    gate="A05_phonotactic_nativeness_and_foreign_leak",
                )
            )

        findings: list[str] = []
        verdict = "PASS"
        if nat_z >= 2.8 or max_span_z >= 3.0:
            verdict = "FAIL"
            findings.append(
                f"Non-native phonotactics or foreign-word leak (mean_z={nat_z:+.2f}, max_span_z={max_span_z:+.2f})"
            )
        elif nat_z >= 1.8 or max_span_z >= 2.2:
            verdict = "WARN"
            findings.append(f"Localized phonotactic anomaly (mean_z={nat_z:+.2f}, max_span_z={max_span_z:+.2f})")

        return GateResult(
            gate="A05_phonotactic_nativeness_and_foreign_leak",
            verdict=verdict,
            model=f"deterministic:AudioFastNat3gram({self.profile.unit_mode})",
            metrics={
                "n_units": len(u),
                "mean_nll": round(mean_nll, 4),
                "nativeness_z": round(nat_z, 2),
                "max_span_z": round(max_span_z, 2),
                "foreign_leak_delta": round(leak_delta, 4) if leak_delta is not None else None,
            },
            findings=findings,
            flagged_spans=flagged,
        )

    # --- A06: Audio-FastIso — Strictly-Indirect Source↔Target Triangulation ---
    def gate_a06_blind_indirect_triangulation(
        self,
        wav: np.ndarray,
        sr: int,
        source_text: str = "",
        units: list[int] | None = None,
        k_top: int = 12,
        k_contrast: int = 4,
    ) -> GateResult:
        """Profile hypothesis audio against matched Luke anchors and compare the
        target-to-target similarity array against the source-to-source similarity array.

        Never compares source text directly to target audio; completely magnitude-
        insensitive and word-order-agnostic.
        """
        if not source_text or len(self.profile.anchors) < 8:
            return GateResult(
                gate="A06_blind_indirect_triangulation",
                verdict="SKIP",
                model="deterministic:AudioFastIso(S-policy|Spearman)",
                metrics={"reason": "Missing source text or insufficient anchor bank"},
            )

        u = self.profile.quantize_audio_to_units(wav, sr, precomputed_units=units)
        s_toks = _tokenize_source(source_text)
        s_ng = _char_ngrams(source_text, 4)
        t_uni = Counter(u)
        t_ng = _seq_ngrams(u, 2)

        # Score all reference anchors purely on the SOURCE side (S policy)
        scored: list[tuple[float, int]] = []
        for idx, anc in enumerate(self.profile.anchors):
            if not anc["src_toks"]:
                continue
            s_cos = _counter_cosine(s_ng, anc["src_ng"], self.profile.src_idf)
            s_bleu = _smooth_bleu_seq(s_toks, anc["src_toks"], max_n=2)
            s_len_sim = min(len(s_toks), len(anc["src_toks"])) / max(1, max(len(s_toks), len(anc["src_toks"])))
            s_sim = 0.50 * s_cos + 0.35 * s_bleu + 0.15 * s_len_sim
            scored.append((s_sim, idx))
        scored.sort(key=lambda x: x[0], reverse=True)
        if len(scored) < 6:
            return GateResult(
                gate="A06_blind_indirect_triangulation",
                verdict="SKIP",
                model="deterministic:AudioFastIso(S-policy|Spearman)",
                metrics={"reason": "Too few anchors with source text"},
            )

        # Select top-K nearest source anchors + K_contrast distant anchors (for dynamic range!)
        top_part = scored[:k_top]
        step = max(1, (len(scored) - k_top) // max(1, k_contrast))
        contrast_part = scored[k_top::step][:k_contrast]
        chosen = top_part + contrast_part

        v_s: list[float] = []
        v_t: list[float] = []
        uni_idf = getattr(self.profile, "tgt_uni_idf", None)
        for s_sim, idx in chosen:
            anc = self.profile.anchors[idx]
            t_u_cos = _counter_cosine(t_uni, anc["tgt_uni"], uni_idf)
            t_b_cos = _counter_cosine(t_ng, anc["tgt_ng"], self.profile.tgt_idf)
            t_len_sim = min(len(u), anc["n_units"]) / max(1, max(len(u), anc["n_units"]))
            t_sim = 0.45 * t_u_cos + 0.35 * t_b_cos + 0.20 * t_len_sim
            v_s.append(s_sim)
            v_t.append(t_sim)

        rho = _spearman(v_s, v_t)
        r = _pearson(v_s, v_t)
        top_mean_t = float(np.mean(v_t[: min(4, len(v_t))]))
        con_mean_t = float(np.mean(v_t[-min(k_contrast, len(v_t)) :]))
        top_vs_contrast_lift = top_mean_t - con_mean_t

        findings: list[str] = []
        verdict = "PASS"
        if rho < -0.25 and top_vs_contrast_lift <= -0.02:
            verdict = "FAIL"
            findings.append(
                f"Source↔Target acoustic triangulation mismatch (Spearman={rho:+.3f}, lift={top_vs_contrast_lift:+.4f}) — suspected wrong verse or semantic drift"
            )
        elif rho < -0.05 and top_vs_contrast_lift < 0.0:
            verdict = "WARN"
            findings.append(
                f"Weak indirect acoustic triangulation (Spearman={rho:+.3f}, lift={top_vs_contrast_lift:+.4f})"
            )

        return GateResult(
            gate="A06_blind_indirect_triangulation",
            verdict=verdict,
            model=f"deterministic:AudioFastIso({self.profile.unit_mode}|Spearman+Lift)",
            metrics={
                "n_anchors": len(chosen),
                "iso_spearman": round(rho, 4),
                "iso_pearson": round(r, 4),
                "top_anchor_sim": round(top_mean_t, 4),
                "contrast_anchor_sim": round(con_mean_t, 4),
                "top_vs_contrast_lift": round(top_vs_contrast_lift, 4),
            },
            findings=findings,
        )

    # --- A07: Zoomed Span Audit & Pronunciation/OOV Check ---
    def gate_a07_zoomed_span_audit(
        self,
        flagged_spans: list[FlaggedSpan],
        asr_text: str | None = None,
        reference_target_text: str | None = None,
        asr_chrf: float | None = None,
        source_text: str = "",
    ) -> GateResult:
        """Audit zoomed defect spans + optional blind ASR concordance (for Davar TTS mode)."""
        metrics: dict[str, Any] = {
            "zoomed_crops_audited": len(flagged_spans),
            "asr_available": asr_text is not None,
        }
        findings: list[str] = []
        verdict = "PASS"

        if asr_text is not None and reference_target_text is not None and asr_chrf is not None:
            metrics["blind_asr_chrf"] = round(float(asr_chrf), 2)
            if asr_chrf < 25.0:
                verdict = "FAIL"
                findings.append(f"Blind ASR pronunciation concordance too low (chrF++={asr_chrf:.1f})")
            elif asr_chrf < 45.0:
                verdict = "WARN"
                findings.append(f"Moderate pronunciation divergence in blind ASR (chrF++={asr_chrf:.1f})")

        if flagged_spans:
            metrics["worst_span"] = flagged_spans[0].to_dict()
            if len(flagged_spans) >= 2 and verdict == "PASS":
                verdict = "WARN"
                findings.append(f"{len(flagged_spans)} zoomed spans flagged for human/Golden-Path review")

        # Identify high-TF-IDF / rare source concepts (OOV / elicitation candidates)
        if source_text and self.profile.anchors:
            toks = _tokenize_source(source_text)
            seen_src = {t for anc in self.profile.anchors for t in anc["src_toks"]}
            unseen = sorted({t for t in toks if len(t) >= 4 and t not in seen_src})
            metrics["unseen_source_concepts"] = unseen[:8]
            metrics["n_unseen_source_concepts"] = len(unseen)

        return GateResult(
            gate="A07_zoomed_span_pronunciation_and_oov_audit",
            verdict=verdict,
            model="deterministic:ZoomCrop+EpistemicOOV" + ("+MMS1B" if asr_text is not None else ""),
            metrics=metrics,
            findings=findings,
            flagged_spans=flagged_spans[:5],
        )

    # --- Full Verse Audit (A01-A07) ---
    def audit_verse(
        self,
        item_id: str,
        vref: str,
        track: str,
        wav: np.ndarray,
        sr: int = 16000,
        source_text: str = "",
        units: list[int] | None = None,
        speaker_emb: np.ndarray | None = None,
        window_speaker_embs: list[tuple[float, float, np.ndarray]] | None = None,
        asr_text: str | None = None,
        reference_target_text: str | None = None,
        asr_chrf: float | None = None,
    ) -> VerseAuditReport:
        g1 = self.gate_a01_vad_pacing_and_duration(wav, sr, source_text=source_text)
        g2 = self.gate_a02_studio_signal_and_artifacts(wav, sr)
        g3 = self.gate_a03_narrator_voice_identity(
            wav, sr, speaker_emb=speaker_emb, window_speaker_embs=window_speaker_embs
        )
        g4 = self.gate_a04_acoustic_room_and_prosody_lock(wav, sr)
        g5 = self.gate_a05_phonotactic_nativeness_and_foreign_leak(wav, sr, units=units)
        g6 = self.gate_a06_blind_indirect_triangulation(wav, sr, source_text=source_text, units=units)

        all_spans = sorted(
            g1.flagged_spans + g2.flagged_spans + g3.flagged_spans + g4.flagged_spans + g5.flagged_spans,
            key=lambda s: s.t0,
        )
        g7 = self.gate_a07_zoomed_span_audit(
            flagged_spans=all_spans,
            asr_text=asr_text,
            reference_target_text=reference_target_text,
            asr_chrf=asr_chrf,
            source_text=source_text,
        )

        gates = [g1, g2, g3, g4, g5, g6, g7]
        active = [g for g in gates if g.verdict != "SKIP"]
        pass_count = sum(1 for g in active if g.verdict == "PASS")
        if any(g.verdict == "FAIL" for g in active):
            overall = "FAIL"
        elif any(g.verdict == "WARN" for g in active):
            overall = "WARN"
        else:
            overall = "PASS"

        return VerseAuditReport(
            item_id=item_id,
            vref=vref,
            track=track,
            language=self.profile.language,
            duration_s=len(wav) / max(1, sr),
            overall_verdict=overall,
            pass_count=pass_count,
            total_gates=len(active),
            gates=gates,
            flagged_spans=all_spans,
        )

    # --- A08: Passage / Chapter Macro Drift ---
    def gate_a08_passage_macro_drift(self, reports: list[VerseAuditReport], unit_seqs: list[list[int]] | None = None) -> GateResult:
        """Chapter-level stability & acoustic Heaps' law diversity audit."""
        if len(reports) < 3:
            return GateResult(
                gate="A08_passage_macro_drift",
                verdict="SKIP",
                model="deterministic:ChapterMacroDrift",
                metrics={"n_verses": len(reports)},
            )

        lufs_series: list[float] = []
        spk_series: list[float] = []
        iso_series: list[float] = []
        nat_series: list[float] = []
        for rep in reports:
            gmap = {g.gate: g for g in rep.gates}
            if "lufs" in gmap["A02_studio_signal_and_artifacts"].metrics:
                lufs_series.append(float(gmap["A02_studio_signal_and_artifacts"].metrics["lufs"]))
            if "narrator_sim" in gmap["A03_narrator_voice_identity"].metrics:
                spk_series.append(float(gmap["A03_narrator_voice_identity"].metrics["narrator_sim"]))
            if "iso_spearman" in gmap["A06_blind_indirect_triangulation"].metrics:
                iso_series.append(float(gmap["A06_blind_indirect_triangulation"].metrics["iso_spearman"]))
            if "nativeness_z" in gmap["A05_phonotactic_nativeness_and_foreign_leak"].metrics:
                nat_series.append(float(gmap["A05_phonotactic_nativeness_and_foreign_leak"].metrics["nativeness_z"]))

        lufs_std = float(np.std(lufs_series)) if lufs_series else 0.0
        spk_slope = 0.0
        if len(spk_series) >= 4:
            x = np.arange(len(spk_series), dtype=np.float64)
            spk_slope = float(np.polyfit(x, spk_series, 1)[0])

        # Acoustic 3-gram type-token ratio (catches vocabulary/codec collapse across chapter)
        ttr_3gram = None
        if unit_seqs:
            all_3: list[tuple[int, int, int]] = []
            for seq in unit_seqs:
                d = _dedup_rle(seq)
                for i in range(len(d) - 2):
                    all_3.append((d[i], d[i + 1], d[i + 2]))
            if all_3:
                ttr_3gram = len(set(all_3)) / len(all_3)

        fail_rate = sum(1 for r in reports if r.overall_verdict == "FAIL") / len(reports)
        findings: list[str] = []
        verdict = "PASS"
        if lufs_std > 3.5:
            verdict = "FAIL"
            findings.append(f"Inconsistent chapter loudness (LUFS std={lufs_std:.2f} dB)")
        if spk_slope < -0.008:
            verdict = "FAIL"
            findings.append(f"Progressive narrator voice drift across chapter (slope={spk_slope:+.4f}/verse)")
        if ttr_3gram is not None and ttr_3gram < 0.25:
            verdict = "FAIL"
            findings.append(f"Chapter-wide acoustic diversity collapse (3-gram TTR={ttr_3gram:.3f})")
        if fail_rate > 0.35 and verdict == "PASS":
            verdict = "WARN"
            findings.append(f"High verse-level failure rate across passage ({fail_rate*100:.1f}%)")

        return GateResult(
            gate="A08_passage_macro_drift",
            verdict=verdict,
            model="deterministic:ChapterMacroDrift+Heaps3gram",
            metrics={
                "n_verses": len(reports),
                "verse_fail_rate": round(fail_rate, 3),
                "chapter_lufs_std": round(lufs_std, 2),
                "narrator_sim_slope": round(spk_slope, 5),
                "mean_iso_spearman": round(float(np.mean(iso_series)), 4) if iso_series else None,
                "mean_nativeness_z": round(float(np.mean(nat_series)), 2) if nat_series else None,
                "acoustic_3gram_ttr": round(ttr_3gram, 4) if ttr_3gram is not None else None,
            },
            findings=findings,
        )


# ---------------------------------------------------------------------------
# Deterministic 8-Corruption Adversarial Gauntlet Generator
# ---------------------------------------------------------------------------


def apply_synthetic_corruption(
    wav: np.ndarray,
    sr: int,
    kind: str,
    donor_wav: np.ndarray | None = None,
    seed: int = 42,
) -> np.ndarray:
    """Apply a realistic controlled corruption to a clean human studio Bible verse.

    Supported kinds:
      - C1_omit_half: truncates final 55% of verse
      - C2_verse_swap: replaces entire verse with donor_wav from SAME narrator
      - C3_foreign_splice: splices 1.5s of foreign-language donor_wav mid-verse
      - C4_speaker_swap: replaces verse with different-speaker donor_wav (or formant-shifted voice)
      - C5_room_reverb_noise: applies synthetic bathroom reverb + pink/white room hiss
      - C6_stutter_loop: repeats an interior 0.7s phrase 3x (neural codec/TTS stutter)
      - C7_monotone_robot: metallic ring-modulation + flattened envelope buzz
      - C8_clipping_gain: +14 dB overdrive hard clipping
    """
    rng = np.random.default_rng(seed)
    x = np.asarray(wav, dtype=np.float32).copy()
    n = len(x)

    if kind == "C1_omit_half":
        return x[: max(int(0.4 * sr), int(0.42 * n))]

    if kind == "C2_verse_swap":
        if donor_wav is not None and len(donor_wav) > 0:
            return np.asarray(donor_wav, dtype=np.float32).copy()
        return x[::-1].copy()

    if kind == "C3_foreign_splice":
        if donor_wav is not None and len(donor_wav) >= int(0.8 * sr):
            seg_len = min(int(1.6 * sr), len(donor_wav))
            start_d = int(rng.integers(0, max(1, len(donor_wav) - seg_len + 1)))
            splice = np.asarray(donor_wav[start_d : start_d + seg_len], dtype=np.float32).copy()
            # Match RMS so loudness gate alone doesn't cheat!
            rms_x = float(np.sqrt(np.mean(x**2) + 1e-10))
            rms_s = float(np.sqrt(np.mean(splice**2) + 1e-10))
            splice = splice * (rms_x / rms_s)
            mid = n // 2
            left = x[: max(0, mid - seg_len // 2)]
            right = x[min(n, mid + seg_len // 2) :]
            return np.concatenate([left, splice, right]).astype(np.float32)
        return x

    if kind == "C4_speaker_swap":
        if donor_wav is not None and len(donor_wav) > 0:
            d = np.asarray(donor_wav, dtype=np.float32).copy()
            rms_x = float(np.sqrt(np.mean(x**2) + 1e-10))
            rms_d = float(np.sqrt(np.mean(d**2) + 1e-10))
            return (d * (rms_x / rms_d)).astype(np.float32)
        # Fallback: pitch/formant resample shift by 1.35x
        idx = np.linspace(0, n - 1, int(n / 1.35))
        return np.interp(idx, np.arange(n), x).astype(np.float32)

    if kind == "C5_room_reverb_noise":
        ir_len = int(0.35 * sr)
        t = np.arange(ir_len, dtype=np.float32) / sr
        ir = rng.normal(0.0, 1.0, size=ir_len).astype(np.float32) * np.exp(-9.0 * t)
        ir[0] = 1.0
        ir = ir / (float(np.linalg.norm(ir)) + 1e-8)
        rev = np.convolve(x, ir, mode="full")[:n]
        noise = rng.normal(0.0, 0.045, size=n).astype(np.float32)
        return np.clip(0.8 * rev + noise, -0.95, 0.95).astype(np.float32)

    if kind == "C6_stutter_loop":
        seg_len = min(int(0.65 * sr), max(int(0.25 * sr), n // 4))
        s0 = min(max(0, n // 3), max(0, n - seg_len))
        chunk = x[s0 : s0 + seg_len]
        return np.concatenate([x[:s0], chunk, chunk, chunk, x[s0 + seg_len :]]).astype(np.float32)

    if kind == "C7_monotone_robot":
        t = np.arange(n, dtype=np.float32) / sr
        carrier = np.sin(2.0 * math.pi * 135.0 * t)
        # Envelope-modulated robotic carrier + metallic buzz
        env = np.abs(x)
        k = max(1, int(0.015 * sr))
        env = np.convolve(env, np.ones(k, dtype=np.float32) / k, mode="same")
        out = 0.25 * x + 1.8 * env * carrier
        rms_x = float(np.sqrt(np.mean(x**2) + 1e-10))
        rms_o = float(np.sqrt(np.mean(out**2) + 1e-10))
        return np.clip(out * (rms_x / rms_o), -0.95, 0.95).astype(np.float32)

    if kind == "C8_clipping_gain":
        return np.clip(x * 5.5, -1.0, 1.0).astype(np.float32)

    raise ValueError(f"Unknown corruption kind: {kind}")


def compute_auroc(clean_scores: list[float], corrupt_scores: list[float], higher_is_corrupt: bool = True) -> float:
    """Exact Mann-Whitney U AUROC (pure Python/numpy, zero sklearn dependency)."""
    if not clean_scores or not corrupt_scores:
        return 0.5
    c0 = np.asarray(clean_scores, dtype=np.float64)
    c1 = np.asarray(corrupt_scores, dtype=np.float64)
    if not higher_is_corrupt:
        c0, c1 = -c0, -c1
    wins = 0.0
    for v1 in c1:
        wins += float(np.sum(v1 > c0)) + 0.5 * float(np.sum(v1 == c0))
    return wins / (len(c0) * len(c1))


__all__ = [
    "AudioBibleQABattery",
    "FlaggedSpan",
    "GateResult",
    "NarratorReferenceProfile",
    "ReferenceClip",
    "VerseAuditReport",
    "apply_synthetic_corruption",
    "compute_auroc",
    "compute_log_mel_and_mfcc",
    "compute_loudness_lufs",
    "compute_vad_mask",
    "detect_stutter_loops",
    "estimate_f0_and_hnr",
    "estimate_syllable_rate",
    "load_wav_mono",
    "spectral_speaker_fingerprint",
]
