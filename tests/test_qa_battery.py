"""Unit tests for the Open 8-Gate Blind Audio Bible QA Battery (A01-A08) and Viewer."""

from __future__ import annotations

import math

import numpy as np

from audiofactory.qa_battery import (
    AudioBibleQABattery,
    NarratorReferenceProfile,
    ReferenceClip,
    apply_synthetic_corruption,
    compute_auroc,
)
from audiofactory.qa_viewer import build_audio_qa_viewer_html


def _synth_voice(
    dur_s: float = 3.5,
    sr: int = 16000,
    f0_base: float = 145.0,
    f0_mod_hz: float = 2.2,
    f0_mod_depth: float = 24.0,
    formant_hz: float = 750.0,
    seed: int = 0,
) -> np.ndarray:
    """Deterministic speech-like harmonic + varying-formant syllable test signal."""
    rng = np.random.default_rng(seed)
    n = int(dur_s * sr)
    t = np.arange(n, dtype=np.float32) / sr
    # Pitch contour with natural prosody variation
    f0 = f0_base + f0_mod_depth * np.sin(2.0 * math.pi * f0_mod_hz * t + rng.uniform(0, 6.28))
    phase = 2.0 * math.pi * np.cumsum(f0) / sr
    # Vary formant per syllable (~250 ms) so clean speech is non-repeating
    syl_n = max(1, int(0.24 * sr))
    n_syls = max(1, (n + syl_n - 1) // syl_n)
    f_seq = formant_hz * rng.uniform(0.7, 1.5, size=n_syls).astype(np.float32)
    f_inst = np.repeat(f_seq, syl_n)[:n]
    f_phase = 2.0 * math.pi * np.cumsum(f_inst) / sr
    sig = (
        0.50 * np.sin(phase)
        + 0.25 * np.sin(2.0 * phase)
        + 0.22 * np.sin(f_phase)
        + 0.14 * np.sin(1.7 * f_phase)
    )
    # 4 Hz syllable modulation with brief word pauses
    env = 0.5 + 0.5 * np.sin(2.0 * math.pi * 4.1 * t + rng.uniform(0, 3.14))
    env = np.where(env > 0.25, env, 0.02)
    pad = int(0.15 * sr)
    env[:pad] = 0.005
    env[-pad:] = 0.005
    out = (0.28 * sig * env + rng.normal(0.0, 0.002, size=n)).astype(np.float32)
    return np.clip(out, -0.95, 0.95)


def test_8_gate_battery_passes_clean_and_flags_corruptions() -> None:
    sr = 16000
    sources = [
        "In the beginning was the Word and the Word was with God in light",
        "And Jesus went into the village teaching the people about the kingdom of God",
        "Blessed are the poor in spirit for theirs is the kingdom of heaven",
        "The shepherd calls his own sheep by name and leads them out to green pasture",
        "And the light shines in the darkness and the darkness has not overcome it",
        "Walk in the light as he is in the light and we have fellowship with one another",
        "Love one another with a pure heart because love is from God in truth",
        "Every good gift and every perfect gift is from above coming down from the Father",
        "For God so loved the world that he gave his only Son for eternal life",
        "Peace I leave with you my peace I give to you do not let your hearts be troubled",
    ]
    refs: list[ReferenceClip] = []
    for i, src in enumerate(sources):
        dur = 0.065 * len(src)
        wav = _synth_voice(dur_s=dur, sr=sr, f0_base=142.0 + (i % 3) * 3.0, seed=100 + i)
        # Synthetic discrete units whose vocabulary correlates with source tokens
        units = [(abs(hash(tok)) % 50) + 1 for tok in src.lower().split() for _ in range(3)]
        refs.append(ReferenceClip(vref=f"LUK 1:{i+1}", wav=wav, sr=sr, source_text=src, units=units))

    profile = NarratorReferenceProfile(language="tst").fit(refs)
    battery = AudioBibleQABattery(profile)

    # Clean held-out clip matching narrator + source structure
    clean_src = "Walk in the light of God and love one another in truth and peace"
    clean_wav = _synth_voice(dur_s=0.065 * len(clean_src), sr=sr, f0_base=144.0, seed=999)
    clean_units = [(abs(hash(tok)) % 50) + 1 for tok in clean_src.lower().split() for _ in range(3)]
    rep_clean = battery.audit_verse("c1", "1JN 1:7", "human_gt", clean_wav, sr, source_text=clean_src, units=clean_units)
    assert rep_clean.total_gates == 7
    assert rep_clean.pass_count >= 5

    # C1: Omit half -> A01 duration ratio drops sharply
    c1 = apply_synthetic_corruption(clean_wav, sr, "C1_omit_half")
    g1_c1 = battery.gate_a01_vad_pacing_and_duration(c1, sr, source_text=clean_src)
    assert g1_c1.verdict == "FAIL"

    # C4: Speaker swap (high-pitched female speaker) -> A03 & A04 flag mismatch
    other_spk = _synth_voice(dur_s=len(clean_wav) / sr, sr=sr, f0_base=275.0, formant_hz=1450.0, seed=777)
    c4 = apply_synthetic_corruption(clean_wav, sr, "C4_speaker_swap", donor_wav=other_spk)
    g3_clean = battery.gate_a03_narrator_voice_identity(clean_wav, sr)
    g3_c4 = battery.gate_a03_narrator_voice_identity(c4, sr)
    assert g3_c4.metrics["narrator_sim"] < g3_clean.metrics["narrator_sim"]
    assert g3_c4.verdict in ("WARN", "FAIL")

    # C6: Stutter loop -> A02 loop detector fires
    c6 = apply_synthetic_corruption(clean_wav, sr, "C6_stutter_loop")
    g2_c6 = battery.gate_a02_studio_signal_and_artifacts(c6, sr)
    assert g2_c6.metrics["max_loop_sim"] >= 0.86

    # C8: Hard clipping -> A02 fails
    c8 = apply_synthetic_corruption(clean_wav, sr, "C8_clipping_gain")
    g2_c8 = battery.gate_a02_studio_signal_and_artifacts(c8, sr)
    assert g2_c8.verdict == "FAIL"
    assert g2_c8.metrics["clip_frac"] > 0.005

    # A08 passage audit
    passage = battery.gate_a08_passage_macro_drift([rep_clean, rep_clean, rep_clean], unit_seqs=[clean_units] * 3)
    assert passage.gate == "A08_passage_macro_drift"
    assert passage.metrics["n_verses"] == 3

    # HTML viewer renders cleanly
    html_doc = build_audio_qa_viewer_html(
        title="Test Blind Audio QA",
        subtitle="Unit test",
        items=[rep_clean.to_dict()],
        passage_audits=[{"track": "human_gt", "language": "tst", **passage.to_dict()}],
    )
    assert "A01_vad_pacing_and_duration" in html_doc
    assert "A06_blind_indirect_triangulation" in html_doc


def test_compute_auroc_exact() -> None:
    assert compute_auroc([0.1, 0.2, 0.3], [0.7, 0.8, 0.9], higher_is_corrupt=True) == 1.0
    assert compute_auroc([0.8, 0.9], [0.1, 0.2], higher_is_corrupt=False) == 1.0
    assert abs(compute_auroc([0.2, 0.8], [0.2, 0.8], higher_is_corrupt=True) - 0.5) < 1e-9
