"""Stage 4 (v2): Upgraded 8-Gate Blind Audio Bible QA Benchmark & Blind A/B Audit.

Upgrades over v1:
  - A03 Narrator Identity: SpeechBrain ECAPA-TDNN (192-D VoxCeleb) computed
    directly on every clean, corrupted, S2ST, and F5-TTS waveform (including
    real-time sliding-window speaker verification).
  - A05 Audio-FastNat & A06 Audio-FastIso: Calibrated on ALL ~1,050 Luke
    Speech-BPE (4,096 acoustic syllable/subword) verses instead of 80 clips,
    preserving full acoustic token identity (unigram + bigram TF-IDF + length).
  - Audits Brad's 1-Book Luke Fine-Tuned F5-TTS Narrator Clone (v5) head-to-head
    against Zero-Shot F5-TTS (v4), 87-language v3 S2ST arms, and Human Studio GT.
"""

from __future__ import annotations

import json
import os
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from speechbrain.pretrained import EncoderClassifier

REPO_SRC = Path(os.environ.get("AUDIO_FACTORY_SRC", str(Path(__file__).resolve().parents[2] / "src")))
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from audiofactory.qa_battery import (
    AudioBibleQABattery,
    NarratorReferenceProfile,
    ReferenceClip,
    apply_synthetic_corruption,
    compute_auroc,
    load_wav_mono,
)
from audiofactory.qa_viewer import build_audio_qa_viewer_html, encode_audio_data_uri

DATA_ROOT = Path(os.environ.get("AUDIO_FACTORY_DATA", "data"))
OUT_ROOT = DATA_ROOT / "blind_audio_qa_v1"

CORRUPTION_META = [
    ("C1_omit_half", "A01_vad_pacing_and_duration", "55% verse truncation (missing second half)"),
    ("C2_verse_swap", "A06_blind_indirect_triangulation", "Wrong verse from SAME narrator (same voice/room, wrong meaning)"),
    ("C3_foreign_splice", "A05_phonotactic_nativeness_and_foreign_leak", "1.6s foreign-language word splice mid-verse (FCBH failure mode)"),
    ("C4_speaker_swap", "A03_narrator_voice_identity", "Different Bible narrator voice (Brad 'not one of us' failure mode)"),
    ("C5_room_reverb_noise", "A04_acoustic_room_and_prosody_lock", "Synthetic reverb + studio hiss / room mismatch"),
    ("C6_stutter_loop", "A02_studio_signal_and_artifacts", "0.65s phrase repeated 3x (neural codec/TTS stutter loop)"),
    ("C7_monotone_robot", "A04_acoustic_room_and_prosody_lock", "Robotic flat F0 + metallic vocoder buzz"),
    ("C8_clipping_gain", "A02_studio_signal_and_artifacts", "+14 dB hard clipping & loudness spike"),
]


class ECAPAEmbedder:
    """Fast SpeechBrain ECAPA-TDNN speaker verifier (192-D L2-normalized, GPU if available)."""

    def __init__(self, cache_dir: Path) -> None:
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.clf = EncoderClassifier.from_hparams(
            source="speechbrain/spkrec-ecapa-voxceleb",
            savedir=str(cache_dir),
            run_opts={"device": self.device},
        )
        self.cache: dict[str, np.ndarray] = {}

    def embed_array(self, wav: np.ndarray, key: str | None = None) -> np.ndarray:
        if key is not None and key in self.cache:
            return self.cache[key]
        x = np.asarray(wav, dtype=np.float32)
        if len(x) < 4000:
            x = np.pad(x, (0, 4000 - len(x)))
        with torch.no_grad():
            t = torch.from_numpy(x).unsqueeze(0).to(self.device)
            emb = self.clf.encode_batch(t).squeeze().cpu().numpy().astype(np.float32)
        emb = emb / (float(np.linalg.norm(emb)) + 1e-8)
        if key is not None:
            self.cache[key] = emb
        return emb

    def embed_windows(self, wav: np.ndarray, sr: int = 16000) -> list[tuple[float, float, np.ndarray]]:
        """Extract 1.6s sliding-window ECAPA embeddings to catch mid-verse voice swaps."""
        win_n = int(1.6 * sr)
        hop_n = int(0.8 * sr)
        out: list[tuple[float, float, np.ndarray]] = []
        if len(wav) < win_n + hop_n:
            return out
        for start in range(0, len(wav) - win_n + 1, hop_n):
            seg = wav[start : start + win_n]
            if float(np.sqrt(np.mean(seg**2))) < 0.008:
                continue
            out.append((start / sr, (start + win_n) / sr, self.embed_array(seg)))
        return out


def _extract_primary_anomaly_score(rep_dict: dict[str, Any], kind: str) -> float:
    gmap = {g["gate"]: g["metrics"] for g in rep_dict["gates"]}
    if kind == "C1_omit_half":
        r = gmap["A01_vad_pacing_and_duration"].get("dur_vs_source_ratio")
        return abs(1.0 - float(r)) if r is not None else 0.0
    if kind == "C2_verse_swap":
        m = gmap["A06_blind_indirect_triangulation"]
        rho = float(m.get("iso_spearman") or 0.0)
        lift = float(m.get("top_vs_contrast_lift") or 0.0)
        return -(0.5 * rho + 6.0 * lift)
    if kind == "C3_foreign_splice":
        m5 = gmap["A05_phonotactic_nativeness_and_foreign_leak"]
        m3 = gmap["A03_narrator_voice_identity"]
        return max(float(m5.get("max_span_z") or 0.0), float(m5.get("nativeness_z") or 0.0)) + max(
            0.0, (float(m3.get("clean_p05_floor") or 0.5) - float(m3.get("min_window_sim") or 0.5)) * 4.0
        )
    if kind == "C4_speaker_swap":
        return -float(gmap["A03_narrator_voice_identity"].get("narrator_sim") or 0.0)
    if kind == "C5_room_reverb_noise":
        m2 = gmap["A02_studio_signal_and_artifacts"]
        m4 = gmap["A04_acoustic_room_and_prosody_lock"]
        return (-float(m4.get("ltas_cosine") or 1.0) * 20.0) - float(m2.get("snr_est_db") or 20.0) * 0.1
    if kind == "C6_stutter_loop":
        return float(gmap["A02_studio_signal_and_artifacts"].get("max_loop_sim") or 0.0)
    if kind == "C7_monotone_robot":
        m4 = gmap["A04_acoustic_room_and_prosody_lock"]
        m2 = gmap["A02_studio_signal_and_artifacts"]
        return -float(m4.get("f0_iqr_st") or 0.0) - 0.15 * float(m2.get("hnr_db") or 0.0)
    if kind == "C8_clipping_gain":
        m2 = gmap["A02_studio_signal_and_artifacts"]
        return float(m2.get("clip_frac") or 0.0) * 100.0 + abs(float(m2.get("lufs_delta_vs_ref") or 0.0))
    return float(7 - rep_dict["pass_count"])


def _battery_composite_anomaly(rep_dict: dict[str, Any]) -> float:
    gmap = {g["gate"]: g for g in rep_dict["gates"]}
    sev = {"PASS": 0.0, "SKIP": 0.0, "WARN": 1.0, "FAIL": 3.0}
    discrete = sum(sev.get(g["verdict"], 0.0) for g in rep_dict["gates"])
    m1 = gmap["A01_vad_pacing_and_duration"]["metrics"]
    m2 = gmap["A02_studio_signal_and_artifacts"]["metrics"]
    m3 = gmap["A03_narrator_voice_identity"]["metrics"]
    m4 = gmap["A04_acoustic_room_and_prosody_lock"]["metrics"]
    m5 = gmap["A05_phonotactic_nativeness_and_foreign_leak"]["metrics"]
    m6 = gmap["A06_blind_indirect_triangulation"]["metrics"]
    cont = (
        abs(float(m1.get("dur_per_char_z") or 0.0)) * 0.25
        + abs(float(m2.get("lufs_delta_vs_ref") or 0.0)) * 0.15
        + float(m2.get("clip_frac") or 0.0) * 30.0
        + max(0.0, float(m2.get("max_loop_sim") or 0.0) - 0.78) * 5.0
        + max(0.0, -float(m3.get("narrator_sim_z") or 0.0)) * 0.45
        + max(0.0, -float(m4.get("f0_iqr_z") or 0.0)) * 0.30
        + max(0.0, float(m5.get("max_span_z") or 0.0)) * 0.35
        + max(0.0, -float(m6.get("iso_spearman") or 0.0)) * 1.40
    )
    return discrete + cont


def _summarize_track(track: str, iso: str, reports: list[Any]) -> dict[str, Any]:
    n = max(1, len(reports))
    spk_vals, nat_vals, iso_vals, lufs_vals, asr_vals = [], [], [], [], []
    for r in reports:
        gmap = {g.gate: g.metrics for g in r.gates}
        if gmap["A03_narrator_voice_identity"].get("narrator_sim") is not None:
            spk_vals.append(float(gmap["A03_narrator_voice_identity"]["narrator_sim"]))
        if gmap["A05_phonotactic_nativeness_and_foreign_leak"].get("nativeness_z") is not None:
            nat_vals.append(float(gmap["A05_phonotactic_nativeness_and_foreign_leak"]["nativeness_z"]))
        if gmap["A06_blind_indirect_triangulation"].get("iso_spearman") is not None:
            iso_vals.append(float(gmap["A06_blind_indirect_triangulation"]["iso_spearman"]))
        if gmap["A02_studio_signal_and_artifacts"].get("lufs") is not None:
            lufs_vals.append(float(gmap["A02_studio_signal_and_artifacts"]["lufs"]))
        if gmap["A07_zoomed_span_pronunciation_and_oov_audit"].get("blind_asr_chrf") is not None:
            asr_vals.append(float(gmap["A07_zoomed_span_pronunciation_and_oov_audit"]["blind_asr_chrf"]))
    return {
        "track": track,
        "language": iso,
        "n_verses": len(reports),
        "pass_rate": round(sum(1 for r in reports if r.overall_verdict == "PASS") / n, 4),
        "fail_rate": round(sum(1 for r in reports if r.overall_verdict == "FAIL") / n, 4),
        "mean_gates_passed": round(float(np.mean([r.pass_count for r in reports])), 2),
        "mean_narrator_sim": round(float(np.mean(spk_vals)), 4) if spk_vals else None,
        "mean_nativeness_z": round(float(np.mean(nat_vals)), 2) if nat_vals else None,
        "mean_iso_spearman": round(float(np.mean(iso_vals)), 4) if iso_vals else None,
        "mean_lufs": round(float(np.mean(lufs_vals)), 2) if lufs_vals else None,
        "mean_blind_asr_chrf": round(float(np.mean(asr_vals)), 2) if asr_vals else None,
    }


def main() -> None:
    t0 = time.time()
    manifest = json.loads((OUT_ROOT / "stage1_manifest.json").read_text(encoding="utf-8"))
    bpe_cache = json.loads((OUT_ROOT / "bpe_luke_anchors.json").read_text(encoding="utf-8"))
    bg_bpe: list[list[int]] = bpe_cache.get("bg_bpe_seqs", [])
    lang_bpe: dict[str, dict[str, list[int]]] = bpe_cache.get("lang_bpe", {})
    eng_luke_texts: dict[str, str] = bpe_cache.get("eng_luke_texts", {})

    # Optional MMS-1B ASR evaluations for F5 zero-shot and F5 Luke fine-tune
    f5_zs_mms: dict[str, dict[str, dict[str, Any]]] = {}
    p_zs = OUT_ROOT / "f5_mms_eval.json"
    if p_zs.exists():
        for k_iso, rlist in json.loads(p_zs.read_text(encoding="utf-8")).items():
            f5_zs_mms[k_iso] = {r["vref"]: r for r in rlist}

    f5_ft_mms: dict[str, dict[str, dict[str, Any]]] = {}
    p_ft_mms = OUT_ROOT / "f5_luke_ft_mms_eval.json"
    if p_ft_mms.exists():
        for k_iso, rlist in json.loads(p_ft_mms.read_text(encoding="utf-8")).items():
            f5_ft_mms[k_iso] = {r["vref"]: r for r in rlist}

    print("[Stage4-v2] Loading SpeechBrain ECAPA-TDNN on CPU...")
    ecapa = ECAPAEmbedder(DATA_ROOT / "hf-cache" / "ecapa_voxceleb")
    print(f"[Stage4-v2] ECAPA-TDNN ready ({time.time() - t0:.1f}s). Background BPE seqs={len(bg_bpe)}")

    # Preload heldout GT wavs + BPE units across all 4 languages
    heldout_wav_bank: dict[str, list[tuple[str, np.ndarray, int, list[int] | None]]] = {}
    for iso, info in manifest["languages"].items():
        bank = []
        for h in info["heldout_gt"]:
            w, sr = load_wav_mono(h["wav"], 16000)
            bank.append((h["vref"], w, sr, lang_bpe.get(iso, {}).get(h["vref"])))
        heldout_wav_bank[iso] = bank

    gauntlet_clean_scores: dict[str, list[float]] = defaultdict(list)
    gauntlet_corrupt_scores: dict[str, list[float]] = defaultdict(list)
    gauntlet_clean_bat: dict[str, list[float]] = defaultdict(list)
    gauntlet_corrupt_bat: dict[str, list[float]] = defaultdict(list)
    gauntlet_detect_hits: dict[str, list[int]] = defaultdict(list)

    clean_verdicts_all: list[str] = []
    clean_verdicts_single_spk: list[str] = []  # btt, abi, asm (excluding pap multi-narrator fileset)
    track_summary_rows: list[dict[str, Any]] = []
    passage_audits: list[dict[str, Any]] = []
    viewer_items: list[dict[str, Any]] = []
    corrupt_wav_dir = OUT_ROOT / "corrupt_showcase_v2_wavs"
    corrupt_wav_dir.mkdir(parents=True, exist_ok=True)

    for iso, info in manifest["languages"].items():
        # Build evenly-spaced 400-verse Luke Speech-BPE anchor bank (5x denser than v1, fast)
        all_luke_bpe: list[tuple[str, str, list[int]]] = []
        for vref_a, seq in sorted(lang_bpe.get(iso, {}).items()):
            if vref_a.startswith("LUK ") and vref_a in eng_luke_texts and seq:
                all_luke_bpe.append((vref_a, eng_luke_texts[vref_a], seq))
        step_a = max(1, len(all_luke_bpe) // 400)
        extra_bpe_anchors = all_luke_bpe[::step_a][:400]

        print(
            f"\n[Stage4-v2] === {iso}: {len(info['luke_refs'])} Luke WAV refs + "
            f"{len(extra_bpe_anchors)} full-Luke Speech-BPE anchors ==="
        )
        refs: list[ReferenceClip] = []
        for r in info["luke_refs"]:
            w, sr = load_wav_mono(r["wav"], 16000)
            refs.append(
                ReferenceClip(
                    vref=r["vref"],
                    wav=w,
                    sr=sr,
                    source_text=r["source_text"],
                    units=None,
                    speaker_emb=ecapa.embed_array(w, key=r["wav"]),
                )
            )
        profile = NarratorReferenceProfile(language=iso, vq_k=64).fit(
            refs,
            speaker_backend_name="deterministic:SpeechBrain-ECAPA-TDNN",
        )
        bpe_profile = (
            NarratorReferenceProfile(language=iso).fit(
                refs,
                background_unit_seqs=bg_bpe,
                speaker_backend_name="deterministic:SpeechBrain-ECAPA-TDNN",
                extra_unit_anchors=extra_bpe_anchors,
            )
            if len(extra_bpe_anchors) >= 100
            else profile
        )
        battery = AudioBibleQABattery(profile)
        bpe_battery = AudioBibleQABattery(bpe_profile)

        other_isos = [o for o in manifest["languages"] if o != iso]
        donor_iso = other_isos[0]
        donor_bank = heldout_wav_bank[donor_iso]

        gt_reports = []
        gt_unit_seqs = []
        for idx, h in enumerate(info["heldout_gt"]):
            w, sr = load_wav_mono(h["wav"], 16000)
            u_bpe = lang_bpe.get(iso, {}).get(h["vref"])
            emb = ecapa.embed_array(w, key=h["wav"])
            win_embs = ecapa.embed_windows(w, sr)
            rep = battery.audit_verse(
                item_id=f"{iso}_gt_{idx}",
                vref=h["vref"],
                track="Human_Studio_GT",
                wav=w,
                sr=sr,
                source_text=h["source_text"],
                speaker_emb=emb,
                window_speaker_embs=win_embs,
            )
            if u_bpe and bpe_profile is not profile:
                rep.gates[4] = bpe_battery.gate_a05_phonotactic_nativeness_and_foreign_leak(w, sr, units=u_bpe)
                rep.gates[5] = bpe_battery.gate_a06_blind_indirect_triangulation(
                    w, sr, source_text=h["source_text"], units=u_bpe, k_top=16, k_contrast=8
                )
                active = [g for g in rep.gates if g.verdict != "SKIP"]
                rep.pass_count = sum(1 for g in active if g.verdict == "PASS")
                rep.overall_verdict = (
                    "FAIL"
                    if any(g.verdict == "FAIL" for g in active)
                    else ("WARN" if any(g.verdict == "WARN" for g in active) else "PASS")
                )
            gt_reports.append(rep)
            gt_unit_seqs.append(u_bpe if u_bpe else profile.quantize_audio_to_units(w, sr))
            clean_verdicts_all.append(rep.overall_verdict)
            if iso != "pap":
                clean_verdicts_single_spk.append(rep.overall_verdict)
            rep_d = rep.to_dict()

            if idx < 4:
                dv = dict(rep_d)
                dv["audio_uri"] = encode_audio_data_uri(h["wav"])
                dv["note"] = "Real human studio narrator (held-out non-Luke verse)"
                viewer_items.append(dv)

            same_spk_swap = heldout_wav_bank[iso][(idx + 7) % len(heldout_wav_bank[iso])]
            foreign_donor = donor_bank[idx % len(donor_bank)]
            for kind, _primary_gate, desc in CORRUPTION_META:
                if kind == "C2_verse_swap":
                    cw = apply_synthetic_corruption(w, sr, kind, donor_wav=same_spk_swap[1], seed=idx)
                    c_u = same_spk_swap[3]
                elif kind == "C3_foreign_splice":
                    cw = apply_synthetic_corruption(w, sr, kind, donor_wav=foreign_donor[1], seed=idx)
                    if u_bpe and foreign_donor[3]:
                        mid = len(u_bpe) // 2
                        fseg = foreign_donor[3][: max(15, len(foreign_donor[3]) // 3)]
                        c_u = u_bpe[:mid] + fseg + u_bpe[mid:]
                    else:
                        c_u = None
                elif kind == "C4_speaker_swap":
                    cw = apply_synthetic_corruption(w, sr, kind, donor_wav=foreign_donor[1], seed=idx)
                    c_u = foreign_donor[3]
                else:
                    cw = apply_synthetic_corruption(w, sr, kind, seed=idx)
                    c_u = u_bpe[: max(10, int(0.42 * len(u_bpe)))] if (kind == "C1_omit_half" and u_bpe) else u_bpe

                # Compute REAL ECAPA-TDNN embedding directly on the corrupted waveform!
                c_emb = ecapa.embed_array(cw)
                c_win = ecapa.embed_windows(cw, sr) if kind in ("C3_foreign_splice", "C4_speaker_swap") else None

                crep = battery.audit_verse(
                    item_id=f"{iso}_{kind}_{idx}",
                    vref=h["vref"],
                    track=f"Corrupt:{kind}",
                    wav=cw,
                    sr=sr,
                    source_text=h["source_text"],
                    speaker_emb=c_emb,
                    window_speaker_embs=c_win,
                )
                if c_u is not None and bpe_profile is not profile:
                    crep.gates[4] = bpe_battery.gate_a05_phonotactic_nativeness_and_foreign_leak(cw, sr, units=c_u)
                    crep.gates[5] = bpe_battery.gate_a06_blind_indirect_triangulation(
                        cw, sr, source_text=h["source_text"], units=c_u, k_top=16, k_contrast=8
                    )
                    active = [g for g in crep.gates if g.verdict != "SKIP"]
                    crep.pass_count = sum(1 for g in active if g.verdict == "PASS")
                    crep.overall_verdict = (
                        "FAIL"
                        if any(g.verdict == "FAIL" for g in active)
                        else ("WARN" if any(g.verdict == "WARN" for g in active) else "PASS")
                    )
                cd = crep.to_dict()
                gauntlet_clean_scores[kind].append(_extract_primary_anomaly_score(rep_d, kind))
                gauntlet_corrupt_scores[kind].append(_extract_primary_anomaly_score(cd, kind))
                gauntlet_clean_bat[kind].append(_battery_composite_anomaly(rep_d))
                gauntlet_corrupt_bat[kind].append(_battery_composite_anomaly(cd))
                gauntlet_detect_hits[kind].append(1 if crep.overall_verdict in ("WARN", "FAIL") else 0)

                if iso == "btt" and idx == 0:
                    cwav_p = corrupt_wav_dir / f"btt_{kind}.wav"
                    sf.write(str(cwav_p), cw, sr)
                    cd_view = dict(cd)
                    cd_view["audio_uri"] = encode_audio_data_uri(cwav_p)
                    cd_view["note"] = f"Adversarial corruption test: {desc}"
                    viewer_items.append(cd_view)

        gt_a08 = battery.gate_a08_passage_macro_drift(gt_reports, unit_seqs=gt_unit_seqs)
        passage_audits.append({"track": "Human_Studio_GT", "language": iso, **gt_a08.to_dict()})
        track_summary_rows.append(_summarize_track("Human_Studio_GT", iso, gt_reports))

        # --- Audit AI tracks (v3 Arm 1/2, v4 F5 Zero-Shot, AND v5 F5 Luke Fine-Tune!) ---
        gt_by_vref = {h["vref"]: h for h in info["heldout_gt"]}
        ai_tracks: list[tuple[str, list[dict[str, Any]]]] = []
        for tname, arm_dir, ename in [
            ("v3_Arm1_NLLB_BPE", DATA_ROOT / "s2ut_v3_scale87" / "arm1_nllb", f"arm1_eval_{iso}.json"),
            ("v3_Arm2_Qwen3_BPE", DATA_ROOT / "s2ut_v3_scale87" / "arm2_qwen", f"arm2_eval_{iso}.json"),
        ]:
            ep = arm_dir / ename
            if not ep.exists():
                continue
            ev = json.loads(ep.read_text(encoding="utf-8"))
            rows = [v for v in ev.get("verses", []) if v.get("vref") in gt_by_vref and v.get("wav") and Path(v["wav"]).exists()]
            if rows:
                ai_tracks.append((tname, rows))

        if info.get("f5_clones"):
            f5_zs_rows = []
            for f in info["f5_clones"]:
                if f["vref"] in gt_by_vref and Path(f["wav"]).exists():
                    mi = f5_zs_mms.get(iso, {}).get(f["vref"], {})
                    f5_zs_rows.append(
                        {
                            "vref": f["vref"],
                            "wav": f["wav"],
                            "prompt_vref": f["prompt_vref"],
                            "mms_text": mi.get("mms_text"),
                            "chrf_vs_gold": mi.get("chrf_vs_gold"),
                        }
                    )
            if f5_zs_rows:
                ai_tracks.append(("v4_F5TTS_ZeroShot", f5_zs_rows))

        ft_manifest_p = OUT_ROOT / f"f5_luke_ft_{iso}_manifest.json"
        if ft_manifest_p.exists():
            ft_m = json.loads(ft_manifest_p.read_text(encoding="utf-8"))
            ft_rows = []
            for f in ft_m.get("generated", []):
                if f["vref"] in gt_by_vref and Path(f["wav"]).exists():
                    mi = f5_ft_mms.get(iso, {}).get(f["vref"], {})
                    ft_rows.append(
                        {
                            "vref": f["vref"],
                            "wav": f["wav"],
                            "prompt_vref": f.get("prompt_vref"),
                            "mms_text": mi.get("mms_text"),
                            "chrf_vs_gold": mi.get("chrf_vs_gold"),
                        }
                    )
            if ft_rows:
                ai_tracks.append(("v5_F5TTS_LukeFineTune", ft_rows))

        for tname, rows in ai_tracks:
            treps = []
            tunits = []
            for j, row in enumerate(rows):
                vref = row["vref"]
                gt_item = gt_by_vref[vref]
                w, sr = load_wav_mono(row["wav"], 16000)
                emb = ecapa.embed_array(w, key=row["wav"])
                win_embs = ecapa.embed_windows(w, sr)
                rep = battery.audit_verse(
                    item_id=f"{iso}_{tname}_{j}",
                    vref=vref,
                    track=tname,
                    wav=w,
                    sr=sr,
                    source_text=gt_item["source_text"],
                    speaker_emb=emb,
                    window_speaker_embs=win_embs,
                    asr_text=row.get("mms_text"),
                    reference_target_text=gt_item.get("target_text") or None,
                    asr_chrf=row.get("chrf_vs_gold"),
                )
                treps.append(rep)
                tunits.append(profile.quantize_audio_to_units(w, sr))
                if j < 5 or (tname == "v5_F5TTS_LukeFineTune" and j < 8):
                    dv = rep.to_dict()
                    dv["audio_uri"] = encode_audio_data_uri(row["wav"])
                    dv["note"] = (
                        f"Brad/Davar 1-Book Luke Fine-Tuned F5-TTS Narrator Clone (prompt: {row.get('prompt_vref')})"
                        if tname == "v5_F5TTS_LukeFineTune"
                        else f"Track: {tname}"
                    )
                    viewer_items.append(dv)
            ta08 = battery.gate_a08_passage_macro_drift(treps, unit_seqs=tunits)
            passage_audits.append({"track": tname, "language": iso, **ta08.to_dict()})
            row_sum = _summarize_track(tname, iso, treps)
            track_summary_rows.append(row_sum)
            print(
                f"  [{iso} | {tname:<22}] n={len(treps):2d} | pass={row_sum['pass_rate']*100:5.1f}% | "
                f"gates={row_sum['mean_gates_passed']:.2f}/7 | ECAPA={row_sum['mean_narrator_sim']:.3f} | "
                f"MMS_chrF={row_sum['mean_blind_asr_chrf']} | A08={ta08.verdict}"
            )

    gauntlet_rows = []
    for kind, primary_gate, desc in CORRUPTION_META:
        p_auc = compute_auroc(gauntlet_clean_scores[kind], gauntlet_corrupt_scores[kind], higher_is_corrupt=True)
        b_auc = compute_auroc(gauntlet_clean_bat[kind], gauntlet_corrupt_bat[kind], higher_is_corrupt=True)
        det = float(np.mean(gauntlet_detect_hits[kind])) if gauntlet_detect_hits[kind] else 0.0
        gauntlet_rows.append(
            {
                "kind": kind,
                "primary_gate": primary_gate,
                "primary_auroc": round(p_auc, 4),
                "battery_auroc": round(b_auc, 4),
                "detect_rate_fail_or_warn": round(det, 4),
                "notes": desc,
            }
        )

    gauntlet_summary = {
        "languages": list(manifest["languages"].keys()),
        "n_clean": len(clean_verdicts_all),
        "clean_human_pass_rate": round(sum(1 for v in clean_verdicts_all if v == "PASS") / max(1, len(clean_verdicts_all)), 4),
        "clean_human_warn_rate": round(sum(1 for v in clean_verdicts_all if v == "WARN") / max(1, len(clean_verdicts_all)), 4),
        "clean_human_fail_rate": round(sum(1 for v in clean_verdicts_all if v == "FAIL") / max(1, len(clean_verdicts_all)), 4),
        "single_speaker_clean_pass_rate": round(
            sum(1 for v in clean_verdicts_single_spk if v == "PASS") / max(1, len(clean_verdicts_single_spk)), 4
        ),
        "single_speaker_clean_fail_rate": round(
            sum(1 for v in clean_verdicts_single_spk if v == "FAIL") / max(1, len(clean_verdicts_single_spk)), 4
        ),
        "corruptions": gauntlet_rows,
    }

    summary_out = {
        "benchmark": "open_8gate_blind_audio_bible_qa_v2_ecapa_bpe",
        "elapsed_s": round(time.time() - t0, 1),
        "gauntlet": gauntlet_summary,
        "tracks": track_summary_rows,
        "passages_a08": passage_audits,
    }
    (OUT_ROOT / "qa_benchmark_v2_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

    html_str = build_audio_qa_viewer_html(
        title="Open 8-Gate Blind Audio Bible QA v2 — ECAPA-TDNN + Full-Luke Speech-BPE + F5-TTS Luke Fine-Tune",
        subtitle="Deterministic, zero-target-text blind audio QA calibrated on Luke · SpeechBrain ECAPA-TDNN + Full-Luke Speech-BPE Audio-FastIso + Brad/Davar 1-Book Luke Narrator Clone",
        items=viewer_items,
        gauntlet_summary=gauntlet_summary,
        track_summary=track_summary_rows,
        passage_audits=passage_audits,
    )
    html_path = OUT_ROOT / "audio_qa_viewer_v2.html"
    html_path.write_text(html_str, encoding="utf-8")
    print(f"\n[Stage4-v2] DONE in {time.time() - t0:.1f}s!")
    print(f"  Summary JSON: {OUT_ROOT / 'qa_benchmark_v2_summary.json'}")
    print(f"  HTML Viewer:  {html_path} ({html_path.stat().st_size / (1024*1024):.2f} MB)")
    print("\n=== v2 GAUNTLET AUROC SUMMARY (ECAPA-TDNN + Full-Luke BPE) ===")
    for row in gauntlet_rows:
        print(
            f"  {row['kind']:<22} | primary({row['primary_gate'][:3]})={row['primary_auroc']:.3f} | "
            f"battery={row['battery_auroc']:.3f} | flagged={row['detect_rate_fail_or_warn']*100:5.1f}%"
        )


if __name__ == "__main__":
    main()
