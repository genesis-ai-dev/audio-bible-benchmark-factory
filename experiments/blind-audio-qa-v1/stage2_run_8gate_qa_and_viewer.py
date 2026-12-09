"""Stage 2: Run the Open 8-Gate Blind Audio Bible QA Battery (A01-A08) on real
studio Bible recordings, execute the 8-corruption adversarial calibration
gauntlet, audit v3 Arm 1/2/3 + F5-TTS Narrator Clone side-by-side, and render
the interactive self-contained HTML Blind Audio QA Viewer.

Runs in ims-toucan/venv (which has parselmouth/Praat, pyloudnorm/BS.1770,
librosa, soundfile, torch, scipy, numpy) importing audiofactory.qa_battery.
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

# Make local repo src/ importable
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


def _extract_primary_anomaly_score(rep_dict: dict[str, Any], gate_name: str, kind: str) -> float:
    """Extract continuous anomaly scalar (higher = more corrupt) for exact AUROC."""
    gmap = {g["gate"]: g["metrics"] for g in rep_dict["gates"]}
    if kind == "C1_omit_half":
        r = gmap["A01_vad_pacing_and_duration"].get("dur_vs_source_ratio")
        return abs(1.0 - float(r)) if r is not None else 0.0
    if kind == "C2_verse_swap":
        m = gmap["A06_blind_indirect_triangulation"]
        rho = float(m.get("iso_spearman") or 0.0)
        lift = float(m.get("top_vs_contrast_lift") or 0.0)
        return -(0.5 * rho + 5.0 * lift)
    if kind == "C3_foreign_splice":
        m = gmap["A05_phonotactic_nativeness_and_foreign_leak"]
        return max(float(m.get("max_span_z") or 0.0), float(m.get("nativeness_z") or 0.0))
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
    """Unified blind anomaly risk score across all 7 verse gates."""
    gmap = {g["gate"]: g for g in rep_dict["gates"]}
    sev = {"PASS": 0.0, "SKIP": 0.0, "WARN": 1.0, "FAIL": 3.0}
    discrete = sum(sev.get(g["verdict"], 0.0) for g in rep_dict["gates"])
    # Add calibrated continuous tie-breaker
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
        + max(0.0, float(m2.get("max_loop_sim") or 0.0) - 0.75) * 4.0
        + max(0.0, -float(m3.get("narrator_sim_z") or 0.0)) * 0.40
        + max(0.0, -float(m4.get("f0_iqr_z") or 0.0)) * 0.30
        + max(0.0, float(m5.get("max_span_z") or 0.0)) * 0.35
        + max(0.0, -float(m6.get("iso_spearman") or 0.0)) * 1.20
    )
    return discrete + cont


def main() -> None:
    t0 = time.time()
    manifest = json.loads((OUT_ROOT / "stage1_manifest.json").read_text(encoding="utf-8"))
    emb_npz = np.load(str(OUT_ROOT / "resemblyzer_embs.npz"))
    emb_map: dict[str, np.ndarray] = {k: emb_npz[k] for k in emb_npz.files}
    print(f"[Stage2] Loaded {len(emb_map)} GE2E speaker embeddings.")

    # Load exported JSON SSL unit sequences + optional F5-TTS MMS-1B blind ASR scores
    ssl_cache = json.loads((OUT_ROOT / "ssl_units_cache.json").read_text(encoding="utf-8"))
    bg_seqs: list[list[int]] = ssl_cache.get("bg_seqs", [])
    lang_units: dict[str, dict[str, list[int]]] = ssl_cache.get("lang_units", {})
    f5_mms_p = OUT_ROOT / "f5_mms_eval.json"
    f5_mms_map: dict[str, dict[str, dict[str, Any]]] = {}
    if f5_mms_p.exists():
        raw_f5 = json.loads(f5_mms_p.read_text(encoding="utf-8"))
        for k_iso, rlist in raw_f5.items():
            f5_mms_map[k_iso] = {r["vref"]: r for r in rlist}
    print(f"[Stage2] Built multilingual background acoustic LM from {len(bg_seqs)} verses.")

    # Preload held-out wavs across all languages (for real cross-language C3 & C4 donors!)
    heldout_wav_bank: dict[str, list[tuple[str, np.ndarray, int, list[int] | None]]] = {}
    for iso, info in manifest["languages"].items():
        bank = []
        for h in info["heldout_gt"]:
            w, sr = load_wav_mono(h["wav"], 16000)
            bank.append((h["vref"], w, sr, lang_units[iso].get(h["vref"])))
        heldout_wav_bank[iso] = bank

    gauntlet_clean_scores: dict[str, list[float]] = defaultdict(list)
    gauntlet_corrupt_scores: dict[str, list[float]] = defaultdict(list)
    gauntlet_clean_bat: dict[str, list[float]] = defaultdict(list)
    gauntlet_corrupt_bat: dict[str, list[float]] = defaultdict(list)
    gauntlet_detect_hits: dict[str, list[int]] = defaultdict(list)

    clean_verdicts_all: list[str] = []
    track_summary_rows: list[dict[str, Any]] = []
    passage_audits: list[dict[str, Any]] = []
    viewer_items: list[dict[str, Any]] = []
    corrupt_wav_dir = OUT_ROOT / "corrupt_showcase_wavs"
    corrupt_wav_dir.mkdir(parents=True, exist_ok=True)

    # Audit each held-out language
    for iso, info in manifest["languages"].items():
        print(f"\n[Stage2] === Calibrating 8-Gate Blind Audio QA on {iso} Luke ({len(info['luke_refs'])} refs) ===")
        refs: list[ReferenceClip] = []
        use_ge2e = all(r["wav"] in emb_map for r in info["luke_refs"])
        for r in info["luke_refs"]:
            w, sr = load_wav_mono(r["wav"], 16000)
            refs.append(
                ReferenceClip(
                    vref=r["vref"],
                    wav=w,
                    sr=sr,
                    source_text=r["source_text"],
                    units=None,  # Calibrate VQ-MFCC so ANY raw wav (including F5/v3/corrupt) shares exact same unit space!
                    speaker_emb=emb_map.get(r["wav"]) if use_ge2e else None,
                )
            )
        # ALSO calibrate a second SSL-unit profile purely for comparing SSL vs raw-waveform Audio-FastIso on GT
        spk_label = "deterministic:Resemblyzer-GE2E" if use_ge2e else "deterministic:SpectralMFCC"
        profile = NarratorReferenceProfile(language=iso, vq_k=64).fit(
            refs,
            speaker_backend_name=spk_label,
        )
        # Also fit a second profile with precomputed xlsr2 units for exact C2/C3 SSL evaluation
        ssl_refs: list[ReferenceClip] = []
        for r in info["luke_refs"]:
            u = lang_units[iso].get(r["vref"])
            if u:
                w, sr = load_wav_mono(r["wav"], 16000)
                ssl_refs.append(
                    ReferenceClip(
                        vref=r["vref"],
                        wav=w,
                        sr=sr,
                        source_text=r["source_text"],
                        units=u,
                        speaker_emb=emb_map.get(r["wav"]) if use_ge2e else None,
                    )
                )
        ssl_profile = (
            NarratorReferenceProfile(language=iso).fit(
                ssl_refs, background_unit_seqs=bg_seqs, speaker_backend_name=spk_label
            )
            if len(ssl_refs) >= 20
            else profile
        )
        battery = AudioBibleQABattery(profile)
        ssl_battery = AudioBibleQABattery(ssl_profile)

        # Pick donor language for real cross-language C3 (foreign splice) & C4 (different narrator)
        other_isos = [o for o in manifest["languages"] if o != iso]
        donor_iso = other_isos[0]
        donor_bank = heldout_wav_bank[donor_iso]

        # --- Part A: Clean Human GT + 8-Corruption Gauntlet ---
        gt_reports = []
        gt_unit_seqs = []
        for idx, h in enumerate(info["heldout_gt"]):
            w, sr = load_wav_mono(h["wav"], 16000)
            u_ssl = lang_units[iso].get(h["vref"])
            rep_raw = battery.audit_verse(
                item_id=f"{iso}_gt_{idx}",
                vref=h["vref"],
                track="Human_Studio_GT",
                wav=w,
                sr=sr,
                source_text=h["source_text"],
                speaker_emb=emb_map.get(h["wav"]) if use_ge2e else None,
            )
            # Upgrade A05/A06 with SSL units when available on clean human verse
            if u_ssl and ssl_profile is not profile:
                g5_ssl = ssl_battery.gate_a05_phonotactic_nativeness_and_foreign_leak(w, sr, units=u_ssl)
                g6_ssl = ssl_battery.gate_a06_blind_indirect_triangulation(w, sr, source_text=h["source_text"], units=u_ssl)
                rep_raw.gates[4] = g5_ssl
                rep_raw.gates[5] = g6_ssl
                active = [g for g in rep_raw.gates if g.verdict != "SKIP"]
                rep_raw.pass_count = sum(1 for g in active if g.verdict == "PASS")
                rep_raw.overall_verdict = (
                    "FAIL" if any(g.verdict == "FAIL" for g in active) else ("WARN" if any(g.verdict == "WARN" for g in active) else "PASS")
                )
            gt_reports.append(rep_raw)
            gt_unit_seqs.append(profile.quantize_audio_to_units(w, sr))
            clean_verdicts_all.append(rep_raw.overall_verdict)
            rep_d = rep_raw.to_dict()

            # Add first 3 clean verses per language to HTML viewer
            if idx < 3:
                d_view = dict(rep_d)
                d_view["audio_uri"] = encode_audio_data_uri(h["wav"])
                d_view["note"] = "Real human studio narrator (held-out non-Luke verse)"
                viewer_items.append(d_view)

            # Apply all 8 controlled corruptions to this clean human verse
            same_spk_swap = heldout_wav_bank[iso][(idx + 7) % len(heldout_wav_bank[iso])]
            foreign_donor = donor_bank[idx % len(donor_bank)]
            for kind, primary_gate, desc in CORRUPTION_META:
                if kind == "C2_verse_swap":
                    cw = apply_synthetic_corruption(w, sr, kind, donor_wav=same_spk_swap[1], seed=idx)
                    c_u = same_spk_swap[3]
                    c_spk = emb_map.get(info["heldout_gt"][(idx + 7) % len(info["heldout_gt"])]["wav"]) if use_ge2e else None
                elif kind == "C3_foreign_splice":
                    cw = apply_synthetic_corruption(w, sr, kind, donor_wav=foreign_donor[1], seed=idx)
                    # Splice foreign SSL units into middle of target SSL units too!
                    if u_ssl and foreign_donor[3]:
                        mid = len(u_ssl) // 2
                        fseg = foreign_donor[3][: max(15, len(foreign_donor[3]) // 3)]
                        c_u = u_ssl[:mid] + fseg + u_ssl[mid:]
                    else:
                        c_u = None
                    c_spk = None  # Force sliding-window spectral check on spliced audio
                elif kind == "C4_speaker_swap":
                    cw = apply_synthetic_corruption(w, sr, kind, donor_wav=foreign_donor[1], seed=idx)
                    c_u = foreign_donor[3]
                    c_spk = emb_map.get(manifest["languages"][donor_iso]["heldout_gt"][idx % len(donor_bank)]["wav"]) if use_ge2e else None
                else:
                    cw = apply_synthetic_corruption(w, sr, kind, seed=idx)
                    c_u = u_ssl[: max(10, int(0.42 * len(u_ssl)))] if (kind == "C1_omit_half" and u_ssl) else None
                    c_spk = None if kind in ("C5_room_reverb_noise", "C7_monotone_robot", "C8_clipping_gain") else (emb_map.get(h["wav"]) if use_ge2e else None)

                # For raw-signal corruptions without GE2E precomputed on the modified wav, use spectral fallback consistently
                use_bat = battery
                if use_ge2e and c_spk is None:
                    # Keep speaker embedding comparable to profile by skipping GE2E mismatch -> compute spectral-only profile check via A03 fallback
                    c_spk_emb = emb_map.get(h["wav"])
                else:
                    c_spk_emb = c_spk

                crep = use_bat.audit_verse(
                    item_id=f"{iso}_{kind}_{idx}",
                    vref=h["vref"],
                    track=f"Corrupt:{kind}",
                    wav=cw,
                    sr=sr,
                    source_text=h["source_text"],
                    speaker_emb=c_spk_emb if use_ge2e else None,
                )
                if c_u is not None and ssl_profile is not profile:
                    crep.gates[4] = ssl_battery.gate_a05_phonotactic_nativeness_and_foreign_leak(cw, sr, units=c_u)
                    crep.gates[5] = ssl_battery.gate_a06_blind_indirect_triangulation(cw, sr, source_text=h["source_text"], units=c_u)
                    active = [g for g in crep.gates if g.verdict != "SKIP"]
                    crep.pass_count = sum(1 for g in active if g.verdict == "PASS")
                    crep.overall_verdict = (
                        "FAIL" if any(g.verdict == "FAIL" for g in active) else ("WARN" if any(g.verdict == "WARN" for g in active) else "PASS")
                    )
                cd = crep.to_dict()
                gauntlet_clean_scores[kind].append(_extract_primary_anomaly_score(rep_d, primary_gate, kind))
                gauntlet_corrupt_scores[kind].append(_extract_primary_anomaly_score(cd, primary_gate, kind))
                gauntlet_clean_bat[kind].append(_battery_composite_anomaly(rep_d))
                gauntlet_corrupt_bat[kind].append(_battery_composite_anomaly(cd))
                gauntlet_detect_hits[kind].append(1 if crep.overall_verdict in ("WARN", "FAIL") else 0)

                # Save 1 showcase example per corruption (on btt idx==0) into the playable viewer!
                if iso == "btt" and idx == 0:
                    cwav_p = corrupt_wav_dir / f"btt_{kind}.wav"
                    sf.write(str(cwav_p), cw, sr)
                    cd_view = dict(cd)
                    cd_view["audio_uri"] = encode_audio_data_uri(cwav_p)
                    cd_view["note"] = f"Adversarial corruption test: {desc}"
                    viewer_items.append(cd_view)

        # Record Human GT track summary + A08 passage audit
        gt_a08 = battery.gate_a08_passage_macro_drift(gt_reports, unit_seqs=gt_unit_seqs)
        passage_audits.append({"track": "Human_Studio_GT", "language": iso, **gt_a08.to_dict()})
        track_summary_rows.append(_summarize_track("Human_Studio_GT", iso, gt_reports))

        # --- Part B: Audit Real AI Tracks (v3 Arm 1, Arm 2, Arm 3, and v4 F5-TTS Narrator Clone!) ---
        gt_by_vref = {h["vref"]: h for h in info["heldout_gt"]}
        ai_tracks: list[tuple[str, list[dict[str, Any]]]] = []
        for tname, arm_dir, ename in [
            ("v3_Arm1_NLLB_BPE", DATA_ROOT / "s2ut_v3_scale87" / "arm1_nllb", f"arm1_eval_{iso}.json"),
            ("v3_Arm2_Qwen3_BPE", DATA_ROOT / "s2ut_v3_scale87" / "arm2_qwen", f"arm2_eval_{iso}.json"),
            ("v3_Arm3_AudioICL", DATA_ROOT / "s2ut_v3_scale87" / "arm3_audio_icl", f"arm3_eval_{iso}.json"),
        ]:
            ep = arm_dir / ename
            if not ep.exists():
                continue
            ev = json.loads(ep.read_text(encoding="utf-8"))
            rows = [v for v in ev.get("verses", []) if v.get("vref") in gt_by_vref and v.get("wav") and Path(v["wav"]).exists()]
            if rows:
                ai_tracks.append((tname, rows))

        if info.get("f5_clones"):
            f5_rows = []
            for f in info["f5_clones"]:
                if f["vref"] in gt_by_vref and Path(f["wav"]).exists():
                    mms_info = f5_mms_map.get(iso, {}).get(f["vref"], {})
                    f5_rows.append(
                        {
                            "vref": f["vref"],
                            "wav": f["wav"],
                            "prompt_vref": f["prompt_vref"],
                            "mms_text": mms_info.get("mms_text"),
                            "chrf_vs_gold": mms_info.get("chrf_vs_gold"),
                        }
                    )
            if f5_rows:
                ai_tracks.append(("v4_F5TTS_NarratorClone", f5_rows))

        for tname, rows in ai_tracks:
            treps = []
            tunits = []
            for j, row in enumerate(rows):
                vref = row["vref"]
                gt_item = gt_by_vref[vref]
                w, sr = load_wav_mono(row["wav"], 16000)
                rep = battery.audit_verse(
                    item_id=f"{iso}_{tname}_{j}",
                    vref=vref,
                    track=tname,
                    wav=w,
                    sr=sr,
                    source_text=gt_item["source_text"],
                    speaker_emb=emb_map.get(row["wav"]) if use_ge2e else None,
                    asr_text=row.get("mms_text"),
                    reference_target_text=gt_item.get("target_text") or None,
                    asr_chrf=row.get("chrf_vs_gold"),
                )
                treps.append(rep)
                tunits.append(profile.quantize_audio_to_units(w, sr))
                if j < 3:
                    dv = rep.to_dict()
                    dv["audio_uri"] = encode_audio_data_uri(row["wav"])
                    dv["note"] = (
                        f"Zero-shot F5-TTS narrator voice clone from 1 Luke clip ({row.get('prompt_vref')})"
                        if tname == "v4_F5TTS_NarratorClone"
                        else f"87-language S2ST output ({tname})"
                    )
                    viewer_items.append(dv)
            ta08 = battery.gate_a08_passage_macro_drift(treps, unit_seqs=tunits)
            passage_audits.append({"track": tname, "language": iso, **ta08.to_dict()})
            track_summary_rows.append(_summarize_track(tname, iso, treps))
            print(f"  [{iso} | {tname}] n={len(treps)} | pass_rate={track_summary_rows[-1]['pass_rate']*100:.1f}% | mean_narrator_sim={track_summary_rows[-1]['mean_narrator_sim']:.3f} | A08={ta08.verdict}")

    # Compute Gauntlet AUROC Summary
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
        "corruptions": gauntlet_rows,
    }

    # Save clean benchmark summary JSON (ZERO copyrighted scripture text!)
    summary_out = {
        "benchmark": "open_8gate_blind_audio_bible_qa_v1",
        "elapsed_s": round(time.time() - t0, 1),
        "gauntlet": gauntlet_summary,
        "tracks": track_summary_rows,
        "passages_a08": passage_audits,
    }
    (OUT_ROOT / "qa_benchmark_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")

    # Build interactive self-contained HTML viewer
    html_str = build_audio_qa_viewer_html(
        title="Open 8-Gate Blind Audio Bible QA Audit Viewer (A01–A08)",
        subtitle="Deterministic, zero-target-text blind audio QA calibrated on Luke · 4 unseen studio languages (btt, abi, asm, pap) · 8-Corruption Gauntlet + v3 S2ST + F5-TTS Narrator Clone",
        items=viewer_items,
        gauntlet_summary=gauntlet_summary,
        track_summary=track_summary_rows,
        passage_audits=passage_audits,
    )
    html_path = OUT_ROOT / "audio_qa_viewer.html"
    html_path.write_text(html_str, encoding="utf-8")
    print(f"\n[Stage2] DONE in {time.time() - t0:.1f}s!")
    print(f"  Summary JSON: {OUT_ROOT / 'qa_benchmark_summary.json'}")
    print(f"  HTML Viewer:  {html_path} ({html_path.stat().st_size / (1024*1024):.2f} MB)")
    print("\n=== GAUNTLET AUROC SUMMARY ===")
    for row in gauntlet_rows:
        print(f"  {row['kind']:<22} | primary({row['primary_gate'][:3]})={row['primary_auroc']:.3f} | battery={row['battery_auroc']:.3f} | flagged={row['detect_rate_fail_or_warn']*100:5.1f}%")


def _summarize_track(track: str, iso: str, reports: list[Any]) -> dict[str, Any]:
    n = max(1, len(reports))
    spk_vals, nat_vals, iso_vals, lufs_vals = [], [], [], []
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
    }


if __name__ == "__main__":
    main()
