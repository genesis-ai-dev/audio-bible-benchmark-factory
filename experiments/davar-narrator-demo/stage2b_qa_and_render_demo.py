"""Stage 2b: Run 8-Gate Blind Audio Bible QA (ECAPA-TDNN + Praat + BS.1770 +
Audio-FastNat + Audio-FastIso) on all holdout verses and render the self-contained
Brad/Davar Blind A/B Karaoke Diff HTML Demo.

Runs in ims-toucan/venv (with speechbrain, parselmouth, pyloudnorm, soundfile).
"""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from speechbrain.pretrained import EncoderClassifier

REPO_SRC = Path(os.environ.get("AUDIO_FACTORY_SRC", str(Path(__file__).resolve().parents[2] / "src")))
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from audiofactory.karaoke_demo import build_karaoke_ab_demo_html
from audiofactory.qa_battery import (
    AudioBibleQABattery,
    NarratorReferenceProfile,
    ReferenceClip,
    load_wav_mono,
)
from audiofactory.qa_viewer import encode_audio_data_uri

DATA_ROOT = Path(os.environ.get("AUDIO_FACTORY_DATA", "data"))
OUT_ROOT = DATA_ROOT / "davar_narrator_demo_v1"
LANGS = [x.strip() for x in os.environ.get("F5_DEMO_LANGS", "btt,asm").split(",") if x.strip()]


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(DATA_ROOT / "hf-cache" / "ecapa_voxceleb"),
        run_opts={"device": device},
    )

    def embed_ecapa(wav: np.ndarray) -> np.ndarray:
        x = np.asarray(wav, dtype=np.float32)
        if len(x) < 4000:
            x = np.pad(x, (0, 4000 - len(x)))
        with torch.no_grad():
            e = clf.encode_batch(torch.from_numpy(x).unsqueeze(0).to(device)).squeeze().cpu().numpy().astype(np.float32)
        return e / (float(np.linalg.norm(e)) + 1e-8)

    language_summaries: list[dict[str, Any]] = []
    demo_verses: list[dict[str, Any]] = []
    clean_metrics_export: dict[str, Any] = {"languages": {}}

    for iso in LANGS:
        mpath = OUT_ROOT / iso / f"demo_manifest_{iso}.json"
        kpath = OUT_ROOT / iso / f"ctc_karaoke_{iso}.json"
        if not mpath.exists() or not kpath.exists():
            continue
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        karaoke = json.loads(kpath.read_text(encoding="utf-8"))
        k_by_vref = {v["vref"]: v for v in karaoke["verses"]}

        # Calibrate 8-Gate QA strictly on the 80 Luke reference clips
        refs: list[ReferenceClip] = []
        for r in manifest["luke_refs"]:
            w, sr = load_wav_mono(r["wav"], 16000)
            refs.append(ReferenceClip(vref=r["vref"], wav=w, sr=sr, source_text=r["source_text"], speaker_emb=embed_ecapa(w)))
        profile = NarratorReferenceProfile(language=iso, vq_k=64).fit(
            refs, speaker_backend_name="deterministic:SpeechBrain-ECAPA-TDNN"
        )
        battery = AudioBibleQABattery(profile)

        h_chrfs, z_chrfs, f_chrfs, f_vs_h_chrfs = [], [], [], []
        h_ecapas, f_ecapas, f_exact_close, h_gates, f_gates = [], [], [], [], []

        for idx, item in enumerate(manifest["holdout_verses"]):
            vref = item["vref"]
            krow = k_by_vref.get(vref)
            if not krow:
                continue

            tracks_out: dict[str, Any] = {}
            for tkey, wkey, label in [
                ("human", "gt_wav", "Human_Studio_GT"),
                ("zs", "zs_wav", "ZeroShot_F5TTS"),
                ("ft", "ft_wav", "Luke45ep_F5TTS"),
            ]:
                w, sr = load_wav_mono(item[wkey], 16000)
                emb = embed_ecapa(w)
                tk = krow[tkey]
                rep = battery.audit_verse(
                    item_id=f"{iso}_{tkey}_{idx}",
                    vref=vref,
                    track=label,
                    wav=w,
                    sr=sr,
                    source_text=item["source_text"],
                    speaker_emb=emb,
                    asr_text=tk["mms_text"],
                    reference_target_text=item["target_text"],
                    asr_chrf=tk["chrf_vs_gold"],
                )
                gmap = {g.gate: g.metrics for g in rep.gates}
                esim = float(gmap["A03_narrator_voice_identity"]["narrator_sim"])
                tracks_out[tkey] = {
                    "duration_s": tk["duration_s"],
                    "audio_uri": encode_audio_data_uri(item[wkey]),
                    "chrf_vs_gold": tk["chrf_vs_gold"],
                    "chrf_vs_human": tk["chrf_vs_human"],
                    "ecapa_sim": round(esim, 4),
                    "diff_vs_gold": tk["diff_vs_gold"],
                    "diff_vs_human": tk["diff_vs_human"],
                    "qa": rep.to_dict(),
                }
                if tkey == "human":
                    h_chrfs.append(tk["chrf_vs_gold"])
                    h_ecapas.append(esim)
                    h_gates.append(rep.pass_count)
                elif tkey == "zs":
                    z_chrfs.append(tk["chrf_vs_gold"])
                elif tkey == "ft":
                    f_chrfs.append(tk["chrf_vs_gold"])
                    f_vs_h_chrfs.append(tk["chrf_vs_human"])
                    f_ecapas.append(esim)
                    f_gates.append(rep.pass_count)
                    f_exact_close.append(tk["diff_vs_gold"]["summary"]["exact_or_close_rate"])

            demo_verses.append(
                {
                    "id": f"{iso}_{idx}",
                    "iso": iso,
                    "lang_name": manifest["name"],
                    "vref": vref,
                    "target_text": item["target_text"],
                    "source_text": item["source_text"],
                    "tracks": tracks_out,
                }
            )

        lsum = {
            "iso": iso,
            "name": manifest["name"],
            "train_book": manifest["train_book"],
            "n_train_verses": manifest["n_train_verses"],
            "train_hours": manifest["train_hours"],
            "holdout_book": manifest["holdout_book"],
            "n_holdout": len(f_chrfs),
            "epochs": manifest["epochs"],
            "lr": manifest["lr"],
            "human_chrf": round(float(np.mean(h_chrfs)), 2) if h_chrfs else None,
            "zs_chrf": round(float(np.mean(z_chrfs)), 2) if z_chrfs else None,
            "ft_chrf": round(float(np.mean(f_chrfs)), 2) if f_chrfs else None,
            "ft_vs_human_chrf": round(float(np.mean(f_vs_h_chrfs)), 2) if f_vs_h_chrfs else None,
            "human_ecapa": round(float(np.mean(h_ecapas)), 4) if h_ecapas else None,
            "ft_ecapa": round(float(np.mean(f_ecapas)), 4) if f_ecapas else None,
            "human_mean_gates": round(float(np.mean(h_gates)), 2) if h_gates else None,
            "ft_mean_gates": round(float(np.mean(f_gates)), 2) if f_gates else None,
            "ft_exact_close_pct": round(float(np.mean(f_exact_close)), 4) if f_exact_close else None,
        }
        language_summaries.append(lsum)
        clean_metrics_export["languages"][iso] = lsum
        print(f"[Stage2b | {iso}] Summary: {json.dumps(lsum)}")

    html_doc = build_karaoke_ab_demo_html(
        title="Davar Narrator-Clone Holdout Demo — Blind A/B + Live Karaoke Word Diff + 8-Gate QA",
        subtitle="Zero-leakage holdout test: F5-TTS trained strictly on the Gospel of Luke (~3.3 hrs) and tested blindly on unseen Acts (Bete-Bendi) & Mark (Assamese) by the exact same studio narrator.",
        language_summaries=language_summaries,
        verses=demo_verses,
    )
    out_html = OUT_ROOT / "brad_davar_holdout_demo.html"
    out_html.write_text(html_doc, encoding="utf-8")
    (OUT_ROOT / "davar_demo_summary.json").write_text(json.dumps(clean_metrics_export, indent=2), encoding="utf-8")
    print(f"\n[Stage2b] DONE in {time.time() - t0:.1f}s -> {out_html} ({out_html.stat().st_size / (1024*1024):.2f} MB)")


if __name__ == "__main__":
    main()
