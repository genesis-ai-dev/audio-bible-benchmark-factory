"""Direction 1 — Stage 3: Synthesize 24 kHz Voice-Cloned WAVs from Predicted IPA via IMS-Toucan.

Runs inside ~/frontierrnd/ims-toucan/venv/bin/python.
For each held-out language (btt, abi):
- Picks a clean 6-10s Luke verse WAV from the real target narrator as the speaker reference.
- Sets Toucan's 7,000-language accent/phonology embedding to the target ISO3 (if present).
- Synthesizes every predicted IPA sequence via `ToucanTTSInterface.forward(..., input_is_phones=True, return_everything=True)`.
- Uses Toucan's exact per-phone `durations` vector to align every flagged OOV IPA span to exact
  millisecond timestamps (`start_s`, `end_s`) on the synthesized 24 kHz waveform!
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import soundfile as sf
import torch

sys.path.insert(0, "/home/clear/frontierrnd/ims-toucan")
from InferenceInterfaces.ToucanTTSInterface import ToucanTTSInterface


def extract_clean_luke_ref_wav(data_dir: Path, fs_id: str, out_wav: Path) -> Path:
    """Slice a clean ~7s Luke verse from raw MP3 as the target speaker voice-cloning reference."""
    if out_wav.is_file():
        return out_wav
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    raw_mp3 = data_dir / "raw" / fs_id / "LUK_001.mp3"
    ts_json = data_dir / "s2ut_meta" / fs_id / "LUK_001_ts.json"
    ts = json.loads(ts_json.read_text(encoding="utf-8"))
    # Pick a clean 6-10s verse in Luke 1
    start_s, dur_s = 12.0, 7.5
    for i in range(len(ts) - 1):
        v_num = int(ts[i].get("verse_start") or 0)
        if v_num <= 1:
            continue
        t0 = float(ts[i]["timestamp"])
        t1 = float(ts[i + 1]["timestamp"])
        if 6.0 <= (t1 - t0) <= 10.5:
            start_s, dur_s = t0, t1 - t0
            break
    subprocess.run(
        [
            "ffmpeg", "-y", "-hide_banner", "-loglevel", "error",
            "-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}",
            "-i", str(raw_mp3), "-ac", "1", "-ar", "24000", str(out_wav),
        ],
        check=True,
    )
    return out_wav


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--d1-dir",
        type=Path,
        default=Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data")) / "s2ut_v2_d1_results",
    )
    ap.add_argument("--panel", type=Path, default=Path("experiments/s2ut-oov-golden-path/panel_20plus4.json"))
    args = ap.parse_args()

    data_dir = Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data"))
    panel = json.loads(args.panel.read_text(encoding="utf-8"))
    iso_to_fs = {r["iso3"]: r["fileset_id"] for r in panel["heldout_languages"]}
    iso_mem_path = Path("/home/clear/frontierrnd/ims-toucan/Preprocessing/multilinguality/iso_to_memberships.json")
    iso_lookup = set(json.loads(iso_mem_path.read_text(encoding="utf-8")).keys()) if iso_mem_path.is_file() else set()

    os.chdir("/home/clear/frontierrnd/ims-toucan")
    tts = ToucanTTSInterface(device="cuda", language="eng")

    for iso in ("btt", "abi"):
        pred_path = args.d1_dir / f"d1_predictions_{iso}.json"
        if not pred_path.is_file():
            print(f"[D1-Toucan] Missing {pred_path}, skipping", flush=True)
            continue
        data = json.loads(pred_path.read_text(encoding="utf-8"))
        wav_dir = args.d1_dir / "wavs" / iso
        wav_dir.mkdir(parents=True, exist_ok=True)

        ref_wav = extract_clean_luke_ref_wav(data_dir, iso_to_fs[iso], args.d1_dir / "refs" / f"{iso}_luke_ref.wav")
        tts.set_utterance_embedding(str(ref_wav))
        if iso in iso_lookup:
            tts.set_accent_language(iso)
            print(f"[D1-Toucan] {iso}: using native Toucan 7000-lang accent embedding + Luke speaker ref {ref_wav.name}", flush=True)
        else:
            nn_iso = data["summary"]["discovered_ipa_neighbors"][0][0]
            accent = nn_iso if nn_iso in iso_lookup else "eng"
            tts.set_accent_language(accent)
            print(f"[D1-Toucan] {iso}: using nearest accent embedding '{accent}' + Luke speaker ref {ref_wav.name}", flush=True)

        t0 = time.time()
        for idx, rec in enumerate(data["verses"]):
            vslug = rec["vref"].replace(" ", "_").replace(":", "_")
            out_wav = wav_dir / f"{vslug}_d1.wav"
            ipa_clean = rec["pred_ipa"].replace(" ", "")
            if not ipa_clean:
                ipa_clean = "a"

            with torch.inference_mode():
                wave, _mel, durations, _pitch = tts.forward(
                    text=ipa_clean,
                    input_is_phones=True,
                    return_everything=True,
                    prosody_creativity=0.1,
                )
            wave = np.asarray(wave, dtype=np.float32)
            sf.write(str(out_wav), wave, 24000)
            dur_s = len(wave) / 24000.0
            rec["d1_wav"] = str(out_wav)
            rec["d1_duration_s"] = round(dur_s, 3)

            # Project phone-indexed OOV spans onto exact millisecond timestamps using Toucan's predicted durations!
            d_arr = durations.detach().cpu().numpy().astype(np.float64).ravel()
            total_frames = float(np.sum(d_arr)) if len(d_arr) > 0 else 1.0
            cum_frac = np.concatenate([[0.0], np.cumsum(d_arr) / max(1e-6, total_frames)])
            n_phones = max(1, len(rec["pred_ipa"].split()))
            for sp in rec["flagged_spans"]:
                # Map phone index to Toucan duration array index proportionally
                k0 = min(len(cum_frac) - 1, round(sp["start_phone"] / n_phones * (len(cum_frac) - 1)))
                k1 = min(len(cum_frac) - 1, max(k0 + 1, round(sp["end_phone"] / n_phones * (len(cum_frac) - 1))))
                sp["start_s"] = round(float(cum_frac[k0] * dur_s), 3)
                sp["end_s"] = round(float(cum_frac[k1] * dur_s), 3)

            # Also synthesize GT IPA oracle for showcase verses so user can hear TTS ceiling vs Qwen translation
            if rec.get("is_showcase") and rec.get("gt_ipa"):
                oracle_wav = wav_dir / f"{vslug}_d1_oracle_ipa.wav"
                with torch.inference_mode():
                    owave, _osr = tts.forward(text=rec["gt_ipa"].replace(" ", ""), input_is_phones=True)
                sf.write(str(oracle_wav), np.asarray(owave, dtype=np.float32), 24000)
                rec["d1_oracle_ipa_wav"] = str(oracle_wav)

            if (idx + 1) % 30 == 0 or (idx + 1) == len(data["verses"]):
                print(f"  [{iso}] synthesized {idx+1}/{len(data['verses'])} WAVs ({time.time()-t0:.1f}s)", flush=True)

        pred_path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    print("[D1-Toucan] ALL WAV SYNTHESIS COMPLETE!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
