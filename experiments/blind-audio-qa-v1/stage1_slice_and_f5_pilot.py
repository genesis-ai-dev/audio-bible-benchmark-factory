"""Stage 1: Slice held-out & Luke studio WAVs, run F5-TTS narrator-clone pilot,
and extract GE2E neural speaker embeddings (Resemblyzer) on GPU 1.

Runs in tts-service/.venv (which has f5_tts, resemblyzer, librosa, soundfile, torch).
"""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf

DATA_ROOT = Path(os.environ.get("AUDIO_FACTORY_DATA", "data"))
OUT_ROOT = DATA_ROOT / "blind_audio_qa_v1"

HELDOUT = {
    "btt": "BTTPDTN1DA",
    "abi": "ABIWBTN1DA",
    "asm": "ASMDPIN1DA",
    "pap": "PAPTBLN1DA",
}


def load_chapter_texts(fileset_id: str, book: str, chapter: int) -> dict[int, str]:
    p = DATA_ROOT / "s2ut_meta" / fileset_id / f"{book}_{chapter:03d}_txt.json"
    if not p.exists():
        return {}
    rows = json.loads(p.read_text(encoding="utf-8"))
    out: dict[int, str] = {}
    for r in rows:
        try:
            vs = int(r.get("verse_start", 0))
            txt = str(r.get("verse_text") or "").strip()
            if vs > 0 and txt:
                out[vs] = txt
        except (TypeError, ValueError):
            continue
    return out


def load_chapter_spans(fileset_id: str, book: str, chapter: int, chap_dur_s: float) -> dict[int, tuple[float, float]]:
    p = DATA_ROOT / "s2ut_meta" / fileset_id / f"{book}_{chapter:03d}_ts.json"
    if not p.exists():
        return {}
    rows = json.loads(p.read_text(encoding="utf-8"))
    pts: list[tuple[int, float]] = []
    for r in rows:
        try:
            vs = int(r.get("verse_start", -1))
            ts = float(r.get("timestamp", -1))
            if vs >= 0 and ts >= 0:
                pts.append((vs, ts))
        except (TypeError, ValueError):
            continue
    pts.sort(key=lambda x: x[1])
    spans: dict[int, tuple[float, float]] = {}
    for i, (vs, t0) in enumerate(pts):
        if vs <= 0:
            continue
        t1 = pts[i + 1][1] if i + 1 < len(pts) else chap_dur_s
        if 1.0 <= (t1 - t0) <= 24.0:
            spans[vs] = (t0, t1)
    return spans


def slice_verse_wav(mp3_path: Path, t0: float, t1: float, out_wav: Path) -> bool:
    if out_wav.exists() and out_wav.stat().st_size > 1000:
        return True
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "ffmpeg",
        "-y",
        "-loglevel",
        "error",
        "-ss",
        f"{t0:.3f}",
        "-to",
        f"{t1:.3f}",
        "-i",
        str(mp3_path),
        "-ac",
        "1",
        "-ar",
        "16000",
        str(out_wav),
    ]
    res = subprocess.run(cmd, check=False)
    return res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 1000


def get_audio_dur(mp3_path: Path) -> float:
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-show_entries",
        "format=duration",
        "-of",
        "default=noprint_wrappers=1:nokey=1",
        str(mp3_path),
    ]
    out = subprocess.check_output(cmd, text=True).strip()
    return float(out)


def main() -> None:
    t_start = time.time()
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    clips_root = OUT_ROOT / "gt_wavs"
    f5_root = OUT_ROOT / "f5_wavs"
    clips_root.mkdir(parents=True, exist_ok=True)
    f5_root.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, Any] = {"languages": {}}

    # 1. Slice Luke reference clips (~70 per lang) + 25 held-out non-Luke GT clips (matching v3 eval vrefs!)
    for iso, fs in HELDOUT.items():
        print(f"\n[Stage1] Slicing {iso} ({fs})...")
        arm2_eval_p = DATA_ROOT / "s2ut_v3_scale87" / "arm2_qwen" / f"arm2_eval_{iso}.json"
        eval_vrefs: list[str] = []
        if arm2_eval_p.exists():
            ev = json.loads(arm2_eval_p.read_text(encoding="utf-8"))
            eval_vrefs = [v["vref"] for v in ev.get("verses", [])[:30]]

        # Slice Luke chapters 1..8 (clean studio narrator reference bank)
        luke_refs: list[dict[str, Any]] = []
        for ch in range(1, 10):
            mp3 = DATA_ROOT / "raw" / fs / f"LUK_{ch:03d}.mp3"
            if not mp3.exists():
                continue
            dur = get_audio_dur(mp3)
            spans = load_chapter_spans(fs, "LUK", ch, dur)
            eng_txts = load_chapter_texts("ENGESVN1DA", "LUK", ch)
            tgt_txts = load_chapter_texts(fs, "LUK", ch)
            for vs in sorted(spans.keys()):
                if len(luke_refs) >= 80:
                    break
                t0, t1 = spans[vs]
                if vs not in eng_txts:
                    continue
                vref = f"LUK {ch}:{vs}"
                out_w = clips_root / iso / "luke" / f"LUK_{ch}_{vs}.wav"
                if slice_verse_wav(mp3, t0, t1, out_w):
                    luke_refs.append(
                        {
                            "vref": vref,
                            "wav": str(out_w),
                            "duration_s": round(t1 - t0, 3),
                            "source_text": eng_txts[vs],
                            "target_text": tgt_txts.get(vs, ""),
                        }
                    )
            if len(luke_refs) >= 80:
                break

        # Slice held-out non-Luke GT clips matching v3 eval vrefs
        heldout_clips: list[dict[str, Any]] = []
        chap_cache: dict[tuple[str, int], tuple[Path, dict[int, tuple[float, float]], dict[int, str], dict[int, str]]] = {}
        for vref in eval_vrefs:
            if len(heldout_clips) >= 25:
                break
            book, rest = vref.split(" ")
            ch_s, vs_s = rest.split(":")
            ch, vs = int(ch_s), int(vs_s)
            key = (book, ch)
            if key not in chap_cache:
                mp3 = DATA_ROOT / "raw" / fs / f"{book}_{ch:03d}.mp3"
                if not mp3.exists():
                    continue
                dur = get_audio_dur(mp3)
                chap_cache[key] = (
                    mp3,
                    load_chapter_spans(fs, book, ch, dur),
                    load_chapter_texts("ENGESVN1DA", book, ch),
                    load_chapter_texts(fs, book, ch),
                )
            mp3, spans, eng_txts, tgt_txts = chap_cache[key]
            if vs not in spans or vs not in eng_txts:
                continue
            t0, t1 = spans[vs]
            out_w = clips_root / iso / "heldout" / f"{book}_{ch}_{vs}.wav"
            if slice_verse_wav(mp3, t0, t1, out_w):
                heldout_clips.append(
                    {
                        "vref": vref,
                        "book": book,
                        "chapter": ch,
                        "verse": vs,
                        "wav": str(out_w),
                        "duration_s": round(t1 - t0, 3),
                        "source_text": eng_txts[vs],
                        "target_text": tgt_txts.get(vs, ""),
                    }
                )
        print(f"  {iso}: {len(luke_refs)} Luke refs, {len(heldout_clips)} held-out GT clips")
        manifest["languages"][iso] = {
            "fileset_id": fs,
            "luke_refs": luke_refs,
            "heldout_gt": heldout_clips,
            "f5_clones": [],
        }

    # 2. Run F5-TTS Zero-Shot Narrator-Clone Pilot (Brad's Use Case #1!) on pap & btt
    print("\n[Stage1] Loading F5TTS_v1_Base on GPU for Davar-style Narrator Clone Pilot (pap, btt)...")
    try:
        from f5_tts.api import F5TTS

        f5 = F5TTS(model="F5TTS_v1_Base", device="cuda")
        for iso in ("pap", "btt"):
            lrefs = manifest["languages"][iso]["luke_refs"]
            # Pick a clean 6-10s Luke clip with target text as narrator prompt
            prompt_clip = next(
                (r for r in lrefs if 6.0 <= r["duration_s"] <= 10.5 and len(r.get("target_text", "")) >= 30),
                None,
            )
            if prompt_clip is None:
                print(f"  [F5] No suitable Luke prompt with target_text for {iso}, skipping.")
                continue
            print(f"  [F5] {iso} narrator prompt: {prompt_clip['vref']} ({prompt_clip['duration_s']}s)")
            for item in manifest["languages"][iso]["heldout_gt"][:12]:
                gen_txt = item.get("target_text", "").strip()
                if not gen_txt:
                    continue
                vslug = item["vref"].replace(" ", "_").replace(":", "_")
                out_w = f5_root / iso / f"{vslug}_f5clone.wav"
                out_w.parent.mkdir(parents=True, exist_ok=True)
                if not out_w.exists():
                    wav_out, sr_out, _ = f5.infer(
                        ref_file=prompt_clip["wav"],
                        ref_text=prompt_clip["target_text"],
                        gen_text=gen_txt,
                        nfe_step=32,
                        seed=42,
                    )
                    wav16 = librosa.resample(np.asarray(wav_out, dtype=np.float32), orig_sr=sr_out, target_sr=16000)
                    sf.write(str(out_w), wav16, 16000)
                manifest["languages"][iso]["f5_clones"].append(
                    {
                        "vref": item["vref"],
                        "wav": str(out_w),
                        "prompt_vref": prompt_clip["vref"],
                    }
                )
            print(f"  [F5] {iso}: generated {len(manifest['languages'][iso]['f5_clones'])} narrator-cloned clips.")
        del f5
    except (ImportError, RuntimeError, OSError, ValueError) as exc:
        print(f"  [F5] Warning: F5-TTS pilot encountered error: {exc}")

    # 3. Extract Resemblyzer GE2E 256-D speaker embeddings for all clips + v3 arms + F5 clones
    print("\n[Stage1] Extracting Resemblyzer GE2E speaker embeddings for all clips...")
    from resemblyzer import VoiceEncoder, preprocess_wav

    enc = VoiceEncoder(device="cuda")
    emb_dict: dict[str, np.ndarray] = {}

    def _embed_path(p_str: str) -> None:
        if p_str in emb_dict:
            return
        p = Path(p_str)
        if not p.exists():
            return
        try:
            w = preprocess_wav(p)
            if len(w) < 4000:
                return
            emb_dict[p_str] = enc.embed_utterance(w).astype(np.float32)
        except (RuntimeError, OSError, ValueError) as exc:
            print(f"  [GE2E] Skipping {p.name}: {exc}")

    for iso, info in manifest["languages"].items():
        for r in info["luke_refs"]:
            _embed_path(r["wav"])
        for h in info["heldout_gt"]:
            _embed_path(h["wav"])
        for f in info["f5_clones"]:
            _embed_path(f["wav"])
        # Also embed v3 Arm 1, Arm 2, Arm 3 wavs for those held-out vrefs
        vref_set = {h["vref"] for h in info["heldout_gt"]}
        for arm_dir, eval_name in [
            (DATA_ROOT / "s2ut_v3_scale87" / "arm1_nllb", f"arm1_eval_{iso}.json"),
            (DATA_ROOT / "s2ut_v3_scale87" / "arm2_qwen", f"arm2_eval_{iso}.json"),
            (DATA_ROOT / "s2ut_v3_scale87" / "arm3_audio_icl", f"arm3_eval_{iso}.json"),
        ]:
            ep = arm_dir / eval_name
            if not ep.exists():
                continue
            ev = json.loads(ep.read_text(encoding="utf-8"))
            for v in ev.get("verses", []):
                if v.get("vref") in vref_set and v.get("wav"):
                    _embed_path(v["wav"])

    np.savez_compressed(str(OUT_ROOT / "resemblyzer_embs.npz"), **emb_dict)
    (OUT_ROOT / "stage1_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\n[Stage1] DONE in {time.time() - t_start:.1f}s. Saved {len(emb_dict)} GE2E speaker embeddings.")


if __name__ == "__main__":
    main()
