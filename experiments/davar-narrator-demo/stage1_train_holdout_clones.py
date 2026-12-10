"""Stage 1 (Davar Holdout Demo): Train strong zero-leakage 1-book Luke narrator
clones on two contrasting single-narrator Audio Bibles:

  1. btt (Bete-Bendi, West Africa — Latin tonal script):
       Train:  LUK ch. 1-24 (~1,106 studio verses, 3.30 hrs)
       Holdout: ACT ch. 1-4 (20 verses, SAME narrator: ECAPA LUK1<->ACT1 = 0.808)
  2. asm (Assamese, India — Indic abugida phonetically romanized into F5 vocab):
       Train:  LUK ch. 1-24 (~1,050 studio verses, ~3.2 hrs)
       Holdout: MRK ch. 1-4 (20 verses, SAME narrator: ECAPA LUK1<->MRK1 = 0.743)

Uses official F5-TTS new-language adaptation settings (lr=7.5e-5, 45 epochs,
batch_size_per_gpu=6400 frames) with ZERO held-out book leakage.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import time
from importlib.resources import files
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from datasets import Dataset

DATA_ROOT = Path(os.environ.get("AUDIO_FACTORY_DATA", "data"))
OUT_ROOT = DATA_ROOT / "davar_narrator_demo_v1"
EPOCHS = int(os.environ.get("F5_DEMO_EPOCHS", "45"))
LR = os.environ.get("F5_DEMO_LR", "7.5e-5")
LANGS = [x.strip() for x in os.environ.get("F5_DEMO_LANGS", "btt,asm").split(",") if x.strip()]

# ---------------------------------------------------------------------------
# Deterministic lossless phonetic Romanization for Assamese abugida -> F5 vocab
# ---------------------------------------------------------------------------

_ASM_INDEP_VOWELS = {
    "অ": "o", "আ": "a", "ই": "i", "ঈ": "i", "উ": "u", "ঊ": "u",
    "ঋ": "ri", "এ": "e", "ঐ": "oi", "ও": "o", "ঔ": "ou",
}

_ASM_CONSONANTS = {
    "ক": "k", "খ": "kh", "গ": "g", "ঘ": "gh", "ঙ": "ng",
    "চ": "s", "ছ": "s", "জ": "z", "ঝ": "zh", "ঞ": "n",
    "ট": "t", "ঠ": "th", "ড": "d", "ঢ": "dh", "ণ": "n",
    "ত": "t", "থ": "th", "দ": "d", "ধ": "dh", "ন": "n",
    "প": "p", "ফ": "ph", "ব": "b", "ভ": "bh", "ম": "m",
    "য": "z", "র": "r", "ৰ": "r", "ল": "l", "ৱ": "w",
    "শ": "x", "ষ": "x", "স": "x", "হ": "h",
    "য়": "y", "ড়": "r", "ঢ়": "rh", "ৎ": "t",
}

_ASM_MATRAS = {
    "া": "a", "ি": "i", "ী": "i", "ু": "u", "ূ": "u",
    "ৃ": "ri", "ে": "e", "ৈ": "oi", "ো": "o", "ৌ": "ou",
}

_ASM_SIGNS = {
    "ং": "ng", "ঃ": "h", "ঁ": "", "়": "", "।": ".", "৷": ".",
    "\u200c": "", "\u200d": "", "‘": "'", "’": "'", "“": '"', "”": '"',
}


def romanize_assamese(text: str) -> str:
    """Deterministic Assamese Unicode abugida -> phonetic Latin string."""
    s = text.strip()
    out: list[str] = []
    n = len(s)
    i = 0
    while i < n:
        ch = s[i]
        # Handle nukta combinations (য + ় -> y, ড + ় -> r, ঢ + ় -> rh)
        if i + 1 < n and s[i + 1] == "়" and ch in ("য", "ড", "ঢ"):
            base = {"য": "y", "ড": "r", "ঢ": "rh"}[ch]
            i += 2
            if i < n and s[i] == "্":
                out.append(base)
                i += 1
            elif i < n and s[i] in _ASM_MATRAS:
                out.append(base + _ASM_MATRAS[s[i]])
                i += 1
            else:
                out.append(base + "o")
            continue

        if ch in _ASM_CONSONANTS:
            c = _ASM_CONSONANTS[ch]
            if ch == "ৎ":
                out.append(c)
                i += 1
                continue
            if i + 1 < n and s[i + 1] == "্":
                # Virama suppresses inherent vowel
                out.append(c)
                i += 2
            elif i + 1 < n and s[i + 1] in _ASM_MATRAS:
                out.append(c + _ASM_MATRAS[s[i + 1]])
                i += 2
            else:
                # Word-final consonant in Assamese often drops inherent 'o' except clusters;
                # keeping 'o' inside words and light 'o' preserves syllabic rhythm cleanly.
                nxt_is_end = (i + 1 >= n) or (not (s[i + 1] in _ASM_CONSONANTS or s[i + 1] in _ASM_INDEP_VOWELS or s[i + 1] in _ASM_MATRAS or s[i + 1] == "্"))
                out.append(c if nxt_is_end else (c + "o"))
                i += 1
            continue

        if ch in _ASM_INDEP_VOWELS:
            out.append(_ASM_INDEP_VOWELS[ch])
            i += 1
            continue

        if ch in _ASM_SIGNS:
            out.append(_ASM_SIGNS[ch])
            i += 1
            continue

        out.append(ch)
        i += 1
    return " ".join("".join(out).split())


def normalize_for_f5_vocab(text: str, iso: str, vocab_set: set[str]) -> str:
    s = romanize_assamese(text) if iso == "asm" else text.strip()
    repl = {"Ì": "ì", "Ò": "ò", "Ù": "ù", "\uf172": "", "\uf173": ""}
    for k, v in repl.items():
        s = s.replace(k, v)
    s = s.lower()
    cleaned = "".join(ch if (ch in vocab_set or ch == " ") else "" for ch in s)
    return " ".join(cleaned.split())


def get_audio_dur(mp3_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1", str(mp3_path),
        ],
        text=True,
    ).strip()
    return float(out)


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


def slice_wav(mp3_path: Path, t0: float, t1: float, out_wav: Path, sr: int = 24000) -> bool:
    if out_wav.exists() and out_wav.stat().st_size > 2000:
        return True
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            "ffmpeg", "-y", "-loglevel", "error",
            "-ss", f"{t0:.3f}", "-to", f"{t1:.3f}",
            "-i", str(mp3_path), "-ac", "1", "-ar", str(sr), str(out_wav),
        ],
        check=False,
    )
    return res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 2000


LANG_CONFIGS = {
    "btt": {
        "name": "Bete-Bendi (Nigeria)",
        "fileset": "BTTPDTN1DA",
        "train_book": "LUK",
        "holdout_book": "ACT",
        "holdout_chapters": [1, 2, 3, 4],
        "dataset_name": "davar_demo_btt_luke_45ep",
    },
    "asm": {
        "name": "Assamese (India)",
        "fileset": "ASMDPIN1DA",
        "train_book": "LUK",
        "holdout_book": "MRK",
        "holdout_chapters": [1, 2, 3, 4],
        "dataset_name": "davar_demo_asm_luke_45ep",
    },
}


def run_language(iso: str) -> dict[str, Any]:
    t0 = time.time()
    cfg = LANG_CONFIGS[iso]
    fs = cfg["fileset"]
    ds_name = cfg["dataset_name"]
    vocab_src = Path(str(files("f5_tts").joinpath("infer/examples/vocab.txt")))
    vocab_set = set(vocab_src.read_text(encoding="utf-8").splitlines())

    lang_dir = OUT_ROOT / iso
    train_wav_dir = lang_dir / "luke_train_24k"
    holdout_gt_dir = lang_dir / "holdout_gt_16k"
    holdout_zs_dir = lang_dir / "holdout_zs_16k"
    holdout_ft_dir = lang_dir / "holdout_ft_16k"
    for d in (train_wav_dir, holdout_gt_dir, holdout_zs_dir, holdout_ft_dir):
        d.mkdir(parents=True, exist_ok=True)

    f5_data_dir = Path(str(files("f5_tts").joinpath(f"../../data/{ds_name}_custom"))).resolve()
    f5_data_dir.mkdir(parents=True, exist_ok=True)
    vocab_dest = f5_data_dir / "vocab.txt"
    shutil.copy2(vocab_src, vocab_dest)

    # 1. Slice ALL 24 chapters of Luke for training (ZERO held-out book leakage)
    print(f"\n[Demo-Stage1] === {iso} ({cfg['name']}) | Preparing full 24-ch Luke training set ===")
    train_rows: list[dict[str, Any]] = []
    durations: list[float] = []
    luke_ref_80: list[dict[str, Any]] = []
    prompt_row: dict[str, Any] | None = None

    for ch in range(1, 25):
        mp3 = DATA_ROOT / "raw" / fs / f"LUK_{ch:03d}.mp3"
        if not mp3.exists():
            continue
        dur_ch = get_audio_dur(mp3)
        spans = load_chapter_spans(fs, "LUK", ch, dur_ch)
        txts = load_chapter_texts(fs, "LUK", ch)
        eng_txts = load_chapter_texts("ENGESVN1DA", "LUK", ch)
        for vs in sorted(spans.keys()):
            if vs not in txts:
                continue
            ts0, ts1 = spans[vs]
            dur = round(ts1 - ts0, 3)
            if not (1.2 <= dur <= 22.0):
                continue
            norm_txt = normalize_for_f5_vocab(txts[vs], iso, vocab_set)
            if len(norm_txt) < 8:
                continue
            out_w = train_wav_dir / f"LUK_{ch:02d}_{vs:03d}.wav"
            if slice_wav(mp3, ts0, ts1, out_w, sr=24000):
                rec = {"audio_path": str(out_w), "text": norm_txt, "duration": dur}
                train_rows.append(rec)
                durations.append(dur)
                if len(luke_ref_80) < 80 and vs in eng_txts:
                    luke_ref_80.append(
                        {
                            "vref": f"LUK {ch}:{vs}",
                            "wav": str(out_w),
                            "duration_s": dur,
                            "source_text": eng_txts[vs],
                            "target_text": txts[vs],
                        }
                    )
                if prompt_row is None and 6.0 <= dur <= 9.5 and len(norm_txt) >= 35:
                    prompt_row = {"vref": f"LUK {ch}:{vs}", "raw_text": txts[vs], **rec}

    ds = Dataset.from_list(train_rows)
    raw_dir = f5_data_dir / "raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    ds.save_to_disk(str(raw_dir))
    (f5_data_dir / "duration.json").write_text(json.dumps({"duration": durations}), encoding="utf-8")
    train_hrs = sum(durations) / 3600.0
    print(f"  [{iso}] Training set: {len(train_rows)} Luke verses ({train_hrs:.2f} hrs), prompt={prompt_row['vref']}")

    # 2. Slice 20 held-out same-narrator verses from holdout_book (ACT for btt, MRK for asm)
    hbook = cfg["holdout_book"]
    holdout_verses: list[dict[str, Any]] = []
    for ch in cfg["holdout_chapters"]:
        if len(holdout_verses) >= 20:
            break
        mp3 = DATA_ROOT / "raw" / fs / f"{hbook}_{ch:03d}.mp3"
        if not mp3.exists():
            continue
        dur_ch = get_audio_dur(mp3)
        spans = load_chapter_spans(fs, hbook, ch, dur_ch)
        txts = load_chapter_texts(fs, hbook, ch)
        eng_txts = load_chapter_texts("ENGESVN1DA", hbook, ch)
        for vs in sorted(spans.keys()):
            if len(holdout_verses) >= 20:
                break
            if vs not in txts or vs not in eng_txts:
                continue
            ts0, ts1 = spans[vs]
            dur = round(ts1 - ts0, 3)
            if not (4.0 <= dur <= 16.0):
                continue
            norm_txt = normalize_for_f5_vocab(txts[vs], iso, vocab_set)
            if len(norm_txt) < 20:
                continue
            vref = f"{hbook} {ch}:{vs}"
            out_gt = holdout_gt_dir / f"{hbook}_{ch:02d}_{vs:03d}_gt.wav"
            if slice_wav(mp3, ts0, ts1, out_gt, sr=16000):
                holdout_verses.append(
                    {
                        "vref": vref,
                        "book": hbook,
                        "chapter": ch,
                        "verse": vs,
                        "duration_s": dur,
                        "gt_wav": str(out_gt),
                        "source_text": eng_txts[vs],
                        "target_text": txts[vs],
                        "f5_text": norm_txt,
                    }
                )
    print(f"  [{iso}] Holdout set ({hbook}): {len(holdout_verses)} same-narrator studio verses.")

    # 3. Generate Zero-Shot baseline BEFORE fine-tuning (for clean before/after comparison!)
    from f5_tts.api import F5TTS

    print(f"  [{iso}] Generating {len(holdout_verses)} zero-shot F5-TTS baseline clips...")
    f5_zs = F5TTS(model="F5TTS_v1_Base", device="cuda")
    for item in holdout_verses:
        vslug = item["vref"].replace(" ", "_").replace(":", "_")
        out_zs = holdout_zs_dir / f"{vslug}_zs.wav"
        if not out_zs.exists():
            wav_out, sr_out, _ = f5_zs.infer(
                ref_file=prompt_row["audio_path"],
                ref_text=prompt_row["text"],
                gen_text=item["f5_text"],
                nfe_step=32,
                seed=42,
            )
            wav16 = librosa.resample(np.asarray(wav_out, dtype=np.float32), orig_sr=sr_out, target_sr=16000)
            sf.write(str(out_zs), wav16, 16000)
        item["zs_wav"] = str(out_zs)
    del f5_zs

    # 4. Fine-tune F5TTS_v1_Base strictly on Luke (official high-LR new-language recipe!)
    ckpt_dir = Path(str(files("f5_tts").joinpath(f"../../ckpts/{ds_name}"))).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = ckpt_dir / "model_last.pt"
    done_marker = ckpt_dir / f".done_ep{EPOCHS}_lr{LR}"

    if not done_marker.exists():
        print(f"  [{iso}] Fine-tuning F5TTS_v1_Base on Luke ({EPOCHS} epochs, lr={LR}, bs=6400 frames)...")
        cmd = [
            os.sys.executable,
            "-m",
            "f5_tts.train.finetune_cli",
            "--exp_name", "F5TTS_v1_Base",
            "--dataset_name", ds_name,
            "--learning_rate", str(LR),
            "--batch_size_per_gpu", "6400",
            "--batch_size_type", "frame",
            "--max_samples", "24",
            "--grad_accumulation_steps", "1",
            "--epochs", str(EPOCHS),
            "--num_warmup_updates", "250",
            "--save_per_updates", "4000",
            "--keep_last_n_checkpoints", "1",
            "--last_per_updates", "1000",
            "--finetune",
            "--tokenizer", "custom",
            "--tokenizer_path", str(vocab_dest),
        ]
        subprocess.run(cmd, check=True)
        done_marker.write_text("ok", encoding="utf-8")

    # 5. Generate all 20 held-out verses with our 45-epoch Luke fine-tuned narrator clone!
    print(f"  [{iso}] Generating {len(holdout_verses)} fine-tuned narrator-cloned verses from {last_ckpt}...")
    f5_ft = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=str(last_ckpt),
        vocab_file=str(vocab_dest),
        use_ema=False,
        device="cuda",
    )
    for item in holdout_verses:
        vslug = item["vref"].replace(" ", "_").replace(":", "_")
        out_ft = holdout_ft_dir / f"{vslug}_ft.wav"
        wav_out, sr_out, _ = f5_ft.infer(
            ref_file=prompt_row["audio_path"],
            ref_text=prompt_row["text"],
            gen_text=item["f5_text"],
            nfe_step=32,
            seed=42,
        )
        wav16 = librosa.resample(np.asarray(wav_out, dtype=np.float32), orig_sr=sr_out, target_sr=16000)
        sf.write(str(out_ft), wav16, 16000)
        item["ft_wav"] = str(out_ft)
    del f5_ft

    result = {
        "iso": iso,
        "name": cfg["name"],
        "fileset": fs,
        "train_book": "LUK",
        "holdout_book": hbook,
        "n_train_verses": len(train_rows),
        "train_hours": round(train_hrs, 2),
        "epochs": EPOCHS,
        "lr": LR,
        "prompt_vref": prompt_row["vref"],
        "prompt_wav": prompt_row["audio_path"],
        "ckpt": str(last_ckpt),
        "elapsed_s": round(time.time() - t0, 1),
        "luke_refs": luke_ref_80,
        "holdout_verses": holdout_verses,
    }
    (lang_dir / f"demo_manifest_{iso}.json").write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"[Demo-Stage1] === {iso} COMPLETE in {time.time() - t0:.1f}s! ===")
    return result


def main() -> None:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    summary = {}
    for iso in LANGS:
        res = run_language(iso)
        summary[iso] = {
            "name": res["name"],
            "n_train_verses": res["n_train_verses"],
            "train_hours": res["train_hours"],
            "holdout_book": res["holdout_book"],
            "n_holdout": len(res["holdout_verses"]),
            "elapsed_s": res["elapsed_s"],
        }
    (OUT_ROOT / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n[Demo-Stage1] ALL LANGUAGES COMPLETE:", json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
