"""Stage 3: Brad/Davar '1 Book of Luke -> Authentic Dialect Narrator Clone' Pilot.

Fine-tunes F5TTS_v1_Base strictly on the 24 chapters of the Gospel of Luke
(~1.5 hours of single-voice studio audio + written text, zero held-out book
leakage), then generates the 25 held-out non-Luke verses (MRK/ACT/ROM) in the
exact Luke narrator's voice for head-to-head blind 8-Gate Audio QA and blind
MMS-1B-all pronunciation auditing.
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
OUT_ROOT = DATA_ROOT / "blind_audio_qa_v1"
DATASET_NAME = os.environ.get("F5_DATASET_NAME", "btt_luke_v1")
ISO = os.environ.get("F5_ISO", "btt")
FILESET_ID = os.environ.get("F5_FILESET", "BTTPDTN1DA")
EPOCHS = int(os.environ.get("F5_EPOCHS", "8"))
LR = os.environ.get("F5_LR", "1e-5")


def normalize_for_f5_vocab(text: str, vocab_set: set[str]) -> str:
    """Map rare uppercase diacritics / SIL PUA marks cleanly into F5TTS pretrained vocab."""
    # Map common uppercase accented vowels missing from F5 vocab to lowercase equivalents
    repl = {
        "Ì": "ì",
        "Ò": "ò",
        "Ù": "ù",
        "\uf172": "",
        "\uf173": "",
    }
    s = text.strip()
    for k, v in repl.items():
        s = s.replace(k, v)
    # Keep only characters in vocab or whitespace
    cleaned = "".join(ch if (ch in vocab_set or ch == " ") else "" for ch in s)
    return " ".join(cleaned.split())


def get_audio_dur(mp3_path: Path) -> float:
    out = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-show_entries",
            "format=duration",
            "-of",
            "default=noprint_wrappers=1:nokey=1",
            str(mp3_path),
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


def slice_wav_24k(mp3_path: Path, t0: float, t1: float, out_wav: Path) -> bool:
    if out_wav.exists() and out_wav.stat().st_size > 2000:
        return True
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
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
            "24000",
            str(out_wav),
        ],
        check=False,
    )
    return res.returncode == 0 and out_wav.exists() and out_wav.stat().st_size > 2000


def prepare_full_luke_dataset() -> tuple[Path, Path, dict[str, Any]]:
    """Slice all 24 chapters of Luke into F5-TTS CustomDataset format (24 kHz mono)."""
    vocab_src = Path(str(files("f5_tts").joinpath("infer/examples/vocab.txt")))
    vocab_set = set(vocab_src.read_text(encoding="utf-8").splitlines())

    wav_dir = OUT_ROOT / f"f5_luke_train_{ISO}" / "wavs_24k"
    wav_dir.mkdir(parents=True, exist_ok=True)

    # F5-TTS looks for data/<dataset_name>_custom relative to f5_tts package ../../data
    f5_data_dir = Path(str(files("f5_tts").joinpath(f"../../data/{DATASET_NAME}_custom"))).resolve()
    f5_data_dir.mkdir(parents=True, exist_ok=True)
    vocab_dest = f5_data_dir / "vocab.txt"
    shutil.copy2(vocab_src, vocab_dest)

    rows: list[dict[str, Any]] = []
    durations: list[float] = []
    prompt_row: dict[str, Any] | None = None

    for ch in range(1, 25):
        mp3 = DATA_ROOT / "raw" / FILESET_ID / f"LUK_{ch:03d}.mp3"
        if not mp3.exists():
            continue
        dur_ch = get_audio_dur(mp3)
        spans = load_chapter_spans(FILESET_ID, "LUK", ch, dur_ch)
        txts = load_chapter_texts(FILESET_ID, "LUK", ch)
        for vs in sorted(spans.keys()):
            if vs not in txts:
                continue
            t0, t1 = spans[vs]
            dur = round(t1 - t0, 3)
            if not (1.2 <= dur <= 22.0):
                continue
            clean_txt = normalize_for_f5_vocab(txts[vs], vocab_set)
            if len(clean_txt) < 8:
                continue
            out_w = wav_dir / f"LUK_{ch:02d}_{vs:03d}.wav"
            if slice_wav_24k(mp3, t0, t1, out_w):
                rec = {"audio_path": str(out_w), "text": clean_txt, "duration": dur}
                rows.append(rec)
                durations.append(dur)
                if prompt_row is None and 6.0 <= dur <= 9.5 and len(clean_txt) >= 35:
                    prompt_row = {"vref": f"LUK {ch}:{vs}", **rec}

    ds = Dataset.from_list(rows)
    raw_dir = f5_data_dir / "raw"
    if raw_dir.exists():
        shutil.rmtree(raw_dir)
    ds.save_to_disk(str(raw_dir))
    (f5_data_dir / "duration.json").write_text(json.dumps({"duration": durations}), encoding="utf-8")

    total_hrs = sum(durations) / 3600.0
    print(f"[Stage3] Prepared {DATASET_NAME}: {len(rows)} Luke verses ({total_hrs:.2f} hrs) in {f5_data_dir}")
    assert prompt_row is not None, "No suitable Luke prompt verse found"
    return f5_data_dir, vocab_dest, prompt_row


def main() -> None:
    t0 = time.time()
    _f5_data_dir, vocab_path, prompt_row = prepare_full_luke_dataset()

    ckpt_dir = Path(str(files("f5_tts").joinpath(f"../../ckpts/{DATASET_NAME}"))).resolve()
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    last_ckpt = ckpt_dir / "model_last.pt"
    done_marker = ckpt_dir / f".done_ep{EPOCHS}"

    if not done_marker.exists():
        print(f"\n[Stage3] Fine-tuning F5TTS_v1_Base on {ISO} Luke ({EPOCHS} epochs, lr={LR})...")
        cmd = [
            os.sys.executable,
            "-m",
            "f5_tts.train.finetune_cli",
            "--exp_name",
            "F5TTS_v1_Base",
            "--dataset_name",
            DATASET_NAME,
            "--learning_rate",
            str(LR),
            "--batch_size_per_gpu",
            "3200",
            "--batch_size_type",
            "frame",
            "--max_samples",
            "16",
            "--grad_accumulation_steps",
            "1",
            "--epochs",
            str(EPOCHS),
            "--num_warmup_updates",
            "80",
            "--save_per_updates",
            "1000",
            "--keep_last_n_checkpoints",
            "1",
            "--last_per_updates",
            "500",
            "--finetune",
            "--tokenizer",
            "custom",
            "--tokenizer_path",
            str(vocab_path),
        ]
        subprocess.run(cmd, check=True)
        done_marker.write_text("ok", encoding="utf-8")
        print(f"[Stage3] Fine-tune complete in {time.time() - t0:.1f}s -> {last_ckpt}")
    else:
        print(f"[Stage3] Reusing existing fine-tuned checkpoint: {last_ckpt}")

    # Generate all 25 held-out non-Luke verses using the fine-tuned checkpoint!
    manifest = json.loads((OUT_ROOT / "stage1_manifest.json").read_text(encoding="utf-8"))
    heldout = manifest["languages"][ISO]["heldout_gt"]
    vocab_set = set(vocab_path.read_text(encoding="utf-8").splitlines())

    from f5_tts.api import F5TTS

    print(f"\n[Stage3] Generating {len(heldout)} held-out {ISO} verses with Luke fine-tuned F5TTS...")
    f5 = F5TTS(
        model="F5TTS_v1_Base",
        ckpt_file=str(last_ckpt),
        vocab_file=str(vocab_path),
        device="cuda",
    )
    out_wav_dir = OUT_ROOT / f"f5_luke_ft_wavs_{ISO}"
    out_wav_dir.mkdir(parents=True, exist_ok=True)
    generated: list[dict[str, Any]] = []
    for item in heldout:
        gen_txt = normalize_for_f5_vocab(item.get("target_text", ""), vocab_set)
        if not gen_txt:
            continue
        vslug = item["vref"].replace(" ", "_").replace(":", "_")
        out_w = out_wav_dir / f"{vslug}_f5_luke_ft.wav"
        wav_out, sr_out, _ = f5.infer(
            ref_file=prompt_row["audio_path"],
            ref_text=prompt_row["text"],
            gen_text=gen_txt,
            nfe_step=32,
            seed=42,
        )
        wav16 = librosa.resample(np.asarray(wav_out, dtype=np.float32), orig_sr=sr_out, target_sr=16000)
        sf.write(str(out_w), wav16, 16000)
        generated.append(
            {
                "vref": item["vref"],
                "wav": str(out_w),
                "prompt_vref": prompt_row["vref"],
                "ckpt": str(last_ckpt),
            }
        )

    out_meta = OUT_ROOT / f"f5_luke_ft_{ISO}_manifest.json"
    out_meta.write_text(
        json.dumps(
            {
                "iso": ISO,
                "dataset_name": DATASET_NAME,
                "epochs": EPOCHS,
                "lr": LR,
                "prompt_vref": prompt_row["vref"],
                "ckpt": str(last_ckpt),
                "elapsed_s": round(time.time() - t0, 1),
                "generated": generated,
            },
            indent=2,
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    print(f"[Stage3] DONE in {time.time() - t0:.1f}s! Generated {len(generated)} fine-tuned narrator-cloned verses -> {out_meta}")


if __name__ == "__main__":
    main()
