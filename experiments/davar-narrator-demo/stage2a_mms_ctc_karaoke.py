"""Stage 2a: Run MMS-1B-all CTC transcription & millisecond word-level karaoke
timestamp extraction on all holdout verses (Human Studio GT, Zero-Shot F5-TTS,
and 45-epoch 1-Book Luke Fine-Tuned F5-TTS).

Runs in ebible-benchmark-factory/.venv-gpu on GPU 1.
"""

from __future__ import annotations

import json
import os
import sys
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import sacrebleu
import torch
from transformers import AutoProcessor, Wav2Vec2ForCTC

REPO_SRC = Path(os.environ.get("AUDIO_FACTORY_SRC", str(Path(__file__).resolve().parents[2] / "src")))
if str(REPO_SRC) not in sys.path:
    sys.path.insert(0, str(REPO_SRC))

from audiofactory.karaoke_demo import (
    diff_timed_words_against_reference,
    extract_ctc_word_timestamps,
)

DATA_ROOT = Path(os.environ.get("AUDIO_FACTORY_DATA", "data"))
OUT_ROOT = DATA_ROOT / "davar_narrator_demo_v1"
LANGS = [x.strip() for x in os.environ.get("F5_DEMO_LANGS", "btt,asm").split(",") if x.strip()]


def read_wav16(p: str | Path) -> tuple[np.ndarray, float]:
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr != 16000 and len(arr) > 1:
        n_out = max(1, round(len(arr) * 16000 / sr))
        arr = np.interp(np.linspace(0, 1, n_out, endpoint=False), np.linspace(0, 1, len(arr), endpoint=False), arr).astype(np.float32)
    return arr, len(arr) / 16000.0


def main() -> None:
    t0 = time.time()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
    model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all").to(device).eval()

    for iso in LANGS:
        mpath = OUT_ROOT / iso / f"demo_manifest_{iso}.json"
        if not mpath.exists():
            print(f"[Stage2a] Missing manifest for {iso}, skipping.")
            continue
        manifest = json.loads(mpath.read_text(encoding="utf-8"))
        proc.tokenizer.set_target_lang(iso)
        model.load_adapter(iso)
        vocab = proc.tokenizer.get_vocab()
        id2tok = {int(v): k for k, v in vocab.items()}
        blank_id = int(proc.tokenizer.pad_token_id or 0)
        word_delim = str(getattr(proc.tokenizer, "word_delimiter_token", "|") or "|")

        def transcribe_with_timestamps(
            wav_path: str,
            _id2tok: dict[int, str] = id2tok,
            _blank_id: int = blank_id,
            _word_delim: str = word_delim,
        ) -> dict[str, Any]:
            arr, dur = read_wav16(wav_path)
            inp = proc(arr, sampling_rate=16000, return_tensors="pt").to(device)
            with torch.no_grad():
                logits = model(**inp).logits[0]  # [T, V]
                probs = torch.softmax(logits, dim=-1)
                best_p, best_ids = probs.max(dim=-1)
            ids_list = best_ids.cpu().tolist()
            probs_list = best_p.cpu().tolist()
            text = proc.decode(ids_list)
            words = extract_ctc_word_timestamps(
                ids_list, probs_list, _id2tok, duration_s=dur, blank_id=_blank_id, word_delim=_word_delim
            )
            return {
                "duration_s": round(dur, 3),
                "mms_text": text,
                "timed_words": [w.to_dict() for w in words],
                "_words_obj": words,
            }

        results_verses: list[dict[str, Any]] = []
        h_chrfs, z_chrfs, f_chrfs, f_vs_h_chrfs = [], [], [], []
        for item in manifest["holdout_verses"]:
            gold = item["target_text"]
            tr_h = transcribe_with_timestamps(item["gt_wav"])
            tr_z = transcribe_with_timestamps(item["zs_wav"])
            tr_f = transcribe_with_timestamps(item["ft_wav"])

            h_text = tr_h["mms_text"]
            c_h = sacrebleu.sentence_chrf(h_text, [gold], word_order=2).score
            c_z = sacrebleu.sentence_chrf(tr_z["mms_text"], [gold], word_order=2).score
            c_f = sacrebleu.sentence_chrf(tr_f["mms_text"], [gold], word_order=2).score
            c_f_vs_h = sacrebleu.sentence_chrf(tr_f["mms_text"], [h_text], word_order=2).score if h_text.strip() else 0.0
            c_z_vs_h = sacrebleu.sentence_chrf(tr_z["mms_text"], [h_text], word_order=2).score if h_text.strip() else 0.0

            h_chrfs.append(c_h)
            z_chrfs.append(c_z)
            f_chrfs.append(c_f)
            f_vs_h_chrfs.append(c_f_vs_h)

            results_verses.append(
                {
                    "vref": item["vref"],
                    "human": {
                        "duration_s": tr_h["duration_s"],
                        "mms_text": h_text,
                        "chrf_vs_gold": round(c_h, 2),
                        "chrf_vs_human": 100.0,
                        "diff_vs_gold": diff_timed_words_against_reference(gold, tr_h["_words_obj"]),
                        "diff_vs_human": diff_timed_words_against_reference(h_text, tr_h["_words_obj"]),
                    },
                    "zs": {
                        "duration_s": tr_z["duration_s"],
                        "mms_text": tr_z["mms_text"],
                        "chrf_vs_gold": round(c_z, 2),
                        "chrf_vs_human": round(c_z_vs_h, 2),
                        "diff_vs_gold": diff_timed_words_against_reference(gold, tr_z["_words_obj"]),
                        "diff_vs_human": diff_timed_words_against_reference(h_text, tr_z["_words_obj"]),
                    },
                    "ft": {
                        "duration_s": tr_f["duration_s"],
                        "mms_text": tr_f["mms_text"],
                        "chrf_vs_gold": round(c_f, 2),
                        "chrf_vs_human": round(c_f_vs_h, 2),
                        "diff_vs_gold": diff_timed_words_against_reference(gold, tr_f["_words_obj"]),
                        "diff_vs_human": diff_timed_words_against_reference(h_text, tr_f["_words_obj"]),
                    },
                }
            )

        out_p = OUT_ROOT / iso / f"ctc_karaoke_{iso}.json"
        out_p.write_text(json.dumps({"iso": iso, "verses": results_verses}, indent=2, ensure_ascii=False), encoding="utf-8")
        print(
            f"[Stage2a | {iso}] n={len(results_verses)} | Human={np.mean(h_chrfs):.2f} | "
            f"ZeroShot={np.mean(z_chrfs):.2f} | 45ep-Luke-FT={np.mean(f_chrfs):.2f} | "
            f"FT-vs-HumanAudio={np.mean(f_vs_h_chrfs):.2f} ({time.time()-t0:.1f}s)"
        )


if __name__ == "__main__":
    main()
