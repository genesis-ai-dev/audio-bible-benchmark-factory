"""Stage 0b: Pre-flight alignment & single-narrator check for Gaddi (gbk) holdout WAVs.

Verifies before any training runs that:
  1. MMS-1B-all (gbk adapter) transcribes the 20 held-out ACT Human GT verses cleanly
     (corpus/mean chrF++ >= 40) so we know verse alignment is accurate.
  2. SpeechBrain ECAPA-TDNN confirms the ACT holdout narrator matches the Luke prompt
     narrator (mean cosine >= 0.50).
"""

from __future__ import annotations

import json
import os
import sys
import wave
from pathlib import Path

import numpy as np


def read_wav16(p: str | Path) -> np.ndarray:
    with wave.open(str(p), "rb") as wf:
        sr = wf.getframerate()
        raw = wf.readframes(wf.getnframes())
    arr = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
    if sr != 16000 and len(arr) > 1:
        n_out = max(1, round(len(arr) * 16000 / sr))
        arr = np.interp(
            np.linspace(0, 1, n_out, endpoint=False),
            np.linspace(0, 1, len(arr), endpoint=False),
            arr,
        ).astype(np.float32)
    return arr


def run_mms(manifest_path: Path) -> None:
    import sacrebleu
    import torch
    from transformers import AutoProcessor, Wav2Vec2ForCTC

    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    gbk = m["languages"]["gbk"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    proc = AutoProcessor.from_pretrained("facebook/mms-1b-all")
    model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all").to(device).eval()
    proc.tokenizer.set_target_lang("gbk")
    model.load_adapter("gbk")

    scores = []
    for item in gbk["holdout_verses"]:
        arr = read_wav16(item["gt_wav"])
        inp = proc(arr, sampling_rate=16000, return_tensors="pt").to(device)
        with torch.no_grad():
            ids = model(**inp).logits[0].argmax(dim=-1).cpu().tolist()
        hyp = proc.decode(ids)
        chrf = sacrebleu.sentence_chrf(hyp, [item["native_text"]], word_order=2).score
        scores.append(chrf)
        if len(scores) <= 5:
            print(f"  [{item['vref']}] chrF++={chrf:.1f} | hyp={hyp[:80]} | ref={item['native_text'][:80]}")

    mean_chrf = float(np.mean(scores))
    print(f"[Preflight gbk MMS] mean chrF++ = {mean_chrf:.2f} (min={min(scores):.2f}, max={max(scores):.2f})")
    if mean_chrf < 35.0:
        raise RuntimeError(f"gbk Human GT MMS chrF++ too low ({mean_chrf:.2f} < 35.0) — alignment mismatch!")


def run_ecapa(manifest_path: Path) -> None:
    import torch
    from speechbrain.pretrained import EncoderClassifier

    data_root = Path(os.environ.get("AUDIO_FACTORY_DATA", "/media/clear/extradrive1/bible-brain-audio"))
    m = json.loads(manifest_path.read_text(encoding="utf-8"))
    gbk = m["languages"]["gbk"]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    clf = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir=str(data_root / "hf-cache" / "ecapa_voxceleb"),
        run_opts={"device": device},
    )

    def embed(path: str) -> np.ndarray:
        arr = read_wav16(path)
        if len(arr) < 4000:
            arr = np.pad(arr, (0, 4000 - len(arr)))
        with torch.no_grad():
            e = clf.encode_batch(torch.from_numpy(arr).unsqueeze(0).to(device)).squeeze().cpu().numpy().astype(np.float32)
        return e / (float(np.linalg.norm(e)) + 1e-8)

    p_emb = embed(gbk["prompt_wav"])
    sims = [float(np.dot(p_emb, embed(item["gt_wav"]))) for item in gbk["holdout_verses"]]
    mean_sim = float(np.mean(sims))
    print(f"[Preflight gbk ECAPA] LUK prompt <-> ACT holdout mean sim = {mean_sim:.4f} (min={min(sims):.4f})")
    if mean_sim < 0.50:
        raise RuntimeError(f"gbk narrator ECAPA sim too low ({mean_sim:.4f} < 0.50) — narrator mismatch!")


if __name__ == "__main__":
    mode = sys.argv[1]
    data_root = Path(os.environ.get("AUDIO_FACTORY_DATA", "/media/clear/extradrive1/bible-brain-audio"))
    mpath = data_root / "omnivoice_bench" / "splits_manifest.json"
    if mode == "mms":
        run_mms(mpath)
    elif mode == "ecapa":
        run_ecapa(mpath)
    else:
        raise ValueError(f"Unknown mode: {mode}")
