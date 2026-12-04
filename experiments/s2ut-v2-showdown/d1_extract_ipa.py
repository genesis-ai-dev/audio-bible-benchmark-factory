"""Direction 1 — Stage 1: Extract zero-shot speaker-free Universal IPA via wav2vec2-xlsr-53-espeak-cv-ft.

Reads the already-downloaded chapter MP3s and verse timestamps from AUDIO_FACTORY_DATA_DIR
for all 20 training languages + held-out unseen languages (btt, abi), decodes each chapter
once at 16 kHz, slices verses in memory, and runs batched fp16 GPU CTC inference to produce
speaker-invariant IPA strings (~10–20s per language on RTX 4090).

Zero target orthography is ever used for training; target IPA is extracted strictly from audio.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from huggingface_hub import hf_hub_download
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2ForCTC

from audiofactory.pipeline import compute_verse_spans

TARGET_SR = 16000
MAX_VERSE_S = 26.0
MIN_VERSE_S = 0.45
BOOKS = ("LUK", "MRK", "ACT", "ROM", "HEB")


def decode_mp3_16k(mp3_path: Path) -> np.ndarray:
    cmd = [
        "ffmpeg",
        "-hide_banner",
        "-loglevel",
        "error",
        "-i",
        str(mp3_path),
        "-f",
        "f32le",
        "-ac",
        "1",
        "-ar",
        str(TARGET_SR),
        "pipe:1",
    ]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32)


def ctc_greedy_decode(ids: list[int], id2tok: dict[int, str]) -> str:
    out: list[str] = []
    prev = -1
    for i in ids:
        if i != prev and i != 0:
            tok = id2tok.get(i, "")
            if tok and tok not in ("<pad>", "<s>", "</s>", "<unk>"):
                out.append(tok)
        prev = i
    return " ".join(out)


@torch.no_grad()
def extract_language_ipa(
    model: Wav2Vec2ForCTC,
    fe: Wav2Vec2FeatureExtractor,
    id2tok: dict[int, str],
    fs_id: str,
    iso3: str,
    data_dir: Path,
    *,
    batch_size: int = 32,
) -> dict[str, dict[str, Any]]:
    raw_dir = data_dir / "raw" / fs_id
    meta_dir = data_dir / "s2ut_meta" / fs_id
    if not raw_dir.is_dir():
        raise FileNotFoundError(f"Missing raw MP3 dir: {raw_dir}")

    mp3s = sorted(raw_dir.glob("*.mp3"))
    pending_meta: list[dict[str, Any]] = []
    pending_wavs: list[np.ndarray] = []
    out: dict[str, dict[str, Any]] = {}

    def _flush(batch_wavs: list[np.ndarray], batch_meta: list[dict[str, Any]]) -> None:
        if not batch_wavs:
            return
        inp = fe(batch_wavs, sampling_rate=TARGET_SR, return_tensors="pt", padding=True, return_attention_mask=True)
        in_vals = inp.input_values.cuda(non_blocking=True)
        att_mask = inp.attention_mask.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.float16):
            logits = model(in_vals, attention_mask=att_mask).logits
        out_lens = model._get_feat_extract_output_lengths(att_mask.sum(dim=-1)).cpu().tolist()
        pred_ids = logits.argmax(dim=-1).cpu().tolist()
        for meta, ids, ol in zip(batch_meta, pred_ids, out_lens, strict=True):
            ipa = ctc_greedy_decode(ids[: max(1, int(ol))], id2tok)
            if ipa:
                meta["ipa"] = ipa
                out[meta["vref"]] = meta

    for mp3 in mp3s:
        stem = mp3.stem  # e.g. LUK_001
        parts = stem.split("_")
        if len(parts) != 2:
            continue
        book, ch_s = parts[0].upper(), parts[1]
        if book not in BOOKS:
            continue
        ch = int(ch_s)
        ts_path = meta_dir / f"{book}_{ch:03d}_ts.json"
        if not ts_path.is_file():
            continue
        raw_ts = json.loads(ts_path.read_text(encoding="utf-8"))
        pcm = decode_mp3_16k(mp3)
        dur_s = len(pcm) / float(TARGET_SR)
        spans = compute_verse_spans(book, ch, raw_ts, chapter_duration_s=dur_s)
        if not spans:
            continue

        # Also read English text only for ENGESVN1DA (source); never used for target training
        txt_map: dict[int, str] = {}
        txt_path = meta_dir / f"{book}_{ch:03d}_txt.json"
        if txt_path.is_file():
            for row in json.loads(txt_path.read_text(encoding="utf-8")):
                vs = int(row.get("verse_start") or 0)
                t = str(row.get("verse_text") or "").strip()
                if vs > 0 and t:
                    txt_map[vs] = t

        for sp in spans:
            if sp.is_header or sp.is_anomalous:
                continue
            s_idx = max(0, int(sp.start_s * TARGET_SR))
            e_idx = min(len(pcm), int(sp.end_s * TARGET_SR))
            w = pcm[s_idx:e_idx]
            d = len(w) / float(TARGET_SR)
            if d < MIN_VERSE_S or d > MAX_VERSE_S:
                continue
            pending_wavs.append(w)
            pending_meta.append(
                {
                    "vref": sp.vref,
                    "book": book,
                    "chapter": ch,
                    "verse": sp.verse_start,
                    "iso3": iso3,
                    "fileset_id": fs_id,
                    "duration_s": round(d, 3),
                    "text": txt_map.get(sp.verse_start, ""),
                }
            )

    # Sort by duration so padded batch waste is near zero and VRAM stays tiny (<3 GB)
    order = sorted(range(len(pending_wavs)), key=lambda idx: len(pending_wavs[idx]))
    for i in range(0, len(order), batch_size):
        idxs = order[i : i + batch_size]
        _flush([pending_wavs[k] for k in idxs], [pending_meta[k] for k in idxs])
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--panel",
        type=Path,
        default=Path("experiments/s2ut-oov-golden-path/panel_20plus4.json"),
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data")) / "s2ut_v2_ipa_cache",
    )
    ap.add_argument("--langs", type=str, default="all", help="Comma-separated iso3 codes or 'all'")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    data_dir = Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data"))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = json.loads(args.panel.read_text(encoding="utf-8"))

    targets: list[dict[str, Any]] = [
        {"iso3": "eng", "fileset_id": panel["english_anchor"]["fileset_id"], "role": "source"}
    ]
    for row in panel["pretrain_languages"]:
        targets.append({"iso3": row["iso3"], "fileset_id": row["fileset_id"], "role": "train"})
    for row in panel["heldout_languages"]:
        if row["iso3"] in ("btt", "abi"):
            targets.append({"iso3": row["iso3"], "fileset_id": row["fileset_id"], "role": "heldout"})

    if args.langs != "all":
        want = {x.strip() for x in args.langs.split(",") if x.strip()}
        targets = [t for t in targets if t["iso3"] in want]

    repo = "facebook/wav2vec2-xlsr-53-espeak-cv-ft"
    vocab_path = hf_hub_download(repo, "vocab.json")
    vocab = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
    id2tok = {int(v): str(k) for k, v in vocab.items()}

    t0 = time.time()
    print(f"[D1-IPA] Loading {repo}...", flush=True)
    fe = Wav2Vec2FeatureExtractor.from_pretrained(repo)
    model = Wav2Vec2ForCTC.from_pretrained(repo).cuda().eval()
    print(f"[D1-IPA] Loaded in {time.time() - t0:.1f}s. Processing {len(targets)} languages...", flush=True)

    summary = []
    for t in targets:
        iso, fs_id = t["iso3"], t["fileset_id"]
        out_path = args.out_dir / f"{iso}_{fs_id}.json"
        if out_path.is_file():
            existing = json.loads(out_path.read_text(encoding="utf-8"))
            print(f"  [SKIP] {iso} ({fs_id}): cached ({len(existing)} verses)", flush=True)
            summary.append({"iso3": iso, "fileset_id": fs_id, "role": t["role"], "verses": len(existing)})
            continue
        ts = time.time()
        verses = extract_language_ipa(model, fe, id2tok, fs_id, iso, data_dir, batch_size=args.batch_size)
        out_path.write_text(json.dumps(verses, ensure_ascii=False), encoding="utf-8")
        dt = time.time() - ts
        print(f"  [DONE] {iso} ({fs_id}, {t['role']}): {len(verses)} verses in {dt:.1f}s", flush=True)
        summary.append({"iso3": iso, "fileset_id": fs_id, "role": t["role"], "verses": len(verses), "elapsed_s": round(dt, 1)})

    (args.out_dir / "manifest.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[D1-IPA] All done in {time.time() - t0:.1f}s -> {args.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
