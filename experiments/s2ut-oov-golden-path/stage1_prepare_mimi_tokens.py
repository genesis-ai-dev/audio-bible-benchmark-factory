"""Stage 1: Download 25 Bible Brain *1DA audio Bibles (LUK/MRK/ACT/ROM/HEB) and encode into Mimi 8-codebook discrete tokens.

Runs on a CUDA GPU (`CUDA_VISIBLE_DEVICES=0`, optional `HF_HOME`).
Decodes each chapter MP3 once into RAM at 24 kHz, slices all verse tensors in memory,
batch-encodes via `kyutai/mimi` (num_quantizers=8, 12.5 Hz), and saves compact `.pt`
caches (~6 MB/language) under `AUDIO_FACTORY_DATA_DIR/s2ut_mimi_cache/`.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import MimiModel

from audiofactory.catalog import DownloadableCatalog
from audiofactory.client import BibleBrainClient
from audiofactory.config import FactoryConfig
from audiofactory.pipeline import compute_verse_spans

TARGET_SR = 24000
MAX_VERSE_S = 28.0
MIN_VERSE_S = 0.4


def decode_mp3_to_pcm24k(mp3_path: Path) -> np.ndarray:
    """Decode an entire chapter MP3 to float32 mono 24 kHz numpy array via ffmpeg pipe."""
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


def fetch_chapter_bundle(
    client: BibleBrainClient,
    fileset_id: str,
    text_fileset_id: str | None,
    ch_meta: dict[str, Any],
    raw_dir: Path,
    meta_dir: Path,
) -> dict[str, Any]:
    book = str(ch_meta["book_id"]).upper()
    chapter = int(ch_meta["chapter_start"])
    raw_mp3 = raw_dir / f"{book}_{chapter:03d}.mp3"
    dl = client.download_file(str(ch_meta["path"]), raw_mp3)

    ts_cache = meta_dir / f"{book}_{chapter:03d}_ts.json"
    if ts_cache.is_file():
        raw_ts = json.loads(ts_cache.read_text(encoding="utf-8"))
    else:
        raw_ts = client.get_chapter_timestamps(fileset_id, book, chapter)
        ts_cache.parent.mkdir(parents=True, exist_ok=True)
        ts_cache.write_text(json.dumps(raw_ts, ensure_ascii=False), encoding="utf-8")

    txt_cache = meta_dir / f"{book}_{chapter:03d}_txt.json"
    verse_texts: dict[int, str] = {}
    if text_fileset_id:
        if txt_cache.is_file():
            raw_txt = json.loads(txt_cache.read_text(encoding="utf-8"))
        else:
            try:
                raw_txt = client.get_chapter_text(text_fileset_id, book, chapter)
            except (RuntimeError, OSError, ValueError):
                raw_txt = []
            txt_cache.parent.mkdir(parents=True, exist_ok=True)
            txt_cache.write_text(json.dumps(raw_txt, ensure_ascii=False), encoding="utf-8")
        for row in raw_txt:
            vs = int(row.get("verse_start") or 0)
            txt = str(row.get("verse_text") or "").strip()
            if vs > 0 and txt:
                verse_texts[vs] = txt

    return {
        "book": book,
        "chapter": chapter,
        "mp3_path": dl.path,
        "raw_ts": raw_ts,
        "verse_texts": verse_texts,
    }


@torch.no_grad()
def encode_language_with_mimi(
    mimi: MimiModel,
    client: BibleBrainClient,
    lang_spec: dict[str, Any],
    books: set[str],
    data_dir: Path,
    out_path: Path,
    *,
    dl_workers: int = 10,
    batch_size: int = 24,
) -> dict[str, Any]:
    fs_id = lang_spec["fileset_id"]
    txt_fs = lang_spec.get("text_fileset_id")
    iso3 = lang_spec["iso3"]
    t0 = time.time()

    dl_manifest = client.get_download_fileset(fs_id)
    chapters = [
        c for c in dl_manifest.get("data", [])
        if str(c.get("book_id", "")).upper() in books
    ]
    chapters.sort(key=lambda c: (str(c["book_id"]).upper(), int(c["chapter_start"])))

    raw_dir = data_dir / "raw" / fs_id
    meta_dir = data_dir / "s2ut_meta" / fs_id

    bundles: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=dl_workers) as pool:
        futs = [
            pool.submit(fetch_chapter_bundle, client, fs_id, txt_fs, ch, raw_dir, meta_dir)
            for ch in chapters
        ]
        for fut in as_completed(futs):
            bundles.append(fut.result())

    bundles.sort(key=lambda b: (b["book"], b["chapter"]))
    dl_s = time.time() - t0

    # Decode chapters and collect verse waveforms for batched Mimi GPU encoding
    pending_meta: list[dict[str, Any]] = []
    pending_wavs: list[np.ndarray] = []
    verses_out: list[dict[str, Any]] = []

    def _flush_batch() -> None:
        if not pending_wavs:
            return
        max_len = max(len(w) for w in pending_wavs)
        # Pad to multiple of 1920 samples (one 12.5 Hz Mimi frame at 24 kHz)
        pad_len = ((max_len + 1919) // 1920) * 1920
        batch = np.zeros((len(pending_wavs), 1, pad_len), dtype=np.float32)
        true_frames: list[int] = []
        for i, w in enumerate(pending_wavs):
            batch[i, 0, : len(w)] = w
            true_frames.append(max(1, round(len(w) / 1920.0)))

        wav_t = torch.from_numpy(batch).cuda(non_blocking=True)
        codes = mimi.encode(wav_t, num_quantizers=8).audio_codes  # [B, 8, T]
        codes_np = codes.cpu().numpy().astype(np.int16)

        for i, meta in enumerate(pending_meta):
            tf = min(true_frames[i], codes_np.shape[2])
            meta["codes"] = codes_np[i, :, :tf].copy()  # [8, T]
            verses_out.append(meta)

        pending_meta.clear()
        pending_wavs.clear()

    total_audio_s = 0.0
    for b in bundles:
        pcm = decode_mp3_to_pcm24k(b["mp3_path"])
        ch_dur = len(pcm) / float(TARGET_SR)
        spans = compute_verse_spans(
            b["book"],
            b["chapter"],
            b["raw_ts"],
            ch_dur,
            verse_texts=b["verse_texts"] if b["verse_texts"] else None,
            min_duration_s=MIN_VERSE_S,
            max_duration_s=MAX_VERSE_S,
        )
        for sp in spans:
            if sp.is_header or sp.duration_s < MIN_VERSE_S or sp.duration_s > MAX_VERSE_S:
                continue
            s_idx = max(0, int(sp.start_s * TARGET_SR))
            e_idx = min(len(pcm), int(sp.end_s * TARGET_SR))
            if e_idx - s_idx < int(MIN_VERSE_S * TARGET_SR):
                continue
            wav_clip = pcm[s_idx:e_idx]
            total_audio_s += len(wav_clip) / float(TARGET_SR)
            pending_meta.append(
                {
                    "vref": sp.vref,
                    "book": sp.book,
                    "chapter": sp.chapter,
                    "verse": sp.verse_start,
                    "start_s": sp.start_s,
                    "end_s": sp.end_s,
                    "duration_s": round(len(wav_clip) / float(TARGET_SR), 3),
                    "text": b["verse_texts"].get(sp.verse_start, ""),
                    "is_anomalous": sp.is_anomalous,
                }
            )
            pending_wavs.append(wav_clip)
            if len(pending_wavs) >= batch_size:
                _flush_batch()

    _flush_batch()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "iso3": iso3,
            "fileset_id": fs_id,
            "text_fileset_id": txt_fs,
            "language": lang_spec["language"],
            "family": lang_spec.get("family", ""),
            "sample_rate": TARGET_SR,
            "frame_rate": 12.5,
            "num_quantizers": 8,
            "verses": verses_out,
        },
        out_path,
    )
    total_s = time.time() - t0
    stats = {
        "iso3": iso3,
        "fileset_id": fs_id,
        "chapters": len(bundles),
        "verses": len(verses_out),
        "audio_hours": round(total_audio_s / 3600.0, 2),
        "download_s": round(dl_s, 1),
        "total_s": round(total_s, 1),
        "cache_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
    }
    print(json.dumps(stats), flush=True)
    return stats


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=str, default="experiments/s2ut-oov-golden-path/panel_20plus4.json")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--batch-size", type=int, default=24)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    cfg = FactoryConfig.load()
    os.environ.setdefault("HF_HOME", str(cfg.data_dir / "hf-cache"))
    cat = DownloadableCatalog(cfg.catalog_db)
    client = BibleBrainClient(cfg.require_api_key(), downloadable_allowlist=cat.allowlist())

    panel = json.loads(Path(args.panel).read_text(encoding="utf-8"))
    books = {b.upper() for b in panel["books"]}
    all_specs = [panel["english_anchor"]] + panel["pretrain_languages"] + panel["heldout_languages"]

    cache_dir = cfg.data_dir / "s2ut_mimi_cache"
    cache_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Stage 1] Loading kyutai/mimi on CUDA ({len(all_specs)} languages, books={sorted(books)})...", flush=True)
    mimi = MimiModel.from_pretrained("kyutai/mimi").cuda().eval()

    summary = []
    for idx, spec in enumerate(all_specs, 1):
        out_path = cache_dir / f"{spec['fileset_id']}.pt"
        if out_path.is_file() and not args.overwrite:
            d = torch.load(out_path, weights_only=False)
            print(f"[Stage 1 {idx}/{len(all_specs)}] CACHED {spec['iso3']} {spec['fileset_id']} ({len(d['verses'])} verses)", flush=True)
            summary.append({"iso3": spec["iso3"], "fileset_id": spec["fileset_id"], "verses": len(d["verses"]), "cached": True})
            continue
        print(f"[Stage 1 {idx}/{len(all_specs)}] Processing {spec['iso3']} {spec['fileset_id']} ({spec['language']})...", flush=True)
        st = encode_language_with_mimi(
            mimi, client, spec, books, cfg.data_dir, out_path, dl_workers=args.workers, batch_size=args.batch_size
        )
        summary.append(st)

    (cache_dir / "stage1_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"[Stage 1] DONE! All {len(summary)} languages tokenized into {cache_dir}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
