"""World-2500 Stage 1A: R2-sharded Bible Brain Studio Harvester (all 723 downloadable & timestamped ISOs).

Prefetches chapter MP3s + verse timestamps on a background thread while GPU runs XLSR-2B + kmeans_10k,
uploading canonical deduplicated uint16 K=10,000 unit shards atomically to Cloudflare R2.
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2500_units import (
    TARGET_SR,
    decode_audio_mono_16k,
    extract_units_10k_batch,
    load_xlsr2_1b_v2_hf,
    trim_and_validate_vad_eos,
)

from audiofactory.client import BibleBrainClient
from audiofactory.pipeline import compute_verse_spans
from audiofactory.r2_store import R2ShardStore

# 16 high-diversity NT chapters covering narrative, parables, discourse, theology & proper nouns (~450 verses/lang)
PREFERRED_CHAPTERS: list[tuple[str, int]] = [
    ("MRK", 1), ("MRK", 2), ("MRK", 4),
    ("LUK", 1), ("LUK", 2), ("LUK", 10), ("LUK", 15),
    ("JHN", 1), ("JHN", 3), ("JHN", 11),
    ("ACT", 2), ("ACT", 9), ("ACT", 17),
    ("ROM", 5), ("ROM", 8),
    ("MAT", 5),
]
NT_BOOKS = {
    "MAT", "MRK", "LUK", "JHN", "ACT", "ROM", "1CO", "2CO", "GAL", "EPH", "PHP", "COL",
    "1TH", "2TH", "1TI", "2TI", "TIT", "PHM", "HEB", "JAS", "1PE", "2PE", "1JN", "2JN", "3JN", "JUD", "REV",
}


def _prefetch_bb_language(
    bb: BibleBrainClient,
    row: dict[str, Any],
    eng_vrefs: set[str],
    max_chapters: int,
    max_verses: int,
) -> dict[str, Any] | None:
    """Download up to `max_chapters` chapter MP3s + timestamps and carve clean verse wavs on CPU."""
    fid = row["fileset_id"]
    iso = row["iso3"]
    dl = bb.get_download_fileset(fid)
    entries = dl.get("data", []) if isinstance(dl, dict) else dl
    by_bc: dict[tuple[str, int], str] = {}
    for e in entries:
        b = str(e.get("book_id") or "").upper()
        ch = e.get("chapter_start")
        path = e.get("path")
        if b and ch is not None and path:
            by_bc[(b, int(ch))] = str(path)
    if not by_bc:
        return None

    chosen: list[tuple[str, int]] = [bc for bc in PREFERRED_CHAPTERS if bc in by_bc]
    if len(chosen) < max_chapters:
        for bc in sorted(by_bc.keys()):
            if bc[0] in NT_BOOKS and bc not in chosen:
                chosen.append(bc)
                if len(chosen) >= max_chapters:
                    break
    if not chosen:
        chosen = sorted(by_bc.keys())[:max_chapters]
    chosen = chosen[:max_chapters]

    wavs: list[np.ndarray] = []
    meta: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix=f"bb_{iso}_") as tmpdir:
        tmp = Path(tmpdir)
        for book, chap in chosen:
            if len(wavs) >= max_verses:
                break
            try:
                ts = bb.get_chapter_timestamps(fid, book, chap)
                if not ts:
                    continue
                mp3_p = tmp / f"{book}_{chap}.mp3"
                bb.download_file(by_bc[(book, chap)], mp3_p)
                ch_wav = decode_audio_mono_16k(mp3_p)
                mp3_p.unlink(missing_ok=True)
                ch_dur = len(ch_wav) / float(TARGET_SR)
                spans = compute_verse_spans(book, chap, ts, chapter_duration_s=ch_dur)
                for sp in spans:
                    if sp.vref not in eng_vrefs:
                        continue
                    s0 = max(0, int(sp.start_s * TARGET_SR))
                    s1 = min(len(ch_wav), int(sp.end_s * TARGET_SR))
                    seg = trim_and_validate_vad_eos(
                        ch_wav[s0:s1], min_dur_s=0.75, max_dur_s=24.0, reject_hard_cut=False
                    )
                    if seg is None:
                        continue
                    wavs.append(seg)
                    meta.append({
                        "vref": sp.vref,
                        "book": book,
                        "chapter": chap,
                        "duration_s": round(len(seg) / float(TARGET_SR), 3),
                    })
                    if len(wavs) >= max_verses:
                        break
            except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                _ = exc
                continue

    if len(wavs) < 15:
        return None
    return {"row": row, "wavs": wavs, "meta": meta}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seamless-cache", type=Path, default=Path("/content/seamless_cache"))
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-chapters", type=int, default=16)
    ap.add_argument("--max-verses", type=int, default=420)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for smoke testing (0 = all)")
    args = ap.parse_args()

    store = R2ShardStore.from_env()
    census = store.get_json("manifests/world_census.json")
    eng_anchor = store.get_json("anchors/eng_ENGESVN1DA.json")
    eng_vrefs = {vr for vr, row in eng_anchor.items() if row.get("text")}

    all_bb: list[dict[str, Any]] = census["bible_brain_downloadable_timestamped"]
    my_slice = [r for i, r in enumerate(all_bb) if i % args.num_shards == args.shard_idx]
    if args.limit > 0:
        my_slice = my_slice[: args.limit]

    existing = store.list_keys("shards/bible_brain/")
    todo = [r for r in my_slice if f"shards/bible_brain/{r['iso3']}_{r['fileset_id']}.pt.gz" not in existing]
    print(
        f"[W2500-BB shard {args.shard_idx}/{args.num_shards}] total={len(my_slice)}, "
        f"already_in_r2={len(my_slice) - len(todo)}, todo={len(todo)}",
        flush=True,
    )
    if not todo:
        print("[W2500-BB COMPLETE] All assigned Bible Brain languages already in R2!", flush=True)
        return 0

    bb_key = os.environ["BIBLE_BRAIN_ACCESS_KEY"]
    allowlist = [r["fileset_id"] for r in all_bb]
    bb = BibleBrainClient(bb_key, downloadable_allowlist=allowlist, timeout_s=25.0, max_retries=3)

    print("[W2500-BB] Loading xlsr2_1b_v2 (layer 35) + kmeans_10k onto GPU...", flush=True)
    xlsr_model = load_xlsr2_1b_v2_hf(args.seamless_cache / "xlsr2_1b_v2.pt").cuda().eval()
    km = np.load(str(args.seamless_cache / "kmeans_10k.npy")).astype(np.float32)
    centroids_t = torch.from_numpy(km.T).cuda()
    centroids_norm2 = torch.from_numpy(np.sum(km * km, axis=1)).cuda()

    done = 0
    skipped = 0
    total_utts = 0
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=2) as pool:
        pending: list[tuple[dict[str, Any], Future[dict[str, Any] | None]]] = []
        prefetch_ahead = 2
        next_idx = 0

        def _fill() -> None:
            nonlocal next_idx
            while len(pending) < prefetch_ahead and next_idx < len(todo):
                r = todo[next_idx]
                next_idx += 1
                pending.append((r, pool.submit(_prefetch_bb_language, bb, r, eng_vrefs, args.max_chapters, args.max_verses)))

        _fill()
        while pending:
            r, fut = pending.pop(0)
            _fill()
            t0 = time.time()
            iso = r["iso3"]
            fid = r["fileset_id"]
            r2_key = f"shards/bible_brain/{iso}_{fid}.pt.gz"
            try:
                payload = fut.result()
                if payload is None:
                    skipped += 1
                    continue
                units_list = extract_units_10k_batch(
                    payload["wavs"], xlsr_model, centroids_t, centroids_norm2, batch_size=8
                )
                verses: dict[str, Any] = {}
                for m, u in zip(payload["meta"], units_list, strict=True):
                    if len(u) < 8:
                        continue
                    verses[m["vref"]] = {**m, "units_10k": u}
                if len(verses) < 15:
                    skipped += 1
                    continue
                shard_obj = {
                    "iso3": iso,
                    "fileset_id": fid,
                    "language": r.get("language", ""),
                    "source": "bible-brain-studio",
                    "domain": "studio",
                    "verses": verses,
                }
                nbytes = store.upload_pt_gz(r2_key, shard_obj)
                done += 1
                total_utts += len(verses)
                if done <= 5 or done % 10 == 0 or done == len(todo) - skipped:
                    elapsed = time.time() - t_start
                    rate = elapsed / max(1, done)
                    print(
                        f"  [BB {done:4d}/{len(todo)}] {iso}_{fid:<12} ({r.get('language','')[:18]:<18}) "
                        f"verses={len(verses):3d} ({nbytes/1024:5.1f} KB, {time.time()-t0:.1f}s | avg {rate:.1f}s/lang)",
                        flush=True,
                    )
            except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                skipped += 1
                print(f"  [WARN] {iso}_{fid} skipped: {exc}", flush=True)

    print(
        f"\n[W2500-BB COMPLETE shard {args.shard_idx}/{args.num_shards}] "
        f"uploaded={done}, skipped={skipped}, total_utts={total_utts:,} in {(time.time()-t_start)/60:.1f}m",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
