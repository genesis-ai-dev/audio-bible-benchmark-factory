"""World-2500 Stage 1B: R2-sharded Jesus Film Demucs+VAD Vocal Harvester (all 2,091 unique ISOs).

Optimizations over v4.1:
  - Runs `htdemucs` under fp16 autocast on L4 Tensor Cores (~1.8x faster)
  - Prefetches & decodes language i+1's MP4 on a background CPU thread while GPU processes language i
  - Stores canonical deduplicated uint16 K=10,000 SeamlessM4T units (tokenizer-agnostic!)
  - Uploads atomic gzip shards straight to Cloudflare R2 (`shards/jesusfilm/jf_vocal_{iso}_{lid}.pt.gz`)
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import tempfile
import time
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

sys.path.insert(0, str(Path(__file__).resolve().parent))
from w2500_units import (
    TARGET_SR,
    extract_units_10k_batch,
    load_xlsr2_1b_v2_hf,
    trim_and_validate_vad_eos,
)

from audiofactory.jesusfilm import (
    JesusFilmClient,
    parse_vtt_cues,
    select_best_download_url,
)
from audiofactory.r2_store import R2ShardStore

DEMUCS_SR = 44100


def decode_stereo_44k(mp4_path: Path) -> np.ndarray:
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(mp4_path), "-f", "f32le", "-ac", "2", "-ar", str(DEMUCS_SR), "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    arr = np.frombuffer(proc.stdout, dtype=np.float32)
    n = (len(arr) // 2) * 2
    return arr[:n].reshape(-1, 2).T.copy()


def separate_vocals_chunked_fp16(
    demucs_model: Any,
    stereo_44k: np.ndarray,
    *,
    chunk_s: float = 120.0,
) -> np.ndarray:
    """GPU fp16 htdemucs vocals-only separation -> mono 16 kHz float32."""
    vocals_idx = demucs_model.sources.index("vocals")
    total = stereo_44k.shape[1]
    step = int(chunk_s * DEMUCS_SR)
    out_chunks: list[np.ndarray] = []
    for s0 in range(0, total, step):
        seg = stereo_44k[:, s0 : min(total, s0 + step)]
        orig_len = seg.shape[1]
        if orig_len == 0:
            continue
        if orig_len < DEMUCS_SR:
            seg = np.pad(seg, ((0, 0), (0, DEMUCS_SR - orig_len)))
        wav_t = torch.from_numpy(seg).unsqueeze(0).cuda(non_blocking=True)
        ref_mean = wav_t.mean(dim=(1, 2), keepdim=True)
        ref_std = wav_t.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            est = apply_model(demucs_model, (wav_t - ref_mean) / ref_std, split=True, overlap=0.1, progress=False)
            voc = (est[0, vocals_idx].float() * ref_std[0] + ref_mean[0]).mean(dim=0)[:orig_len]
            n16 = round(voc.shape[0] * TARGET_SR / float(DEMUCS_SR))
            voc16 = torch.nn.functional.interpolate(
                voc.view(1, 1, -1), size=n16, mode="linear", align_corners=False
            ).view(-1)
            out_chunks.append(voc16.cpu().numpy())
    return np.concatenate(out_chunks) if out_chunks else np.zeros((0,), dtype=np.float32)


def _prefetch_jf_language(
    jf: JesusFilmClient,
    lang_row: dict[str, Any],
    eng_cues_cache: dict[str, list[Any]],
    max_cues: int,
) -> dict[str, Any] | None:
    """Fetch variant detail, download distroLow MP4, decode stereo 44.1k, and pack active VTT cues."""
    iso = lang_row["iso3"]
    lid = lang_row["language_id"]
    detail = jf.get_variant_detail("1_jf-0-0", lid)
    dl = select_best_download_url(detail["downloads"], prefer_quality="distroLow")
    if not dl or not detail["english_vtt_url"]:
        return None
    ed = detail["edition"] or "default"
    if ed not in eng_cues_cache:
        with tempfile.NamedTemporaryFile(suffix=".vtt", delete=True) as tf:
            subprocess.run(["curl", "-sSL", detail["english_vtt_url"], "-o", tf.name], check=True, timeout=60)
            cues = parse_vtt_cues(Path(tf.name).read_text(encoding="utf-8", errors="replace"))
            eng_cues_cache[ed] = [c for c in cues if 1.6 <= c.duration_s <= 13.5 and len(c.text.split()) >= 4]
    cues = eng_cues_cache[ed]
    if len(cues) > max_cues:
        step = len(cues) / max_cues
        cues = [cues[int(i * step)] for i in range(max_cues)]

    with tempfile.TemporaryDirectory(prefix=f"jf_{iso}_") as tmpdir:
        mp4_p = Path(tmpdir) / f"{iso}_{lid}.mp4"
        subprocess.run(["curl", "-sSL", str(dl["url"]), "-o", str(mp4_p)], check=True, timeout=180)
        stereo_44k = decode_stereo_44k(mp4_p)
        mp4_p.unlink(missing_ok=True)

    pad_44k = int(0.45 * DEMUCS_SR)
    tot_44k = stereo_44k.shape[1]
    packed_segs: list[np.ndarray] = []
    packed_bounds: list[tuple[int, int, Any]] = []
    cursor_16k = 0
    for c in cues:
        s0 = max(0, int(c.start_s * DEMUCS_SR) - pad_44k)
        s1 = min(tot_44k, int(c.end_s * DEMUCS_SR) + pad_44k)
        if s1 - s0 < DEMUCS_SR:
            continue
        packed_segs.append(stereo_44k[:, s0:s1])
        len16 = round((s1 - s0) * TARGET_SR / float(DEMUCS_SR))
        packed_bounds.append((cursor_16k, cursor_16k + len16, c))
        cursor_16k += len16
    del stereo_44k
    if not packed_segs:
        return None
    packed_44k = np.concatenate(packed_segs, axis=1)
    del packed_segs
    return {
        "row": lang_row,
        "edition": ed,
        "packed_44k": packed_44k,
        "packed_bounds": packed_bounds,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seamless-cache", type=Path, default=Path("/content/seamless_cache"))
    ap.add_argument("--shard-idx", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--max-cues", type=int, default=280)
    ap.add_argument("--limit", type=int, default=0, help="Optional cap for smoke testing (0 = all)")
    args = ap.parse_args()

    store = R2ShardStore.from_env()
    census = store.get_json("manifests/world_census.json")
    all_jf: list[dict[str, Any]] = census["jesusfilm_unique_isos"]
    my_slice = [r for i, r in enumerate(all_jf) if i % args.num_shards == args.shard_idx]
    if args.limit > 0:
        my_slice = my_slice[: args.limit]

    existing = store.list_keys("shards/jesusfilm/")
    todo = [r for r in my_slice if f"shards/jesusfilm/jf_vocal_{r['iso3']}_{r['language_id']}.pt.gz" not in existing]
    print(
        f"[W2500-JF shard {args.shard_idx}/{args.num_shards}] total={len(my_slice)}, "
        f"already_in_r2={len(my_slice) - len(todo)}, todo={len(todo)}",
        flush=True,
    )
    if not todo:
        print("[W2500-JF COMPLETE] All assigned Jesus Film languages already in R2!", flush=True)
        return 0

    print("[W2500-JF] Loading htdemucs (fp16 vocals) + xlsr2_1b_v2 (layer 35) + kmeans_10k...", flush=True)
    demucs_model = get_model("htdemucs").cuda().eval()
    xlsr_model = load_xlsr2_1b_v2_hf(args.seamless_cache / "xlsr2_1b_v2.pt").cuda().eval()
    km = np.load(str(args.seamless_cache / "kmeans_10k.npy")).astype(np.float32)
    centroids_t = torch.from_numpy(km.T).cuda()
    centroids_norm2 = torch.from_numpy(np.sum(km * km, axis=1)).cuda()

    jf = JesusFilmClient(timeout=30)
    eng_cues_cache: dict[str, list[Any]] = {}
    done = 0
    skipped = 0
    total_utts = 0
    t_start = time.time()

    with ThreadPoolExecutor(max_workers=1) as pool:
        pending: list[tuple[dict[str, Any], Future[dict[str, Any] | None]]] = []
        next_idx = 0

        def _fill() -> None:
            nonlocal next_idx
            while len(pending) < 2 and next_idx < len(todo):
                r = todo[next_idx]
                next_idx += 1
                pending.append((r, pool.submit(_prefetch_jf_language, jf, r, eng_cues_cache, args.max_cues)))

        _fill()
        while pending:
            r, fut = pending.pop(0)
            _fill()
            t0 = time.time()
            iso = r["iso3"]
            lid = r["language_id"]
            lk = f"jf_vocal_{iso}_{lid}"
            r2_key = f"shards/jesusfilm/{lk}.pt.gz"
            try:
                payload = fut.result()
                if payload is None:
                    skipped += 1
                    continue
                ed = payload["edition"]
                vocals_16k = separate_vocals_chunked_fp16(demucs_model, payload["packed_44k"])
                del payload["packed_44k"]

                clean_wavs, clean_cues = [], []
                for a16, b16, c in payload["packed_bounds"]:
                    trimmed = trim_and_validate_vad_eos(
                        vocals_16k[a16:b16], min_dur_s=1.2, max_dur_s=15.0, reject_hard_cut=True
                    )
                    if trimmed is not None:
                        clean_wavs.append(trimmed)
                        clean_cues.append(c)
                del vocals_16k
                if len(clean_wavs) < 25:
                    skipped += 1
                    continue

                units_list = extract_units_10k_batch(
                    clean_wavs, xlsr_model, centroids_t, centroids_norm2, batch_size=8
                )
                verses: dict[str, Any] = {}
                for c, w, u in zip(clean_cues, clean_wavs, units_list, strict=True):
                    if len(u) < 8:
                        continue
                    key = f"JFV_{ed}_{c.index:04d}"
                    verses[key] = {
                        "vref": key,
                        "book": "JF_LUK_VOCAL",
                        "chapter": 1,
                        "duration_s": round(len(w) / float(TARGET_SR), 3),
                        "eng_text": c.text,
                        "units_10k": u,
                    }
                if len(verses) < 25:
                    skipped += 1
                    continue
                shard_obj = {
                    "iso3": iso,
                    "language_id": lid,
                    "language": r.get("name", ""),
                    "edition": ed,
                    "has_vtt": bool(r.get("has_subtitles")),
                    "source": "jesusfilm-demucs-vad",
                    "domain": "film-vocal",
                    "verses": verses,
                }
                nbytes = store.upload_pt_gz(r2_key, shard_obj)
                done += 1
                total_utts += len(verses)
                if done <= 5 or done % 10 == 0 or done == len(todo) - skipped:
                    elapsed = time.time() - t_start
                    rate = elapsed / max(1, done)
                    print(
                        f"  [JF {done:4d}/{len(todo)}] {lk:<20} ({r.get('name','')[:18]:<18}) "
                        f"kept={len(verses):3d}/{len(payload['packed_bounds']):3d} "
                        f"({nbytes/1024:5.1f} KB, {time.time()-t0:.1f}s | avg {rate:.1f}s/lang)",
                        flush=True,
                    )
            except (OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError) as exc:
                skipped += 1
                print(f"  [WARN] {lk} skipped: {exc}", flush=True)

    print(
        f"\n[W2500-JF COMPLETE shard {args.shard_idx}/{args.num_shards}] "
        f"uploaded={done}, skipped={skipped}, total_utts={total_utts:,} in {(time.time()-t_start)/60:.1f}m",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
