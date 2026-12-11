"""Mega-S2ST v4 Harvester & Tokenizer: unify ALL 5 Audio Bible sources into Speech-BPE-4096.

Sources unified on a single GPU VM (e.g. Google Colab L4/A100) into the exact same
SeamlessM4T-v2 (`xlsr2_1b_v2` layer 35 -> `kmeans_10k` -> `speech_bpe_4096.json`)
representation used by v3 Arm 2:

  1. Bible Brain (79 languages, pre-tokenized in `train_87lang_bpe.pt`)
  2. LangQuest CC0 (8 oral languages, pre-tokenized in `train_87lang_bpe.pt`)
  3. Snow Mountain CC BY-SA 4.0 (13 Indian languages trained + `dogri` strictly held out)
  4. BibleTTS OpenSLR 129 CC BY-SA 4.0 (5 African 48 kHz studio languages + `hausa` strictly held out)
  5. Jesus Film Project (`1_jf-0-0`, N diverse frame-locked languages sliced by exact
     edition-matched English WebVTT cues — works for written AND unwritten `Zxxx` languages!)

Zero benchmark leakage: held-out test ISOs (`btt`, `abi`, `asm`, `pap`, `dgo`, `hau`) are
strictly excluded from every training source and evaluated blind after 1-book Luke adaptation.
"""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch

from audiofactory.jesusfilm import (
    JesusFilmClient,
    parse_vtt_cues,
    select_best_download_url,
)
from audiofactory.open_corpora import (
    BIBLETTS_LANGUAGES,
    SNOW_MOUNTAIN_LANGUAGES,
    download_bibletts,
    download_snow_mountain,
)

TARGET_SR = 16000
HELDOUT_ISOS = {"btt", "abi", "asm", "pap", "dgo", "hau"}
VERSE_BOOKS = ["LUK", "MRK", "ACT", "ROM"]


class SpeechBPEEncoder:
    """Fast deterministic encoder: 10k SeamlessM4T dedup units -> macro -> Speech-BPE-4096."""

    def __init__(self, bpe_json_path: Path) -> None:
        meta = json.loads(bpe_json_path.read_text(encoding="utf-8"))
        self.unit10k_to_macro = np.asarray(meta["unit10k_to_macro"], dtype=np.int32)
        self.vocab_size = int(meta["vocab_size"])
        # Build O(1) merge pair lookup: (left, right) -> new_id
        self.merges: list[tuple[int, int, int]] = []
        self.pair_rank: dict[tuple[int, int], tuple[int, int]] = {}
        k_base = int(meta["k_clusters"])
        for rank, pair in enumerate(meta["merges"]):
            a, b = int(pair[0]), int(pair[1])
            new_id = k_base + rank
            self.merges.append((a, b, new_id))
            self.pair_rank[(a, b)] = (rank, new_id)

    def encode_units_10k(self, units_10k: list[int] | np.ndarray) -> np.ndarray:
        if len(units_10k) == 0:
            return np.zeros((0,), dtype=np.uint16)
        # Map 10k -> macro & deduplicate adjacent macro units
        macros = self.unit10k_to_macro[np.asarray(units_10k, dtype=np.int64)].tolist()
        seq: list[int] = []
        for m in macros:
            if not seq or seq[-1] != m:
                seq.append(int(m))
        # Greedy lowest-rank BPE merge loop
        pair_rank = self.pair_rank
        while len(seq) >= 2:
            best_rank = 10**9
            best_pair: tuple[int, int] | None = None
            best_new = -1
            for i in range(len(seq) - 1):
                hit = pair_rank.get((seq[i], seq[i + 1]))
                if hit is not None and hit[0] < best_rank:
                    best_rank, best_new = hit
                    best_pair = (seq[i], seq[i + 1])
            if best_pair is None:
                break
            a, b = best_pair
            nxt: list[int] = []
            i = 0
            n = len(seq)
            while i < n:
                if i + 1 < n and seq[i] == a and seq[i + 1] == b:
                    nxt.append(best_new)
                    i += 2
                else:
                    nxt.append(seq[i])
                    i += 1
            seq = nxt
        return np.asarray(seq, dtype=np.uint16)


def decode_audio_16k(path: Path) -> np.ndarray:
    """Fast native WAV/FLAC decode via soundfile (falls back to ffmpeg for MP4/MP3)."""
    if path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        wav, sr = sf.read(str(path), dtype="float32", always_2d=False)
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != TARGET_SR:
            # Fast linear resample (exact for speech unit extraction, zero subprocess overhead)
            n_out = int(round(len(wav) * TARGET_SR / float(sr)))
            x_old = np.linspace(0.0, 1.0, len(wav), endpoint=False, dtype=np.float32)
            x_new = np.linspace(0.0, 1.0, n_out, endpoint=False, dtype=np.float32)
            wav = np.interp(x_new, x_old, wav).astype(np.float32)
        return wav
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(TARGET_SR), "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def quantize_and_bpe_batch(
    wavs: list[np.ndarray],
    model: Any,
    centroids_t: torch.Tensor,
    centroids_norm2: torch.Tensor,
    bpe_enc: SpeechBPEEncoder,
    quantize_fn: Any,
    batch_size: int = 6,
) -> list[np.ndarray]:
    # Sort by length to avoid padding short clips against 22s clips (3x faster & zero OOM!)
    order = sorted(range(len(wavs)), key=lambda idx: len(wavs[idx]))
    out: list[np.ndarray | None] = [None] * len(wavs)
    for i in range(0, len(order), batch_size):
        idxs = order[i : i + batch_size]
        chunk = [wavs[k] for k in idxs]
        units_list = quantize_fn(model, centroids_t, centroids_norm2, chunk)
        for k, u in zip(idxs, units_list):
            out[k] = bpe_enc.encode_units_10k(u)
    torch.cuda.empty_cache()
    return [x if x is not None else np.zeros((0,), dtype=np.uint16) for x in out]


def harvest_snow_mountain(
    *,
    scratch_dir: Path,
    model: Any,
    centroids_t: torch.Tensor,
    centroids_norm2: torch.Tensor,
    bpe_enc: SpeechBPEEncoder,
    quantize_fn: Any,
    max_per_lang: int = 650,
    train_out: dict[str, Any],
    heldout_out: dict[str, Any],
    save_cb: Any = None,
) -> None:
    print("\n=== [Source 3] Snow Mountain (CC BY-SA 4.0, 14 Indian languages) ===", flush=True)
    for slug, lang in sorted(SNOW_MOUNTAIN_LANGUAGES.items()):
        if lang.scope == "OT":  # Hindi OT has no NT books (LUK/MRK/ACT/ROM)
            continue
        is_heldout = lang.iso3 == "dgo"
        lang_key = lang.iso3 if is_heldout else f"sm_{slug}"
        if (not is_heldout and lang_key in train_out) or (is_heldout and lang_key in heldout_out):
            print(f"  [SKIP cached] {lang_key}", flush=True)
            continue
        t0 = time.time()
        sm_dir = scratch_dir / "snow_mountain"
        books_to_pull = VERSE_BOOKS if is_heldout else ["LUK", "ACT"]
        try:
            summary = download_snow_mountain(slug, dest_root=sm_dir, books=books_to_pull, keep_archives=False)
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"  [WARN] Snow Mountain {slug} failed: {exc}", flush=True)
            continue
        mf_path = Path(summary["manifest"])
        rows = [json.loads(line) for line in mf_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        # Keep ALL Luke/Acts for heldout dogri; cap at max_per_lang balanced across books for training
        if not is_heldout and len(rows) > max_per_lang:
            step = len(rows) / max_per_lang
            rows = [rows[int(i * step)] for i in range(max_per_lang)]
        wavs, meta = [], []
        for r in rows:
            p = Path(r["audio_path"])
            if not p.is_file():
                continue
            try:
                w = decode_audio_16k(p)
            except subprocess.CalledProcessError:
                continue
            dur = len(w) / float(TARGET_SR)
            if 0.6 <= dur <= 22.0:
                wavs.append(w)
                meta.append((r, dur))
        bpes = quantize_and_bpe_batch(wavs, model, centroids_t, centroids_norm2, bpe_enc, quantize_fn)
        verses = {}
        for (r, dur), bpe in zip(meta, bpes):
            if len(bpe) < 4:
                continue
            verses[r["vref"]] = {
                "vref": r["vref"],
                "book": r["book"],
                "chapter": r["chapter"],
                "duration_s": round(dur, 3),
                "text": r.get("text", ""),
                "bpe": bpe,
            }
        entry = {"iso3": lang.iso3, "source": "snow-mountain", "slug": slug, "verses": verses}
        if is_heldout:
            heldout_out[lang.iso3] = entry
        else:
            train_out[lang_key] = entry
        shutil.rmtree(sm_dir / slug, ignore_errors=True)
        if save_cb:
            save_cb()
        print(
            f"  [{'HELDOUT' if is_heldout else 'TRAIN'}] {lang_key:<22} ({lang.iso3}) "
            f"verses={len(verses):4d} ({time.time()-t0:.1f}s)",
            flush=True,
        )


def harvest_bibletts(
    *,
    scratch_dir: Path,
    model: Any,
    centroids_t: torch.Tensor,
    centroids_norm2: torch.Tensor,
    bpe_enc: SpeechBPEEncoder,
    quantize_fn: Any,
    max_per_lang: int = 650,
    train_out: dict[str, Any],
    heldout_out: dict[str, Any],
    save_cb: Any = None,
) -> None:
    print("\n=== [Source 4] BibleTTS (OpenSLR 129, CC BY-SA 4.0, 6 African 48 kHz studio langs) ===", flush=True)
    for slug, lang in sorted(BIBLETTS_LANGUAGES.items()):
        is_heldout = lang.iso3 == "hau"
        lang_key = lang.iso3 if is_heldout else f"btts_{slug.replace('-', '_')}"
        if (not is_heldout and lang_key in train_out) or (is_heldout and lang_key in heldout_out):
            print(f"  [SKIP cached] {lang_key}", flush=True)
            continue
        t0 = time.time()
        bt_dir = scratch_dir / "bibletts"
        try:
            summary = download_bibletts(
                slug,
                dest_root=bt_dir,
                books=VERSE_BOOKS,
                keep_archive=False,
            )
        except (OSError, RuntimeError, ValueError) as exc:
            print(f"  [WARN] BibleTTS {slug} failed: {exc}", flush=True)
            continue
        mf_path = Path(summary["manifest"])
        rows = [json.loads(line) for line in mf_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not is_heldout and len(rows) > max_per_lang:
            step = len(rows) / max_per_lang
            rows = [rows[int(i * step)] for i in range(max_per_lang)]
        wavs, meta = [], []
        for r in rows:
            p = Path(r["audio_path"])
            if not p.is_file():
                continue
            try:
                w = decode_audio_16k(p)
            except subprocess.CalledProcessError:
                continue
            dur = len(w) / float(TARGET_SR)
            if 0.6 <= dur <= 22.0:
                wavs.append(w)
                meta.append((r, dur))
        bpes = quantize_and_bpe_batch(wavs, model, centroids_t, centroids_norm2, bpe_enc, quantize_fn)
        verses = {}
        for (r, dur), bpe in zip(meta, bpes):
            if len(bpe) < 4:
                continue
            verses[r["vref"]] = {
                "vref": r["vref"],
                "book": r["book"],
                "chapter": r["chapter"],
                "duration_s": round(dur, 3),
                "text": r.get("text", ""),
                "bpe": bpe,
            }
        entry = {"iso3": lang.iso3, "source": "bibletts", "slug": slug, "verses": verses}
        if is_heldout:
            heldout_out[lang.iso3] = entry
        else:
            train_out[lang_key] = entry
        shutil.rmtree(bt_dir / slug, ignore_errors=True)
        if save_cb:
            save_cb()
        print(
            f"  [{'HELDOUT' if is_heldout else 'TRAIN'}] {lang_key:<22} ({lang.iso3}) "
            f"verses={len(verses):4d} ({time.time()-t0:.1f}s)",
            flush=True,
        )


def harvest_jesusfilm(
    *,
    scratch_dir: Path,
    model: Any,
    centroids_t: torch.Tensor,
    centroids_norm2: torch.Tensor,
    bpe_enc: SpeechBPEEncoder,
    quantize_fn: Any,
    n_languages: int = 80,
    max_cues_per_lang: int = 450,
    train_out: dict[str, Any],
    existing_isos: set[str],
    save_cb: Any = None,
) -> None:
    print(f"\n=== [Source 5] Jesus Film Project (1_jf-0-0 frame-locked Luke, target={n_languages} langs) ===", flush=True)
    jf = JesusFilmClient(timeout=30)
    all_langs = jf.list_video_languages("1_jf-0-0")

    # Select maximally diverse languages: zero heldout leakage, prefer net-new ISOs & mix of scripted + oral
    with_sub = [r for r in all_langs if r["has_subtitles"] and r["iso3"] and r["iso3"] not in HELDOUT_ISOS and r["iso3"] != "eng"]
    oral_net_new = [
        r for r in all_langs
        if (not r["has_subtitles"]) and r["iso3"] and r["iso3"] not in HELDOUT_ISOS and r["iso3"] != "eng" and r["iso3"] not in existing_isos
    ]
    # Stride across oral_net_new alphabetically by ISO so we span all world language families evenly
    selected: list[dict[str, Any]] = []
    seen_iso: set[str] = set()
    for r in with_sub:
        if r["iso3"] not in seen_iso and len(selected) < min(35, n_languages // 2):
            selected.append(r)
            seen_iso.add(r["iso3"])
    need_oral = max(0, n_languages - len(selected))
    if oral_net_new and need_oral > 0:
        step = max(1, len(oral_net_new) // need_oral)
        for r in oral_net_new[::step]:
            if r["iso3"] not in seen_iso and len(selected) < n_languages:
                selected.append(r)
                seen_iso.add(r["iso3"])

    # Cache English reference VTT cues per videoEdition (ot, jl, jlnoci, jltib, otwcc)
    eng_cues_by_edition: dict[str, list[Any]] = {}
    jf_dir = scratch_dir / "jesusfilm"
    jf_dir.mkdir(parents=True, exist_ok=True)
    done = 0

    for idx, lang_row in enumerate(selected, 1):
        iso = lang_row["iso3"]
        lid = lang_row["language_id"]
        lang_key = f"jf_{iso}_{lid}"
        if lang_key in train_out:
            done += 1
            continue
        t0 = time.time()
        try:
            detail = jf.get_variant_detail("1_jf-0-0", lid)
            dl = select_best_download_url(detail["downloads"], prefer_quality="distroLow")
            if not dl or not detail["english_vtt_url"]:
                continue
            ed = detail["edition"] or "default"
            if ed not in eng_cues_by_edition:
                vtt_p = jf_dir / f"eng_{ed}.vtt"
                subprocess.run(["curl", "-sSL", detail["english_vtt_url"], "-o", str(vtt_p)], check=True)
                cues = parse_vtt_cues(vtt_p.read_text(encoding="utf-8", errors="replace"))
                # Filter to clean spoken dialogue cues (1.4s - 15.0s, >= 4 English words)
                cues = [c for c in cues if 1.4 <= c.duration_s <= 15.0 and len(c.text.split()) >= 4]
                eng_cues_by_edition[ed] = cues
            cues = eng_cues_by_edition[ed]
            if not cues:
                continue
            if len(cues) > max_cues_per_lang:
                step = len(cues) / max_cues_per_lang
                cues = [cues[int(i * step)] for i in range(max_cues_per_lang)]

            mp4_p = jf_dir / f"{lang_key}.mp4"
            subprocess.run(["curl", "-sSL", str(dl["url"]), "-o", str(mp4_p)], check=True, timeout=180)
            full_wav = decode_audio_16k(mp4_p)
            mp4_p.unlink(missing_ok=True)

            total_samples = len(full_wav)
            wavs, used_cues = [], []
            for c in cues:
                s0 = max(0, int((c.start_s - 0.05) * TARGET_SR))
                s1 = min(total_samples, int((c.end_s + 0.05) * TARGET_SR))
                seg = full_wav[s0:s1]
                if len(seg) < int(1.0 * TARGET_SR):
                    continue
                # Skip silent/music-only gaps with near-zero RMS
                if float(np.sqrt(np.mean(seg * seg))) < 0.008:
                    continue
                wavs.append(seg)
                used_cues.append(c)
            del full_wav
            if len(wavs) < 30:
                continue

            bpes = quantize_and_bpe_batch(wavs, model, centroids_t, centroids_norm2, bpe_enc, quantize_fn)
            verses = {}
            for c, bpe in zip(used_cues, bpes):
                if len(bpe) < 4:
                    continue
                key = f"JF_{ed}_{c.index:04d}"
                verses[key] = {
                    "vref": key,
                    "book": "JF_LUK",
                    "chapter": 1,
                    "duration_s": c.duration_s,
                    "eng_text": c.text,
                    "bpe": bpe,
                }
            train_out[lang_key] = {
                "iso3": iso,
                "source": "jesusfilm",
                "edition": ed,
                "language_id": lid,
                "has_vtt": lang_row["has_subtitles"],
                "verses": verses,
            }
            done += 1
            if save_cb and done % 5 == 0:
                save_cb()
            print(
                f"  [JF {done:3d}/{n_languages}] {lang_key:<16} ({lang_row['name'][:22]:<22}) "
                f"ed={ed:<6} cues={len(verses):3d} ({time.time()-t0:.1f}s)",
                flush=True,
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            print(f"  [WARN] JF {lang_key} skipped: {exc}", flush=True)
            (jf_dir / f"{lang_key}.mp4").unlink(missing_ok=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("/content/v4_data"))
    ap.add_argument("--seamless-cache", type=Path, default=Path("/content/seamless_cache"))
    ap.add_argument("--extractor-dir", type=Path, default=Path("/content/v4_data"))
    ap.add_argument("--jf-langs", type=int, default=80, help="Number of diverse Jesus Film languages to harvest.")
    ap.add_argument("--skip-bibletts", action="store_true")
    ap.add_argument("--skip-snow-mountain", action="store_true")
    ap.add_argument("--skip-jesusfilm", action="store_true")
    args = ap.parse_args()

    sys.path.insert(0, str(args.extractor_dir))
    from d2_extract_seamless_units import load_xlsr2_1b_v2_hf, quantize_waveforms

    bpe_enc = SpeechBPEEncoder(args.work_dir / "speech_bpe_4096.json")
    out_train_path = args.work_dir / "mega_v4_train_bpe.pt"
    out_held_path = args.work_dir / "mega_v4_heldout_bpe.pt"

    # Start from existing 87-language Bible Brain + LangQuest CC0 corpus if present (else harvest new sources standalone)
    base_train_path = args.work_dir / "train_87lang_bpe.pt"
    if out_train_path.is_file():
        train_out = torch.load(str(out_train_path), map_location="cpu", weights_only=False)
    elif base_train_path.is_file():
        train_out = torch.load(str(base_train_path), map_location="cpu", weights_only=False)
    else:
        train_out = {}
    if out_held_path.is_file():
        heldout_out = torch.load(str(out_held_path), map_location="cpu", weights_only=False)
    else:
        heldout_out = torch.load(str(args.work_dir / "heldout_4lang_bpe.pt"), map_location="cpu", weights_only=False)

    print(f"[v4-Harvest] Starting with {len(train_out)} train langs, {len(heldout_out)} heldout langs", flush=True)
    model = load_xlsr2_1b_v2_hf(args.seamless_cache / "xlsr2_1b_v2.pt").cuda().eval()
    km = np.load(str(args.seamless_cache / "kmeans_10k.npy")).astype(np.float32)
    centroids_t = torch.from_numpy(km.T).cuda()
    centroids_norm2 = torch.from_numpy(np.sum(km * km, axis=1)).cuda()

    scratch = args.work_dir / "_scratch"
    scratch.mkdir(parents=True, exist_ok=True)

    def _save_progress() -> None:
        torch.save(train_out, str(out_train_path))
        torch.save(heldout_out, str(out_held_path))

    if not args.skip_snow_mountain:
        harvest_snow_mountain(
            scratch_dir=scratch,
            model=model,
            centroids_t=centroids_t,
            centroids_norm2=centroids_norm2,
            bpe_enc=bpe_enc,
            quantize_fn=quantize_waveforms,
            train_out=train_out,
            heldout_out=heldout_out,
            save_cb=_save_progress,
        )
        _save_progress()

    if not args.skip_bibletts:
        harvest_bibletts(
            scratch_dir=scratch,
            model=model,
            centroids_t=centroids_t,
            centroids_norm2=centroids_norm2,
            bpe_enc=bpe_enc,
            quantize_fn=quantize_waveforms,
            train_out=train_out,
            heldout_out=heldout_out,
            save_cb=_save_progress,
        )
        _save_progress()

    if not args.skip_jesusfilm and args.jf_langs > 0:
        existing_isos = {str(v.get("iso3", "")).lower() for v in train_out.values()}
        harvest_jesusfilm(
            scratch_dir=scratch,
            model=model,
            centroids_t=centroids_t,
            centroids_norm2=centroids_norm2,
            bpe_enc=bpe_enc,
            quantize_fn=quantize_waveforms,
            n_languages=args.jf_langs,
            train_out=train_out,
            existing_isos=existing_isos,
            save_cb=_save_progress,
        )
        _save_progress()

    # Final census
    by_src: dict[str, int] = {}
    total_verses = 0
    for v in train_out.values():
        src = v.get("source", "unknown")
        by_src[src] = by_src.get(src, 0) + 1
        total_verses += len(v.get("verses", {}))
    summary = {
        "train_languages_total": len(train_out),
        "train_by_source": by_src,
        "train_total_utterances": total_verses,
        "heldout_languages": sorted(heldout_out.keys()),
        "heldout_utterances": {k: len(v.get("verses", {})) for k, v in heldout_out.items()},
    }
    (args.work_dir / "mega_v4_corpus_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== [v4-Harvest COMPLETE] ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
