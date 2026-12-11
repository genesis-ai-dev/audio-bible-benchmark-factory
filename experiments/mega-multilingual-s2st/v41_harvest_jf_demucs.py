"""v4.1 Jesus Film Demucs Vocal-Stem + Crisp-EOS VAD Harvester.

Fixes the two v4 cinema-audio artifacts diagnosed in our 158-language ablation:
  1. Strips orchestral music & SFX via GPU `htdemucs` two-stem vocal separation
     (applied only to the active VTT cue windows -> ~7x faster than full-film demucs!).
  2. Snaps every cue's start/end to clean speech silence via frame-level RMS VAD and
     drops mid-sentence/clipped cuts so the model learns a razor-sharp EOS boundary.
"""

from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from demucs.apply import apply_model
from demucs.pretrained import get_model

from audiofactory.jesusfilm import (
    JesusFilmClient,
    parse_vtt_cues,
    select_best_download_url,
)

TARGET_SR = 16000
DEMUCS_SR = 44100
HELDOUT_ISOS = {"btt", "abi", "asm", "pap", "dgo", "hau"}


def decode_stereo_44k(mp4_path: Path) -> np.ndarray:
    """Decode MP4 audio track to stereo float32 [2, N] at 44.1 kHz for Demucs."""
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
    return arr[:n].reshape(-1, 2).T.copy()  # [2, T]


def separate_vocals_chunked(
    demucs_model: Any,
    stereo_44k: np.ndarray,
    *,
    chunk_s: float = 120.0,
) -> np.ndarray:
    """Run GPU htdemucs vocal separation on [2, T] 44.1 kHz audio -> mono 16 kHz float32."""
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
        wav_t = torch.from_numpy(seg).unsqueeze(0).cuda()  # [1, 2, L]
        ref_mean = wav_t.mean(dim=(1, 2), keepdim=True)
        ref_std = wav_t.std(dim=(1, 2), keepdim=True).clamp(min=1e-5)
        with torch.no_grad():
            est = apply_model(demucs_model, (wav_t - ref_mean) / ref_std, split=True, overlap=0.1, progress=False)
            voc = (est[0, vocals_idx] * ref_std[0] + ref_mean[0]).mean(dim=0)[:orig_len]  # mono 44.1k
            # Resample 44.1k -> 16k on GPU cleanly via linear interpolation
            n16 = round(voc.shape[0] * TARGET_SR / float(DEMUCS_SR))
            voc16 = torch.nn.functional.interpolate(
                voc.view(1, 1, -1), size=n16, mode="linear", align_corners=False
            ).view(-1)
            out_chunks.append(voc16.float().cpu().numpy())
    return np.concatenate(out_chunks) if out_chunks else np.zeros((0,), dtype=np.float32)


def trim_and_validate_vad_eos(seg: np.ndarray, sr: int = TARGET_SR) -> np.ndarray | None:
    """Snap speech start/end to clean silence and reject clipped/mid-word cuts (crisp EOS!)."""
    if len(seg) < int(1.0 * sr):
        return None
    hop = int(0.02 * sr)  # 20 ms frames
    n_frames = len(seg) // hop
    if n_frames < 50:
        return None
    frames = seg[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(np.percentile(rms, 95))
    if peak_rms < 0.015:
        return None
    thresh = max(0.008, peak_rms * 0.12)
    active = np.where(rms >= thresh)[0]
    if len(active) < 25:  # < 0.5s active speech
        return None
    # Reject clips whose speech is still loud right at the hard cut boundary (mid-word cut!)
    if rms[-1] > peak_rms * 0.45 and rms[-2] > peak_rms * 0.45:
        return None
    # Snap cleanly with 100 ms silence margin on both ends for crisp BOS/EOS
    pad_f = 5
    f0 = max(0, int(active[0]) - pad_f)
    f1 = min(n_frames, int(active[-1]) + pad_f + 1)
    trimmed = seg[f0 * hop : f1 * hop]
    dur = len(trimmed) / float(sr)
    if dur < 1.2 or dur > 15.0:
        return None
    # Speech ratio check (drop mostly-silent/music-residual clips)
    speech_frac = float(np.mean(rms[f0:f1] >= thresh))
    if speech_frac < 0.35:
        return None
    return trimmed.astype(np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("/content/v41_data"))
    ap.add_argument("--seamless-cache", type=Path, default=Path("/content/seamless_cache"))
    ap.add_argument("--n-langs", type=int, default=40)
    ap.add_argument("--max-cues", type=int, default=320)
    args = ap.parse_args()

    sys.path.insert(0, str(args.work_dir))
    from d2_extract_seamless_units import load_xlsr2_1b_v2_hf, quantize_waveforms
    from v4_harvest_and_tokenize import SpeechBPEEncoder, quantize_and_bpe_batch

    bpe_enc = SpeechBPEEncoder(args.work_dir / "speech_bpe_4096.json")
    out_pt = args.work_dir / "jf_demucs_vad_bpe.pt"
    jf_out: dict[str, Any] = torch.load(str(out_pt), map_location="cpu", weights_only=False) if out_pt.is_file() else {}

    base100 = torch.load(str(args.work_dir / "train_100lang_clean_bpe.pt"), map_location="cpu", weights_only=False)
    existing_isos = {str(v.get("iso3", "")).lower() for v in base100.values()}

    print("[v4.1-JF] Loading htdemucs (vocals stem) + xlsr2_1b_v2 + kmeans_10k...", flush=True)
    demucs_model = get_model("htdemucs").cuda().eval()
    xlsr_model = load_xlsr2_1b_v2_hf(args.seamless_cache / "xlsr2_1b_v2.pt").cuda().eval()
    km = np.load(str(args.seamless_cache / "kmeans_10k.npy")).astype(np.float32)
    centroids_t = torch.from_numpy(km.T).cuda()
    centroids_norm2 = torch.from_numpy(np.sum(km * km, axis=1)).cuda()

    jf = JesusFilmClient(timeout=30)
    all_langs = jf.list_video_languages("1_jf-0-0")
    with_sub = [r for r in all_langs if r["has_subtitles"] and r["iso3"] and r["iso3"] not in HELDOUT_ISOS and r["iso3"] != "eng"]
    oral_new = [
        r for r in all_langs
        if (not r["has_subtitles"]) and r["iso3"] and r["iso3"] not in HELDOUT_ISOS and r["iso3"] != "eng" and r["iso3"] not in existing_isos
    ]
    selected: list[dict[str, Any]] = []
    seen_iso: set[str] = set()
    for r in with_sub:
        if r["iso3"] not in seen_iso and len(selected) < args.n_langs // 2:
            selected.append(r)
            seen_iso.add(r["iso3"])
    need_oral = max(0, args.n_langs - len(selected))
    if oral_new and need_oral > 0:
        step = max(1, len(oral_new) // need_oral)
        for r in oral_new[::step]:
            if r["iso3"] not in seen_iso and len(selected) < args.n_langs:
                selected.append(r)
                seen_iso.add(r["iso3"])

    scratch = args.work_dir / "_scratch_jf"
    scratch.mkdir(parents=True, exist_ok=True)
    eng_cues_by_ed: dict[str, list[Any]] = {}
    done = 0

    for lang_row in selected:
        iso = lang_row["iso3"]
        lid = lang_row["language_id"]
        lk = f"jf_vocal_{iso}_{lid}"
        if lk in jf_out:
            done += 1
            continue
        t0 = time.time()
        mp4_p = scratch / f"{lk}.mp4"
        try:
            detail = jf.get_variant_detail("1_jf-0-0", lid)
            dl = select_best_download_url(detail["downloads"], prefer_quality="distroLow")
            if not dl or not detail["english_vtt_url"]:
                continue
            ed = detail["edition"] or "default"
            if ed not in eng_cues_by_ed:
                vtt_p = scratch / f"eng_{ed}.vtt"
                subprocess.run(["curl", "-sSL", detail["english_vtt_url"], "-o", str(vtt_p)], check=True)
                cues = parse_vtt_cues(vtt_p.read_text(encoding="utf-8", errors="replace"))
                cues = [c for c in cues if 1.6 <= c.duration_s <= 13.5 and len(c.text.split()) >= 4]
                eng_cues_by_ed[ed] = cues
            cues = eng_cues_by_ed[ed]
            if len(cues) > args.max_cues:
                step = len(cues) / args.max_cues
                cues = [cues[int(i * step)] for i in range(args.max_cues)]

            subprocess.run(["curl", "-sSL", str(dl["url"]), "-o", str(mp4_p)], check=True, timeout=180)
            stereo_44k = decode_stereo_44k(mp4_p)
            mp4_p.unlink(missing_ok=True)

            # Concatenate ONLY the padded cue windows before Demucs (~7x faster than full 2h film!)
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
                continue

            packed_44k = np.concatenate(packed_segs, axis=1)
            del packed_segs
            vocals_16k = separate_vocals_chunked(demucs_model, packed_44k)
            del packed_44k

            # Apply strict VAD crisp-EOS validation to every vocal-only cue!
            clean_wavs, clean_cues = [], []
            for a16, b16, c in packed_bounds:
                seg = vocals_16k[a16:b16]
                trimmed = trim_and_validate_vad_eos(seg)
                if trimmed is not None:
                    clean_wavs.append(trimmed)
                    clean_cues.append(c)
            del vocals_16k
            if len(clean_wavs) < 25:
                continue

            bpes = quantize_and_bpe_batch(
                clean_wavs, xlsr_model, centroids_t, centroids_norm2, bpe_enc, quantize_waveforms, batch_size=6
            )
            verses = {}
            for c, w, bpe in zip(clean_cues, clean_wavs, bpes):
                if len(bpe) < 4:
                    continue
                key = f"JFV_{ed}_{c.index:04d}"
                verses[key] = {
                    "vref": key,
                    "book": "JF_LUK_VOCAL",
                    "chapter": 1,
                    "duration_s": round(len(w) / float(TARGET_SR), 3),
                    "eng_text": c.text,
                    "bpe": bpe,
                }
            jf_out[lk] = {
                "iso3": iso,
                "source": "jesusfilm-demucs-vad",
                "edition": ed,
                "language_id": lid,
                "has_vtt": lang_row["has_subtitles"],
                "verses": verses,
            }
            done += 1
            if done % 5 == 0:
                torch.save(jf_out, str(out_pt))
            print(
                f"  [JF-Demucs {done:2d}/{args.n_langs}] {lk:<20} ({lang_row['name'][:20]:<20}) "
                f"kept={len(verses):3d}/{len(packed_bounds):3d} crisp-EOS cues ({time.time()-t0:.1f}s)",
                flush=True,
            )
        except (OSError, RuntimeError, ValueError, subprocess.SubprocessError) as exc:
            print(f"  [WARN] {lk} skipped: {exc}", flush=True)
            mp4_p.unlink(missing_ok=True)

    torch.save(jf_out, str(out_pt))
    tot_utts = sum(len(v["verses"]) for v in jf_out.values())
    print(f"\n[v4.1-JF COMPLETE] {len(jf_out)} Demucs+VAD vocal-only languages ({tot_utts:,} crisp-EOS utterances) -> {out_pt}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
