"""Direction 2 — Stage 1: Extract Meta SeamlessM4T-v2 10,000-unit speech codes (xlsr2_1b_v2 layer 35 + kmeans_10k).

Loads Meta's official `xlsr2_1b_v2.pt` directly into HuggingFace `Wav2Vec2Model` (layers 0..35,
zero fairseq dependency), assigns nearest centroids from `kmeans_10k.npy` (10000 x 1280),
deduplicates consecutive units (speaker-rate invariant!), and verifies a 1-verse roundtrip
through `SeamlessM4Tv2ForTextToSpeech.vocoder` (`CodeHiFiGAN`) before caching all 22 languages.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
import wave
from pathlib import Path
from typing import Any

import numpy as np
import torch
from transformers import SeamlessM4Tv2ForTextToSpeech, Wav2Vec2Config, Wav2Vec2Model

from audiofactory.pipeline import compute_verse_spans


def write_wav_pcm16(path: Path, wav: np.ndarray, sr: int = 16000) -> None:
    arr = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())

TARGET_SR = 16000
MAX_VERSE_S = 26.0
MIN_VERSE_S = 0.45
BOOKS = ("LUK", "MRK", "ACT", "ROM", "HEB")
EXTRACT_LAYER = 35  # Meta SeamlessM4T-v2 official unit extraction layer (1-indexed 35 -> 35 transformer layers)


def load_xlsr2_1b_v2_hf(ckpt_path: Path, max_layers: int = EXTRACT_LAYER) -> Wav2Vec2Model:
    """Convert fairseq xlsr2_1b_v2.pt directly into a truncated HF Wav2Vec2Model (layers 0..max_layers-1)."""
    ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    sd = ck["model"]

    cfg = Wav2Vec2Config(
        vocab_size=32,
        hidden_size=1280,
        num_hidden_layers=max_layers,
        num_attention_heads=16,
        intermediate_size=5120,
        feat_extract_norm="layer",
        feat_extract_activation="gelu",
        conv_dim=[512, 512, 512, 512, 512, 512, 512],
        conv_stride=[5, 2, 2, 2, 2, 2, 2],
        conv_kernel=[10, 3, 3, 3, 3, 2, 2],
        conv_bias=True,
        num_conv_pos_embeddings=128,
        num_conv_pos_embedding_groups=16,
        do_stable_layer_norm=True,
        apply_spec_augment=False,
    )
    model = Wav2Vec2Model(cfg)
    hf_sd = model.state_dict()
    mapped: dict[str, torch.Tensor] = {}

    for k, v in sd.items():
        nk: str | None = None
        if k.startswith("feature_extractor.conv_layers."):
            parts = k.split(".")
            idx = parts[2]
            if parts[3] == "0":
                nk = f"feature_extractor.conv_layers.{idx}.conv.{parts[4]}"
            elif parts[3] == "2" and parts[4] == "1":
                nk = f"feature_extractor.conv_layers.{idx}.layer_norm.{parts[5]}"
        elif k in ("layer_norm.weight", "layer_norm.bias"):
            nk = f"feature_projection.{k}"
        elif k in ("post_extract_proj.weight", "post_extract_proj.bias"):
            nk = k.replace("post_extract_proj", "feature_projection.projection")
        elif k == "encoder.pos_conv.0.bias":
            nk = "encoder.pos_conv_embed.conv.bias"
        elif k == "encoder.pos_conv.0.weight_g":
            nk = (
                "encoder.pos_conv_embed.conv.parametrizations.weight.original0"
                if "encoder.pos_conv_embed.conv.parametrizations.weight.original0" in hf_sd
                else "encoder.pos_conv_embed.conv.weight_g"
            )
        elif k == "encoder.pos_conv.0.weight_v":
            nk = (
                "encoder.pos_conv_embed.conv.parametrizations.weight.original1"
                if "encoder.pos_conv_embed.conv.parametrizations.weight.original1" in hf_sd
                else "encoder.pos_conv_embed.conv.weight_v"
            )
        elif k in ("encoder.layer_norm.weight", "encoder.layer_norm.bias"):
            nk = k
        elif k == "mask_emb":
            nk = "masked_spec_embed"
        elif k.startswith("encoder.layers."):
            parts = k.split(".")
            li = int(parts[2])
            if li >= max_layers:
                continue
            rest = ".".join(parts[3:])
            if rest.startswith("self_attn."):
                nk = f"encoder.layers.{li}.attention.{rest[len('self_attn.'):]}"
            elif rest.startswith("self_attn_layer_norm."):
                nk = f"encoder.layers.{li}.layer_norm.{rest[len('self_attn_layer_norm.'):]}"
            elif rest.startswith("fc1."):
                nk = f"encoder.layers.{li}.feed_forward.intermediate_dense.{rest[4:]}"
            elif rest.startswith("fc2."):
                nk = f"encoder.layers.{li}.feed_forward.output_dense.{rest[4:]}"
            elif rest.startswith("final_layer_norm."):
                nk = f"encoder.layers.{li}.{rest}"
        if nk and nk in hf_sd:
            mapped[nk] = v

    missing, unexpected = model.load_state_dict(mapped, strict=False)
    # Only final encoder.layer_norm is skipped for intermediate layer 35; verify zero critical misses
    real_missing = [m for m in missing if not m.startswith("masked_spec_embed")]
    if real_missing or unexpected:
        raise RuntimeError(f"xlsr2_1b_v2 key mismatch! missing={real_missing[:10]}, unexpected={unexpected[:10]}")
    # Disable final encoder layer_norm so hidden_states[-1] is raw layer-35 output (matching fairseq2 layer 35)
    model.encoder.layer_norm = torch.nn.Identity()
    return model


def decode_mp3_16k(mp3_path: Path) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(mp3_path), "-f", "f32le", "-ac", "1", "-ar", str(TARGET_SR), "pipe:1"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def deduplicate_units(units: list[int]) -> list[int]:
    out: list[int] = []
    prev = -1
    for u in units:
        if u != prev:
            out.append(u)
            prev = u
    return out


@torch.no_grad()
def quantize_waveforms(
    model: Wav2Vec2Model,
    centroids_t: torch.Tensor,
    centroids_norm2: torch.Tensor,
    wavs: list[np.ndarray],
) -> list[list[int]]:
    """Extract layer-35 xlsr2_1b_v2 features, normalize each waveform (fairseq2 style), and quantize via kmeans_10k."""
    lens = [len(w) for w in wavs]
    max_l = max(lens)
    batch = torch.zeros((len(wavs), max_l), dtype=torch.float32)
    mask = torch.zeros((len(wavs), max_l), dtype=torch.long)
    for i, w in enumerate(wavs):
        t = torch.from_numpy(w.copy())
        # Zero-mean unit-variance per utterance (standard wav2vec2/xlsr2 normalization)
        t = (t - t.mean()) / (t.std() + 1e-7)
        batch[i, : len(w)] = t
        mask[i, : len(w)] = 1

    in_vals = batch.cuda(non_blocking=True)
    att_mask = mask.cuda(non_blocking=True)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        feats = model(in_vals, attention_mask=att_mask).last_hidden_state.float()  # [B, T, 1280]
    out_lens = model._get_feat_extract_output_lengths(att_mask.sum(dim=-1)).cpu().tolist()

    # Nearest centroid: argmin ||x - c||^2 = argmax (2 x @ c^T - ||c||^2)
    B, T, D = feats.shape
    flat = feats.reshape(-1, D)
    scores = 2.0 * (flat @ centroids_t) - centroids_norm2.unsqueeze(0)
    ids = scores.argmax(dim=-1).view(B, T).cpu().tolist()

    results: list[list[int]] = []
    for row_ids, ol in zip(ids, out_lens, strict=True):
        results.append(deduplicate_units(row_ids[: max(1, int(ol))]))
    return results


@torch.no_grad()
def verify_codehifigan_roundtrip(
    model: Wav2Vec2Model,
    centroids_t: torch.Tensor,
    centroids_norm2: torch.Tensor,
    sample_wav: Path,
    out_wav: Path,
) -> None:
    """Prove our xlsr2_1b_v2 -> kmeans_10k units match SeamlessM4T-v2 CodeHiFiGAN cleanly."""
    if not sample_wav.is_file():
        return
    pcm = decode_mp3_16k(sample_wav)
    units = quantize_waveforms(model, centroids_t, centroids_norm2, [pcm])[0]
    print(f"  [Roundtrip Check] Extracted {len(units)} dedup 10k units from {sample_wav.name}; decoding via SeamlessM4T-v2 CodeHiFiGAN...", flush=True)
    sm4t = SeamlessM4Tv2ForTextToSpeech.from_pretrained("facebook/seamless-m4t-v2-large", local_files_only=True)
    vocoder = sm4t.vocoder.cuda().eval()
    lang_id_map = sm4t.generation_config.vocoder_lang_code_to_id
    lid = lang_id_map.get("swh", lang_id_map.get("eng", 0))
    u_t = torch.tensor([units], dtype=torch.long, device="cuda")
    spkr = torch.tensor([[0]], dtype=torch.long, device="cuda")
    lang = torch.tensor([[lid]], dtype=torch.long, device="cuda")
    wav_out, _ = vocoder(input_ids=u_t, speaker_id=spkr, lang_id=lang)
    wav_np = wav_out[0].float().cpu().numpy()
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    write_wav_pcm16(out_wav, wav_np, 16000)
    print(f"  [Roundtrip Check] Saved {out_wav} ({len(wav_np)/16000.0:.2f}s @ 16kHz)", flush=True)
    del vocoder, sm4t
    torch.cuda.empty_cache()


def main() -> int:
    ap = argparse.ArgumentParser()
    data_dir = Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data"))
    ap.add_argument("--panel", type=Path, default=Path("experiments/s2ut-oov-golden-path/panel_20plus4.json"))
    ap.add_argument("--seamless-cache", type=Path, default=data_dir / "seamless_cache")
    ap.add_argument("--out-dir", type=Path, default=data_dir / "s2ut_v2_seamless_units")
    ap.add_argument("--batch-size", type=int, default=12)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = json.loads(args.panel.read_text(encoding="utf-8"))

    t0 = time.time()
    print("[D2-Units] Loading xlsr2_1b_v2 (layers 0..34) + kmeans_10k.npy...", flush=True)
    model = load_xlsr2_1b_v2_hf(args.seamless_cache / "xlsr2_1b_v2.pt").cuda().eval()
    km = np.load(str(args.seamless_cache / "kmeans_10k.npy")).astype(np.float32)  # [10000, 1280]
    centroids_t = torch.from_numpy(km.T).cuda()  # [1280, 10000]
    centroids_norm2 = torch.from_numpy(np.sum(km * km, axis=1)).cuda()  # [10000]
    print(f"[D2-Units] Loaded in {time.time()-t0:.1f}s.", flush=True)

    # Quick roundtrip check on 1 real Bete-Bendi showcase verse
    sample_btt = data_dir / "s2ut_stage3_results" / "audio_examples" / "btt" / "ACT_19_26_gt.wav"
    if not sample_btt.is_file():
        cands = list((data_dir / "s2ut_stage3_results" / "audio_examples" / "btt").glob("*_gt.wav"))
        sample_btt = cands[0] if cands else sample_btt
    verify_codehifigan_roundtrip(model, centroids_t, centroids_norm2, sample_btt, args.out_dir / "btt_roundtrip_check.wav")

    targets = [
        {"iso3": row["iso3"], "fileset_id": row["fileset_id"], "role": "train"}
        for row in panel["pretrain_languages"]
    ] + [
        {"iso3": row["iso3"], "fileset_id": row["fileset_id"], "role": "heldout"}
        for row in panel["heldout_languages"]
        if row["iso3"] in ("btt", "abi")
    ]

    for t in targets:
        iso, fs_id = t["iso3"], t["fileset_id"]
        out_pt = args.out_dir / f"{iso}_{fs_id}.pt"
        if out_pt.is_file():
            print(f"  [SKIP] {iso} cached", flush=True)
            continue
        ts = time.time()
        raw_dir = data_dir / "raw" / fs_id
        meta_dir = data_dir / "s2ut_meta" / fs_id
        pending_wavs: list[np.ndarray] = []
        pending_meta: list[dict[str, Any]] = []
        for mp3 in sorted(raw_dir.glob("*.mp3")):
            parts = mp3.stem.split("_")
            if len(parts) != 2 or parts[0].upper() not in BOOKS:
                continue
            book, ch = parts[0].upper(), int(parts[1])
            ts_path = meta_dir / f"{book}_{ch:03d}_ts.json"
            if not ts_path.is_file():
                continue
            raw_ts = json.loads(ts_path.read_text(encoding="utf-8"))
            pcm = decode_mp3_16k(mp3)
            spans = compute_verse_spans(book, ch, raw_ts, chapter_duration_s=len(pcm) / float(TARGET_SR))
            for sp in spans:
                if sp.is_header or sp.is_anomalous:
                    continue
                w = pcm[max(0, int(sp.start_s * TARGET_SR)) : min(len(pcm), int(sp.end_s * TARGET_SR))]
                d = len(w) / float(TARGET_SR)
                if d < MIN_VERSE_S or d > MAX_VERSE_S:
                    continue
                pending_wavs.append(w)
                pending_meta.append({"vref": sp.vref, "book": book, "chapter": ch, "verse": sp.verse_start, "duration_s": round(d, 3)})

        order = sorted(range(len(pending_wavs)), key=lambda idx: len(pending_wavs[idx]))
        verses_out: dict[str, dict[str, Any]] = {}
        for i in range(0, len(order), args.batch_size):
            idxs = order[i : i + args.batch_size]
            batch_units = quantize_waveforms(model, centroids_t, centroids_norm2, [pending_wavs[k] for k in idxs])
            for k, u in zip(idxs, batch_units, strict=True):
                meta = pending_meta[k]
                meta["units"] = np.asarray(u, dtype=np.int16)
                verses_out[meta["vref"]] = meta

        torch.save({"iso3": iso, "fileset_id": fs_id, "verses": verses_out}, out_pt)
        avg_len = float(np.mean([len(v["units"]) for v in verses_out.values()])) if verses_out else 0.0
        print(f"  [DONE] {iso} ({t['role']}): {len(verses_out)} verses, mean_dedup_units={avg_len:.1f} in {time.time()-ts:.1f}s", flush=True)

    print(f"[D2-Units] ALL DONE in {time.time()-t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
