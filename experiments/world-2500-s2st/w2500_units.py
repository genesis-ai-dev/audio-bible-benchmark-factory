"""Shared SeamlessM4T-v2 XLSR-2B (layer 35 + kmeans_10k) unit extractor and VAD utilities."""

from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
import torch
from transformers import Wav2Vec2Config, Wav2Vec2Model

TARGET_SR = 16000
EXTRACT_LAYER = 35


def load_xlsr2_1b_v2_hf(ckpt_path: Path, max_layers: int = EXTRACT_LAYER) -> Wav2Vec2Model:
    """Convert Meta fairseq xlsr2_1b_v2.pt directly into a truncated HF Wav2Vec2Model (zero fairseq dep)."""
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

    model.load_state_dict(mapped, strict=False)
    return model


def decode_audio_mono_16k(path: Path) -> np.ndarray:
    """Decode any audio/video container to mono 16 kHz float32."""
    proc = subprocess.run(
        [
            "ffmpeg", "-hide_banner", "-loglevel", "error",
            "-i", str(path), "-f", "f32le", "-ac", "1", "-ar", str(TARGET_SR), "pipe:1",
        ],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def deduplicate_uint16(units: list[int]) -> np.ndarray:
    out: list[int] = []
    prev = -1
    for u in units:
        if u != prev:
            out.append(u)
            prev = u
    return np.asarray(out, dtype=np.uint16)


@torch.no_grad()
def extract_units_10k_batch(
    wavs: list[np.ndarray],
    xlsr_model: Wav2Vec2Model,
    centroids_t: torch.Tensor,
    centroids_norm2: torch.Tensor,
    *,
    batch_size: int = 8,
) -> list[np.ndarray]:
    """Batch-quantize 16 kHz float32 waveforms into deduplicated K=10,000 uint16 unit arrays."""
    if not wavs:
        return []
    # Sort by length to minimize padding waste, then restore original order!
    order = sorted(range(len(wavs)), key=lambda i: len(wavs[i]))
    out: list[np.ndarray | None] = [None] * len(wavs)

    for start in range(0, len(order), batch_size):
        idxs = order[start : start + batch_size]
        sub = [wavs[i] for i in idxs]
        max_l = max(len(w) for w in sub)
        batch = torch.zeros((len(sub), max_l), dtype=torch.float32)
        mask = torch.zeros((len(sub), max_l), dtype=torch.long)
        for bi, w in enumerate(sub):
            t = torch.from_numpy(w)
            t = (t - t.mean()) / (t.std() + 1e-7)
            batch[bi, : len(w)] = t
            mask[bi, : len(w)] = 1

        in_vals = batch.cuda(non_blocking=True)
        att_mask = mask.cuda(non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            feats = xlsr_model(in_vals, attention_mask=att_mask).last_hidden_state.float()
        out_lens = xlsr_model._get_feat_extract_output_lengths(att_mask.sum(dim=-1)).cpu().tolist()

        B, T, D = feats.shape
        flat = feats.reshape(-1, D)
        scores = 2.0 * (flat @ centroids_t) - centroids_norm2.unsqueeze(0)
        ids = scores.argmax(dim=-1).view(B, T).cpu().tolist()
        for orig_i, row_ids, ol in zip(idxs, ids, out_lens, strict=True):
            out[orig_i] = deduplicate_uint16(row_ids[: max(1, int(ol))])

    return [x if x is not None else np.zeros((0,), dtype=np.uint16) for x in out]


def trim_and_validate_vad_eos(
    seg: np.ndarray,
    *,
    sr: int = TARGET_SR,
    min_dur_s: float = 0.9,
    max_dur_s: float = 22.0,
    reject_hard_cut: bool = True,
) -> np.ndarray | None:
    """Snap speech boundaries to clean silence and reject clipped/silent cuts."""
    if len(seg) < int(min_dur_s * sr):
        return None
    hop = int(0.02 * sr)
    n_frames = len(seg) // hop
    if n_frames < int(min_dur_s / 0.02):
        return None
    frames = seg[: n_frames * hop].reshape(n_frames, hop)
    rms = np.sqrt(np.mean(frames * frames, axis=1) + 1e-12)
    peak_rms = float(np.percentile(rms, 95))
    if peak_rms < 0.012:
        return None
    thresh = max(0.006, peak_rms * 0.12)
    active = np.where(rms >= thresh)[0]
    if len(active) < 20:
        return None
    if reject_hard_cut and rms[-1] > peak_rms * 0.45 and rms[-2] > peak_rms * 0.45:
        return None
    pad_f = 5
    f0 = max(0, int(active[0]) - pad_f)
    f1 = min(n_frames, int(active[-1]) + pad_f + 1)
    trimmed = seg[f0 * hop : f1 * hop]
    dur = len(trimmed) / float(sr)
    if dur < min_dur_s or dur > max_dur_s:
        return None
    if float(np.mean(rms[f0:f1] >= thresh)) < 0.30:
        return None
    return trimmed.astype(np.float32)
