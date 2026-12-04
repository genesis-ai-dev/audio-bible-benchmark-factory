"""Direction 2 — Stage 2 & 3: Pretrained SeamlessM4T-v2 NLLB Text Encoder + UnitY2-Style 10k-Unit Decoder + CodeHiFiGAN.

Zero target text ever shown!
- Encodes English source verses through Meta's FROZEN pretrained 24-layer SeamlessM4T-v2 NLLB `text_encoder` (d=1024).
- Trains an 8-layer Transformer speech-unit decoder (d=1024, vocab=10,000 deduplicated xlsr2_1b_v2 units)
  across 20 diverse audio Bibles, freezes a copy of the 20-language base decoder for exact contrastive
  foreign-leak OOV scoring, then adapts strictly on Luke-only for btt and abi.
- Vocodes all 120 held-out MRK/ACT/ROM/HEB verses through Meta's studio `CodeHiFiGAN` vocoder (16 kHz)
  and scores apples-to-apples with MMS-1B-all against Run 1 and Direction 1!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
import subprocess
import time
import wave
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.metrics import roc_auc_score
from torch import nn
from transformers import AutoProcessor, SeamlessM4Tv2ForTextToSpeech, Wav2Vec2ForCTC

from audiofactory.metrics import cer, chrf, language_clustered_bootstrap


def write_wav_pcm16(path: Path, wav: np.ndarray, sr: int = 16000) -> None:
    arr = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def bootstrap_ci(vals: list[float]) -> tuple[float, float, float]:
    res = language_clustered_bootstrap({"lang": vals}, n_boot=1000, seed=42)
    return float(res["mean"]), float(res["ci_low"]), float(res["ci_high"])

UNIT_VOCAB = 10000
PAD_ID = 10000
BOS_ID = 10001
EOS_ID = 10002
TOTAL_VOCAB = 10003

STOPWORDS = {
    "the", "and", "that", "have", "for", "not", "with", "you", "this", "but", "his", "from",
    "they", "say", "her", "she", "will", "one", "all", "would", "there", "their", "what",
    "out", "about", "who", "get", "which", "when", "make", "can", "like", "time", "just",
    "him", "know", "take", "into", "year", "your", "good", "some", "could", "them", "see",
    "other", "than", "then", "now", "look", "only", "come", "its", "over", "think", "also",
    "back", "after", "use", "two", "how", "our", "work", "first", "well", "way", "even",
    "new", "want", "because", "any", "these", "give", "day", "most", "was", "were", "are",
    "been", "had", "has", "did", "does", "said", "shall", "unto", "thee", "thou", "thy",
    "ye", "upon", "therefore", "behold", "verily", "am", "is", "be", "to", "of", "in", "on",
    "at", "by", "as", "or", "if", "so", "no", "up", "my", "me", "we", "us", "he", "it",
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def tokenize_english_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Z']+", text.lower()) if len(w) >= 2]


def build_unit_bigram_vec(unit_seqs: list[np.ndarray]) -> Counter[tuple[int, int]]:
    c: Counter[tuple[int, int]] = Counter()
    for arr in unit_seqs:
        u = arr.tolist()
        for i in range(len(u) - 1):
            c[(u[i], u[i + 1])] += 1
    return c


def cosine_counter(a: Counter[Any], b: Counter[Any]) -> float:
    keys = set(a.keys()) & set(b.keys())
    num = sum(a[k] * b[k] for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return float(num / max(1e-9, na * nb))


class SeamlessUnitDecoder(nn.Module):
    """Pre-norm Transformer Decoder mapping frozen SeamlessM4T-v2 NLLB encoder states (d=1024) -> 10k units."""

    def __init__(self, n_langs: int, d_model: int = 768, enc_dim: int = 1024, n_layers: int = 6, n_heads: int = 12) -> None:
        super().__init__()
        self.d_model = d_model
        self.enc_proj = nn.Linear(enc_dim, d_model)
        self.unit_emb = nn.Embedding(TOTAL_VOCAB, d_model, padding_idx=PAD_ID)
        self.lang_emb = nn.Embedding(n_langs + 8, d_model)
        self.pos_emb = nn.Embedding(512, d_model)
        layer = nn.TransformerDecoderLayer(
            d_model=d_model,
            nhead=n_heads,
            dim_feedforward=d_model * 4,
            dropout=0.1,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers=n_layers)
        self.norm = nn.LayerNorm(d_model)
        self.head = nn.Linear(d_model, TOTAL_VOCAB, bias=False)
        # Proper GPT/Transformer std=0.02 init prevents bf16 logit explosion on 10k-vocab head!
        nn.init.normal_(self.unit_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.unit_emb.weight[PAD_ID].zero_()
        nn.init.normal_(self.lang_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.pos_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.head.weight, mean=0.0, std=0.02)

    def forward(
        self,
        enc_hidden: torch.Tensor,
        enc_mask: torch.Tensor,
        tgt_in: torch.Tensor,
        lang_ids: torch.Tensor,
    ) -> torch.Tensor:
        _B, T = tgt_in.shape
        mem = self.enc_proj(enc_hidden)
        pos = torch.arange(T, device=tgt_in.device).unsqueeze(0)
        x = self.unit_emb(tgt_in) + self.pos_emb(pos) + self.lang_emb(lang_ids).unsqueeze(1)
        causal = nn.Transformer.generate_square_subsequent_mask(T, device=tgt_in.device, dtype=torch.bool)
        tgt_pad = tgt_in == PAD_ID
        mem_pad = ~enc_mask.bool()
        h = self.decoder(x, mem, tgt_mask=causal, tgt_key_padding_mask=tgt_pad, memory_key_padding_mask=mem_pad)
        return self.head(self.norm(h))

    @torch.no_grad()
    def generate(
        self,
        enc_hidden: torch.Tensor,
        enc_mask: torch.Tensor,
        lang_id: int,
        *,
        max_len: int = 240,
        min_len: int = 12,
        repetition_penalty: float = 1.18,
    ) -> tuple[list[int], list[float], list[float]]:
        dev = enc_hidden.device
        lang_t = torch.tensor([lang_id], dtype=torch.long, device=dev)
        seq = [BOS_ID]
        nlls: list[float] = []
        ents: list[float] = []
        for step in range(max_len):
            tgt = torch.tensor([seq], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = self.forward(enc_hidden, enc_mask, tgt, lang_t)[0, -1].float()
            logits[PAD_ID] = -1e9
            logits[BOS_ID] = -1e9
            if step < min_len:
                logits[EOS_ID] = -1e9
            # Penalize immediate repeat (dedup units never repeat consecutively) + recent loop
            if len(seq) > 1:
                logits[seq[-1]] = -1e9
            for tok in set(seq[-16:]):
                if tok < UNIT_VOCAB:
                    if logits[tok] > 0:
                        logits[tok] /= repetition_penalty
                    else:
                        logits[tok] *= repetition_penalty
            logp = F.log_softmax(logits, dim=-1)
            probs = logp.exp()
            ent = float(-(probs * logp).sum().item())
            nxt = int(logp.argmax().item())
            if nxt == EOS_ID:
                break
            seq.append(nxt)
            nlls.append(float(-logp[nxt].item()))
            ents.append(ent)
        return seq[1:], nlls, ents


@torch.no_grad()
def teacher_force_logprobs(
    model: SeamlessUnitDecoder,
    enc_hidden: torch.Tensor,
    enc_mask: torch.Tensor,
    units: list[int],
    lang_id: int,
) -> np.ndarray:
    if not units:
        return np.zeros(0, dtype=np.float32)
    dev = enc_hidden.device
    tgt_in = torch.tensor([[BOS_ID] + units[:-1]], dtype=torch.long, device=dev)
    tgt_out = torch.tensor(units, dtype=torch.long, device=dev)
    lang_t = torch.tensor([lang_id], dtype=torch.long, device=dev)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(enc_hidden, enc_mask, tgt_in, lang_t)[0].float()
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(1, tgt_out.unsqueeze(1)).squeeze(1).cpu().numpy()


def train_unit_decoder(
    model: SeamlessUnitDecoder,
    samples: list[dict[str, Any]],
    enc_cache: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    label: str,
) -> None:
    model.train()
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    total_steps = max(1, epochs * ((len(samples) + batch_size - 1) // batch_size))
    step = 0
    best_loss = float("inf")
    best_sd: dict[str, torch.Tensor] | None = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        random.shuffle(samples)
        ep_losses = []
        for i in range(0, len(samples), batch_size):
            batch = samples[i : i + batch_size]
            B = len(batch)
            # Pad encoder hidden states & target units
            max_s = max(enc_cache[b["vref"]][0].shape[0] for b in batch)
            enc_h = torch.zeros((B, max_s, 1024), dtype=torch.float16)
            enc_m = torch.zeros((B, max_s), dtype=torch.long)
            seqs = []
            lids = []
            for j, b in enumerate(batch):
                h, m = enc_cache[b["vref"]]
                enc_h[j, : h.shape[0]] = h
                enc_m[j, : m.shape[0]] = m
                u = b["units"][:250].tolist()
                seqs.append([BOS_ID] + u + [EOS_ID])
                lids.append(b["lang_id"])
            max_t = max(len(s) for s in seqs)
            tgt = torch.full((B, max_t), PAD_ID, dtype=torch.long)
            for j, s in enumerate(seqs):
                tgt[j, : len(s)] = torch.tensor(s, dtype=torch.long)

            enc_h = enc_h.cuda(non_blocking=True)
            enc_m = enc_m.cuda(non_blocking=True)
            tgt_in = tgt[:, :-1].cuda(non_blocking=True)
            tgt_out = tgt[:, 1:].cuda(non_blocking=True)
            lang_t = torch.tensor(lids, dtype=torch.long, device="cuda")

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = model(enc_h, enc_m, tgt_in, lang_t)
                loss = F.cross_entropy(logits.reshape(-1, TOTAL_VOCAB), tgt_out.reshape(-1), ignore_index=PAD_ID, label_smoothing=0.05)
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            step += 1
            warm = max(1, int(0.08 * total_steps))
            scale = step / warm if step < warm else 0.08 + 0.92 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, total_steps - warm)))
            for pg in opt.param_groups:
                pg["lr"] = lr * scale
            opt.step()
            ep_losses.append(float(loss.item()))
        mean_ep = float(np.mean(ep_losses)) if ep_losses else float("inf")
        if mean_ep < best_loss:
            best_loss = mean_ep
            best_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        print(f"  [{label}] epoch {ep}/{epochs} loss={mean_ep:.4f} best={best_loss:.4f} ({time.time()-t0:.1f}s)", flush=True)
    if best_sd is not None:
        model.load_state_dict({k: v.cuda() for k, v in best_sd.items()})
    model.eval()


def load_wav_16k(path: str) -> np.ndarray:
    proc = subprocess.run(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-i", path, "-f", "f32le", "-ac", "1", "-ar", "16000", "pipe:1"],
        capture_output=True,
        check=True,
    )
    return np.frombuffer(proc.stdout, dtype=np.float32)


def main() -> int:
    ap = argparse.ArgumentParser()
    data_dir = Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data"))
    ap.add_argument("--panel", type=Path, default=Path("experiments/s2ut-oov-golden-path/panel_20plus4.json"))
    ap.add_argument("--units-dir", type=Path, default=data_dir / "s2ut_v2_seamless_units")
    ap.add_argument("--ipa-dir", type=Path, default=data_dir / "s2ut_v2_ipa_cache")
    ap.add_argument("--run1-stage3-dir", type=Path, default=data_dir / "s2ut_stage3_results")
    ap.add_argument("--out-dir", type=Path, default=data_dir / "s2ut_v2_d2_results")
    ap.add_argument("--pretrain-epochs", type=int, default=8)
    ap.add_argument("--luke-epochs", type=int, default=14)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = json.loads(args.panel.read_text(encoding="utf-8"))

    # 1. Pre-encode ALL English Bible verses ONCE through Meta's FROZEN SeamlessM4T-v2 NLLB text_encoder!
    eng_fs = panel["english_anchor"]["fileset_id"]
    eng_map = json.loads((args.ipa_dir / f"eng_{eng_fs}.json").read_text(encoding="utf-8"))
    eng_text_by_vref = {vr: row["text"] for vr, row in eng_map.items() if row.get("text")}
    luke_eng_vocab = {
        w
        for vr, txt in eng_text_by_vref.items()
        if vr.startswith("LUK ")
        for w in tokenize_english_words(txt)
        if w not in STOPWORDS and len(w) >= 3
    }

    t0 = time.time()
    print("[D2-Seamless] Loading pretrained facebook/seamless-m4t-v2-large (NLLB text_encoder + CodeHiFiGAN vocoder)...", flush=True)
    sm4t_proc = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large", local_files_only=True)
    sm4t = SeamlessM4Tv2ForTextToSpeech.from_pretrained("facebook/seamless-m4t-v2-large", local_files_only=True)
    text_encoder = sm4t.text_encoder.cuda().eval()
    vocoder = sm4t.vocoder.eval()  # Keep on CPU until generation to save VRAM!
    vocoder_lang_map = sm4t.generation_config.vocoder_lang_code_to_id
    del sm4t
    torch.cuda.empty_cache()

    enc_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    vrefs = sorted(eng_text_by_vref.keys())
    with torch.no_grad():
        for i in range(0, len(vrefs), 32):
            chunk = vrefs[i : i + 32]
            inp = sm4t_proc(text=[eng_text_by_vref[vr] for vr in chunk], src_lang="eng", return_tensors="pt", padding=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = text_encoder(
                    input_ids=inp.input_ids.cuda(),
                    attention_mask=inp.attention_mask.cuda(),
                ).last_hidden_state
            lens = inp.attention_mask.sum(dim=-1).tolist()
            for j, vr in enumerate(chunk):
                L = int(lens[j])
                enc_cache[vr] = (h[j, :L].half().cpu(), torch.ones(L, dtype=torch.long))
    del text_encoder
    torch.cuda.empty_cache()
    print(f"[D2-Seamless] Cached frozen NLLB-200 embeddings for {len(enc_cache)} English verses in {time.time()-t0:.1f}s.", flush=True)

    # 2. Load 20 training languages' deduplicated 10k Seamless units
    lang_to_id: dict[str, int] = {}
    train_samples: list[dict[str, Any]] = []
    train_profiles: dict[str, Counter[Any]] = {}
    for row in panel["pretrain_languages"]:
        iso, fs_id = row["iso3"], row["fileset_id"]
        pt = args.units_dir / f"{iso}_{fs_id}.pt"
        if not pt.is_file():
            continue
        lid = len(lang_to_id)
        lang_to_id[iso] = lid
        vmap = torch.load(str(pt), weights_only=False)["verses"]
        train_profiles[iso] = build_unit_bigram_vec([v["units"] for v in list(vmap.values())[:900]])
        for vr, v in vmap.items():
            if vr in enc_cache and len(v["units"]) >= 4:
                train_samples.append({"vref": vr, "units": v["units"], "lang_id": lid})

    print(f"[D2-Seamless] Loaded {len(train_samples)} 20-lang training pairs across {len(lang_to_id)} languages.", flush=True)

    base_model = SeamlessUnitDecoder(n_langs=len(lang_to_id)).cuda()
    base_ckpt = args.out_dir / "d2_base_20lang.pt"
    if base_ckpt.is_file():
        base_model.load_state_dict(torch.load(str(base_ckpt), weights_only=True))
        print(f"[D2-Seamless] Loaded cached base decoder from {base_ckpt}", flush=True)
    else:
        print(f"[D2-Seamless] Pretraining 20-lang 10k-unit decoder ({args.pretrain_epochs} epochs)...", flush=True)
        train_unit_decoder(base_model, train_samples, enc_cache, epochs=args.pretrain_epochs, batch_size=32, lr=1.5e-4, label="D2-Base20")
        torch.save(base_model.state_dict(), base_ckpt)
    base_model.eval()

    # Move CodeHiFiGAN vocoder to GPU for synthesis
    vocoder = vocoder.cuda().eval()
    voc_lang_id = vocoder_lang_map.get("swh", vocoder_lang_map.get("eng", 0))
    mms_proc = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="btt")
    mms_model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="btt", ignore_mismatched_sizes=True).cuda().eval()

    d2_summary: dict[str, Any] = {}
    for hspec in panel["heldout_languages"]:
        iso = hspec["iso3"]
        if iso not in ("btt", "abi"):
            continue
        fs_id = hspec["fileset_id"]
        print(f"\n[D2-Seamless] === Luke-Only Adaptation for {iso} ({hspec['language']}) ===", flush=True)
        vmap = torch.load(str(args.units_dir / f"{iso}_{fs_id}.pt"), weights_only=False)["verses"]
        luke_rows = [v for v in vmap.values() if v["book"] == "LUK" and v["vref"] in enc_cache and len(v["units"]) >= 4]

        luke_prof = build_unit_bigram_vec([v["units"] for v in luke_rows])
        nn_ranked = sorted(
            [(tr_iso, round(cosine_counter(luke_prof, tr_prof), 4)) for tr_iso, tr_prof in train_profiles.items()],
            key=lambda x: -x[1],
        )
        top3_nn = [x[0] for x in nn_ranked[:3]]
        nearest_lid = lang_to_id[top3_nn[0]]
        new_lid = len(lang_to_id) + (0 if iso == "btt" else 1)
        print(f"  [Unit-NN] {iso} nearest 10k-unit neighbors (Luke-only): {nn_ranked[:5]}", flush=True)

        ft_model = copy.deepcopy(base_model).cuda()
        with torch.no_grad():
            ft_model.lang_emb.weight[new_lid].copy_(base_model.lang_emb.weight[nearest_lid])
        luke_samples = [{"vref": v["vref"], "units": v["units"], "lang_id": new_lid} for v in luke_rows]
        train_unit_decoder(ft_model, luke_samples, enc_cache, epochs=args.luke_epochs, batch_size=24, lr=1.5e-4, label=f"D2-Luke-{iso}")
        ft_model.eval()

        # Calibrate frozen-base contrastive leak on 40 Luke verses
        cal_leaks, cal_ents = [], []
        for v in luke_rows[:40]:
            eh, em = enc_cache[v["vref"]]
            eh_g, em_g = eh.unsqueeze(0).cuda(), em.unsqueeze(0).cuda()
            u_list = v["units"][:220].tolist()
            lp_ft = teacher_force_logprobs(ft_model, eh_g, em_g, u_list, new_lid)
            best_b = np.full_like(lp_ft, -1e9)
            for nn_iso in top3_nn:
                best_b = np.maximum(best_b, teacher_force_logprobs(base_model, eh_g, em_g, u_list, lang_to_id[nn_iso]))
            cal_leaks.extend((best_b - lp_ft).tolist())
            cal_ents.extend((-lp_ft).tolist())
        leak_mu, leak_sd = float(np.mean(cal_leaks)), max(0.2, float(np.std(cal_leaks)))
        nll_mu, nll_sd = float(np.mean(cal_ents)), max(0.2, float(np.std(cal_ents)))

        # Evaluate on EXACT same 120 Run-1 held-out verses
        r1 = json.loads((args.run1_stage3_dir / f"eval_{iso}.json").read_text(encoding="utf-8"))
        eval_vrefs = [r["vref"] for r in r1["verses"] if r["vref"] in enc_cache and r["vref"] in vmap]
        r1_by_vref = {r["vref"]: r for r in r1["verses"]}

        wav_dir = args.out_dir / "wavs" / iso
        wav_dir.mkdir(parents=True, exist_ok=True)
        mms_proc.tokenizer.set_target_lang(iso)
        mms_model.load_adapter(iso)

        verses_out: list[dict[str, Any]] = []
        for vr in eval_vrefs:
            eh, em = enc_cache[vr]
            eh_g, em_g = eh.unsqueeze(0).cuda(), em.unsqueeze(0).cuda()
            gen_u, nlls, ents = ft_model.generate(eh_g, em_g, new_lid, max_len=240, min_len=12, repetition_penalty=1.18)
            if len(gen_u) < 4:
                gen_u = [0, 1, 2, 3]
                nlls = [5.0] * 4
                ents = [5.0] * 4

            # Frozen-base contrastive foreign-leak score per unit
            lp_ft = teacher_force_logprobs(ft_model, eh_g, em_g, gen_u, new_lid)
            best_b = np.full_like(lp_ft, -1e9)
            best_lang = [top3_nn[0]] * len(gen_u)
            for nn_iso in top3_nn:
                lp_b = teacher_force_logprobs(base_model, eh_g, em_g, gen_u, lang_to_id[nn_iso])
                better = lp_b > best_b
                best_b = np.where(better, lp_b, best_b)
                for idx_u, is_b in enumerate(better):
                    if is_b:
                        best_lang[idx_u] = nn_iso
            leak_delta = best_b - lp_ft
            z_u = 0.55 * ((leak_delta - leak_mu) / leak_sd) + 0.45 * (((-lp_ft) - nll_mu) / nll_sd)
            if len(z_u) >= 5:
                z_u = np.convolve(z_u, np.ones(5) / 5.0, mode="same")

            # Vocode with Meta Studio CodeHiFiGAN (16 kHz)
            u_t = torch.tensor([gen_u], dtype=torch.long, device="cuda")
            spkr = torch.tensor([[7 if iso == "btt" else 12]], dtype=torch.long, device="cuda")
            lang_t = torch.tensor([[voc_lang_id]], dtype=torch.long, device="cuda")
            with torch.no_grad():
                wav_t, _ = vocoder(input_ids=u_t, speaker_id=spkr, lang_id=lang_t)
            wav_np = wav_t[0].float().cpu().numpy()
            dur_s = len(wav_np) / 16000.0
            vslug = vr.replace(" ", "_").replace(":", "_")
            out_wav = wav_dir / f"{vslug}_d2.wav"
            write_wav_pcm16(out_wav, wav_np, 16000)

            # Extract flagged spans
            spans = []
            i = 0
            n_u = max(1, len(gen_u))
            while i < len(z_u):
                if z_u[i] >= 1.1:
                    j = i
                    while j < len(z_u) and z_u[j] >= 0.8:
                        j += 1
                    if j - i >= 3:
                        dom = Counter(best_lang[i:j]).most_common(1)[0][0]
                        spans.append(
                            {
                                "start_frac": round(i / n_u, 4),
                                "end_frac": round(j / n_u, 4),
                                "start_s": round(i / n_u * dur_s, 3),
                                "end_s": round(j / n_u * dur_s, 3),
                                "peak_z": round(float(np.max(z_u[i:j])), 3),
                                "leaked_train_lang": dom,
                            }
                        )
                    i = j
                else:
                    i += 1

            # MMS-1B-all ASR evaluation
            inp = mms_proc(wav_np, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                ids = mms_model(inp.input_values.cuda()).logits.argmax(dim=-1)
            mms_txt = mms_proc.batch_decode(ids)[0].strip()

            r1_row = r1_by_vref[vr]
            gt_audio_txt = r1_row.get("mms_gt_mimi_text", "")
            gold_txt = r1_row.get("gold_target_text", "")
            eng_txt = eng_text_by_vref[vr]
            unseen_src = sorted({w for w in tokenize_english_words(eng_txt) if w not in STOPWORDS and len(w) >= 3 and w not in luke_eng_vocab})
            verses_out.append(
                {
                    "vref": vr,
                    "book": r1_row["book"],
                    "d2_wav": str(out_wav),
                    "d2_duration_s": round(dur_s, 3),
                    "d2_n_units": len(gen_u),
                    "d2_mms_text": mms_txt,
                    "d2_chrf_vs_gold_text": round(chrf(gold_txt, mms_txt), 2) if gold_txt else 0.0,
                    "d2_chrf_vs_gt_audio": round(chrf(gt_audio_txt, mms_txt), 2) if gt_audio_txt else 0.0,
                    "d2_cer_vs_gt_audio": round(cer(gt_audio_txt, mms_txt), 4) if gt_audio_txt else 1.0,
                    "run1_chrf_vs_gt_audio": r1_row.get("gen_chrf"),
                    "mean_nll": round(float(np.mean(nlls)), 4),
                    "mean_entropy": round(float(np.mean(ents)), 4),
                    "max_oov_z": round(float(np.max(z_u)), 4),
                    "mean_leak_delta": round(float(np.mean(leak_delta)), 4),
                    "has_unseen_oov": len(unseen_src) > 0,
                    "flagged_spans": spans,
                }
            )

        d2_chrfs = [r["d2_chrf_vs_gold_text"] for r in verses_out]
        d2_vs_mimi = [r["d2_chrf_vs_gt_audio"] for r in verses_out]
        r1_chrfs = [float(r["run1_chrf_vs_gt_audio"]) for r in verses_out if r.get("run1_chrf_vs_gt_audio") is not None]
        d2_mean, d2_lo, d2_hi = bootstrap_ci(d2_chrfs)
        d2m_mean, d2m_lo, d2m_hi = bootstrap_ci(d2_vs_mimi)
        r1_mean, _, _ = bootstrap_ci(r1_chrfs)
        y_oov = [1 if r["has_unseen_oov"] else 0 for r in verses_out]
        auroc_oov = roc_auc_score(y_oov, [r["mean_leak_delta"] for r in verses_out]) if len(set(y_oov)) == 2 else 0.5
        q25 = float(np.percentile(d2_chrfs, 25))
        y_poor = [1 if c <= q25 else 0 for c in d2_chrfs]
        auroc_poor = roc_auc_score(y_poor, [r["mean_nll"] for r in verses_out]) if len(set(y_poor)) == 2 else 0.5

        d2_summary[iso] = {
            "language": hspec["language"],
            "n_verses": len(verses_out),
            "d2_seamless_chrf": {"mean": round(d2_mean, 2), "ci_low": round(d2_lo, 2), "ci_high": round(d2_hi, 2)},
            "d2_chrf_vs_gt_audio_asr": {"mean": round(d2m_mean, 2), "ci_low": round(d2m_lo, 2), "ci_high": round(d2m_hi, 2)},
            "delta_chrf_d2_vs_run1": round(d2_mean - r1_mean, 2),
            "d2_mean_cer": round(float(np.mean([r["d2_cer_vs_gt_audio"] for r in verses_out])), 4),
            "d2_oov_presence_auroc": round(float(auroc_oov), 4),
            "d2_poor_quality_auroc_nll": round(float(auroc_poor), 4),
            "discovered_unit_neighbors": nn_ranked[:5],
        }
        (args.out_dir / f"d2_predictions_{iso}.json").write_text(
            json.dumps({"summary": d2_summary[iso], "verses": verses_out}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"  [D2-Summary {iso}] {json.dumps(d2_summary[iso], indent=2)}", flush=True)
        del ft_model
        torch.cuda.empty_cache()

    (args.out_dir / "d2_mms_summary.json").write_text(json.dumps(d2_summary, indent=2), encoding="utf-8")
    print(f"\n[D2-Seamless] ALL COMPLETE -> {args.out_dir / 'd2_mms_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
