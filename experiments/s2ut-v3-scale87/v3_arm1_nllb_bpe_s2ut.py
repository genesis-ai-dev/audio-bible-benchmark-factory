"""v3 Arm 1: 87-Language Frozen Meta NLLB-200 Encoder + 8-Layer Speech-BPE Decoder (vocab=4,096) -> CodeHiFiGAN.

Upgrades over Run 2 D2:
1. 4.35x language scale: 87 training languages (79 Bible Brain + 8 LangQuest CC0 = ~284k verse pairs, 896 hrs).
2. Zero truncation: Speech-BPE (K=1024 medoids + 3072 BPE merges = 4,096 vocab) cuts verse length ~2.5x,
   allowing full-verse training & generation (`max_len=460` BPE tokens = ~1,150 raw units!).
3. Proper std=0.02 initialization + cosine LR + best-checkpoint saving + frozen-87-lang-base contrastive OOV scoring.
4. Evaluates ALL 4 unseen held-out languages (abi, asm, btt, pap) on identical Run-1 held-out MRK/ACT/ROM/HEB splits
   with Meta Studio CodeHiFiGAN vocoding + MMS-1B-all chrF++/CER + OOV & Error AUROC!
"""

from __future__ import annotations

import argparse
import copy
import json
import math
import os
import random
import re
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


def bootstrap_ci(vals: list[float]) -> tuple[float, float, float]:
    res = language_clustered_bootstrap({"lang": vals}, n_boot=1000, seed=42)
    return float(res["mean"]), float(res["ci_low"]), float(res["ci_high"])


def tokenize_english_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Z']+", text.lower()) if len(w) >= 2]


def write_wav_pcm16(path: Path, wav: np.ndarray, sr: int = 16000) -> None:
    arr = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def build_bpe_bigram_vec(seqs: list[np.ndarray]) -> Counter[tuple[int, int]]:
    c: Counter[tuple[int, int]] = Counter()
    for arr in seqs:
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


class SpeechBPEDecoder(nn.Module):
    """8-layer Pre-Norm Transformer Decoder: frozen NLLB-200 states (d=1024) -> Speech-BPE (vocab=4096)."""

    def __init__(self, vocab_size: int, n_langs: int, d_model: int = 768, enc_dim: int = 1024, n_layers: int = 8, n_heads: int = 12) -> None:
        super().__init__()
        self.vocab_size = vocab_size
        self.pad_id = vocab_size
        self.bos_id = vocab_size + 1
        self.eos_id = vocab_size + 2
        self.total_vocab = vocab_size + 3

        self.enc_proj = nn.Linear(enc_dim, d_model)
        self.tok_emb = nn.Embedding(self.total_vocab, d_model, padding_idx=self.pad_id)
        self.lang_emb = nn.Embedding(n_langs + 16, d_model)
        self.pos_emb = nn.Embedding(640, d_model)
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
        self.head = nn.Linear(d_model, self.total_vocab, bias=False)

        nn.init.normal_(self.tok_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.tok_emb.weight[self.pad_id].zero_()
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
        x = self.tok_emb(tgt_in) + self.pos_emb(pos) + self.lang_emb(lang_ids).unsqueeze(1)
        causal = nn.Transformer.generate_square_subsequent_mask(T, device=tgt_in.device, dtype=torch.bool)
        h = self.decoder(
            x, mem, tgt_mask=causal, tgt_key_padding_mask=(tgt_in == self.pad_id), memory_key_padding_mask=(~enc_mask.bool())
        )
        return self.head(self.norm(h))

    @torch.no_grad()
    def generate(
        self,
        enc_hidden: torch.Tensor,
        enc_mask: torch.Tensor,
        lang_id: int,
        *,
        max_len: int = 440,
        min_len: int = 10,
        repetition_penalty: float = 1.15,
    ) -> tuple[list[int], list[float], list[float]]:
        dev = enc_hidden.device
        lang_t = torch.tensor([lang_id], dtype=torch.long, device=dev)
        seq = [self.bos_id]
        nlls: list[float] = []
        ents: list[float] = []
        for step in range(max_len):
            tgt = torch.tensor([seq], dtype=torch.long, device=dev)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits = self.forward(enc_hidden, enc_mask, tgt, lang_t)[0, -1].float()
            logits[self.pad_id] = -1e9
            logits[self.bos_id] = -1e9
            if step < min_len:
                logits[self.eos_id] = -1e9
            for tok in set(seq[-16:]):
                if tok < self.vocab_size:
                    if logits[tok] > 0:
                        logits[tok] /= repetition_penalty
                    else:
                        logits[tok] *= repetition_penalty
            logp = F.log_softmax(logits, dim=-1)
            probs = logp.exp()
            ent = float(-(probs * logp).sum().item())
            nxt = int(logp.argmax().item())
            if nxt == self.eos_id:
                break
            seq.append(nxt)
            nlls.append(float(-logp[nxt].item()))
            ents.append(ent)
        return seq[1:], nlls, ents


@torch.no_grad()
def teacher_force_logprobs(
    model: SpeechBPEDecoder,
    enc_hidden: torch.Tensor,
    enc_mask: torch.Tensor,
    tokens: list[int],
    lang_id: int,
) -> np.ndarray:
    if not tokens:
        return np.zeros(0, dtype=np.float32)
    dev = enc_hidden.device
    tgt_in = torch.tensor([[model.bos_id] + tokens[:-1]], dtype=torch.long, device=dev)
    tgt_out = torch.tensor(tokens, dtype=torch.long, device=dev)
    lang_t = torch.tensor([lang_id], dtype=torch.long, device=dev)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(enc_hidden, enc_mask, tgt_in, lang_t)[0].float()
    logp = F.log_softmax(logits, dim=-1)
    return logp.gather(1, tgt_out.unsqueeze(1)).squeeze(1).cpu().numpy()


def train_decoder(
    model: SpeechBPEDecoder,
    samples: list[dict[str, Any]],
    enc_cache: dict[str, tuple[torch.Tensor, torch.Tensor]],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    label: str,
    max_seq: int = 460,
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
            max_s = max(enc_cache[b["vref"]][0].shape[0] for b in batch)
            enc_h = torch.zeros((B, max_s, 1024), dtype=torch.float16)
            enc_m = torch.zeros((B, max_s), dtype=torch.long)
            seqs = []
            lids = []
            for j, b in enumerate(batch):
                h, m = enc_cache[b["vref"]]
                enc_h[j, : h.shape[0]] = h
                enc_m[j, : m.shape[0]] = m
                u = b["bpe"][:max_seq].tolist()
                seqs.append([model.bos_id] + u + [model.eos_id])
                lids.append(b["lang_id"])
            max_t = max(len(s) for s in seqs)
            tgt = torch.full((B, max_t), model.pad_id, dtype=torch.long)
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
                loss = F.cross_entropy(
                    logits.reshape(-1, model.total_vocab),
                    tgt_out.reshape(-1),
                    ignore_index=model.pad_id,
                    label_smoothing=0.05,
                )
            if not torch.isfinite(loss):
                continue
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            step += 1
            warm = max(1, int(0.06 * total_steps))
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


def expand_bpe_to_medoids(bpe_tokens: list[int], token_to_medoids: list[list[int]]) -> list[int]:
    out: list[int] = []
    prev = -1
    for t in bpe_tokens:
        if 0 <= t < len(token_to_medoids):
            for u in token_to_medoids[t]:
                if u != prev:
                    out.append(u)
                    prev = u
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    data_dir = Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data"))
    ap.add_argument("--bpe-dir", type=Path, default=data_dir / "s2ut_v3_scale87" / "bpe")
    ap.add_argument("--ipa-dir", type=Path, default=data_dir / "s2ut_v2_ipa_cache")
    ap.add_argument("--run1-stage3-dir", type=Path, default=data_dir / "s2ut_stage3_results")
    ap.add_argument("--out-dir", type=Path, default=data_dir / "s2ut_v3_scale87" / "arm1_nllb")
    ap.add_argument("--pretrain-epochs", type=int, default=8)
    ap.add_argument("--luke-epochs", type=int, default=18)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_meta = json.loads((args.bpe_dir / "speech_bpe_4096.json").read_text(encoding="utf-8"))
    vocab_size = int(tok_meta["vocab_size"])
    token_to_medoids: list[list[int]] = tok_meta["token_to_medoids"]

    # 1. Cache frozen Meta SeamlessM4T-v2 NLLB-200 English verse embeddings
    eng_map = json.loads((args.ipa_dir / "eng_ENGESVN1DA.json").read_text(encoding="utf-8"))
    eng_text_by_vref = {vr: row["text"] for vr, row in eng_map.items() if row.get("text")}
    luke_eng_vocab = {
        w
        for vr, txt in eng_text_by_vref.items()
        if vr.startswith("LUK ")
        for w in tokenize_english_words(txt)
        if w not in STOPWORDS and len(w) >= 3
    }

    t0 = time.time()
    print("[v3-Arm1] Loading SeamlessM4T-v2 NLLB text_encoder + Studio CodeHiFiGAN vocoder...", flush=True)
    sm4t_proc = AutoProcessor.from_pretrained("facebook/seamless-m4t-v2-large", local_files_only=True)
    sm4t = SeamlessM4Tv2ForTextToSpeech.from_pretrained("facebook/seamless-m4t-v2-large", local_files_only=True)
    text_encoder = sm4t.text_encoder.cuda().eval()
    vocoder = sm4t.vocoder.eval()
    voc_lang_map = sm4t.generation_config.vocoder_lang_code_to_id
    del sm4t
    torch.cuda.empty_cache()

    enc_cache: dict[str, tuple[torch.Tensor, torch.Tensor]] = {}
    vrefs = sorted(eng_text_by_vref.keys())
    with torch.no_grad():
        for i in range(0, len(vrefs), 32):
            chunk = vrefs[i : i + 32]
            inp = sm4t_proc(text=[eng_text_by_vref[vr] for vr in chunk], src_lang="eng", return_tensors="pt", padding=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                h = text_encoder(input_ids=inp.input_ids.cuda(), attention_mask=inp.attention_mask.cuda()).last_hidden_state
            lens = inp.attention_mask.sum(dim=-1).tolist()
            for j, vr in enumerate(chunk):
                L = int(lens[j])
                enc_cache[vr] = (h[j, :L].half().cpu(), torch.ones(L, dtype=torch.long))
    del text_encoder
    torch.cuda.empty_cache()
    print(f"[v3-Arm1] Cached {len(enc_cache)} frozen NLLB-200 verse embeddings in {time.time()-t0:.1f}s.", flush=True)

    # 2. Load ALL 87 Speech-BPE training languages
    train_enc = torch.load(str(args.bpe_dir / "train_87lang_bpe.pt"), weights_only=False)
    held_enc = torch.load(str(args.bpe_dir / "heldout_4lang_bpe.pt"), weights_only=False)

    lang_to_id: dict[str, int] = {}
    train_samples: list[dict[str, Any]] = []
    train_profiles: dict[str, Counter[Any]] = {}
    for lang_key in sorted(train_enc.keys()):
        vmap = train_enc[lang_key]["verses"]
        paired = [v for vr, v in vmap.items() if vr in enc_cache and len(v["bpe"]) >= 2]
        if not paired:
            continue
        lid = len(lang_to_id)
        lang_to_id[lang_key] = lid
        train_profiles[lang_key] = build_bpe_bigram_vec([v["bpe"] for v in paired[:800]])
        for v in paired:
            train_samples.append({"vref": v["vref"], "bpe": v["bpe"], "lang_id": lid})

    print(f"[v3-Arm1] Loaded {len(train_samples):,} training pairs across {len(lang_to_id)} languages (vocab={vocab_size}).", flush=True)

    base_model = SpeechBPEDecoder(vocab_size=vocab_size, n_langs=len(lang_to_id)).cuda()
    base_ckpt = args.out_dir / "arm1_base_87lang.pt"
    if base_ckpt.is_file():
        base_model.load_state_dict(torch.load(str(base_ckpt), weights_only=True))
        print(f"[v3-Arm1] Loaded cached 87-lang base checkpoint {base_ckpt}", flush=True)
    else:
        print(f"[v3-Arm1] Pretraining 8-layer Speech-BPE decoder on 87 languages ({args.pretrain_epochs} epochs)...", flush=True)
        train_decoder(base_model, train_samples, enc_cache, epochs=args.pretrain_epochs, batch_size=32, lr=2.0e-4, label="Arm1-Base87")
        torch.save(base_model.state_dict(), base_ckpt)
    base_model.eval()

    vocoder = vocoder.cuda().eval()
    mms_proc = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="btt")
    mms_model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="btt", ignore_mismatched_sizes=True).cuda().eval()

    voc_lang_for = {
        "btt": voc_lang_map.get("swh", 0),
        "abi": voc_lang_map.get("swh", 0),
        "asm": voc_lang_map.get("ben", voc_lang_map.get("hin", 0)),
        "pap": voc_lang_map.get("spa", 0),
    }

    per_lang_summary: dict[str, Any] = {}
    for iso_idx, iso in enumerate(["btt", "abi", "asm", "pap"]):
        if iso not in held_enc:
            continue
        print(f"\n[v3-Arm1] === Luke-Only Adaptation for Unseen Language: {iso} ===", flush=True)
        vmap = held_enc[iso]["verses"]
        luke_rows = [v for v in vmap.values() if v["book"] == "LUK" and v["vref"] in enc_cache and len(v["bpe"]) >= 2]
        luke_prof = build_bpe_bigram_vec([v["bpe"] for v in luke_rows])
        nn_ranked = sorted(
            [(tr_k, round(cosine_counter(luke_prof, tr_p), 4)) for tr_k, tr_p in train_profiles.items()],
            key=lambda x: -x[1],
        )
        top3_nn = [x[0] for x in nn_ranked[:3]]
        nearest_lid = lang_to_id[top3_nn[0]]
        new_lid = len(lang_to_id) + iso_idx
        print(f"  [BPE-NN] {iso} top-5 neighbors among 87 languages: {nn_ranked[:5]}", flush=True)

        ft_model = copy.deepcopy(base_model).cuda()
        with torch.no_grad():
            ft_model.lang_emb.weight[new_lid].copy_(base_model.lang_emb.weight[nearest_lid])
        luke_samples = [{"vref": v["vref"], "bpe": v["bpe"], "lang_id": new_lid} for v in luke_rows]
        train_decoder(ft_model, luke_samples, enc_cache, epochs=args.luke_epochs, batch_size=24, lr=1.2e-4, label=f"Arm1-Luke-{iso}")
        ft_model.eval()
        torch.save(ft_model.state_dict(), args.out_dir / f"arm1_luke_{iso}.pt")

        # Calibrate frozen-87-lang-base contrastive leak on 40 Luke verses
        cal_leaks, cal_nlls = [], []
        for v in luke_rows[:40]:
            eh, em = enc_cache[v["vref"]]
            eh_g, em_g = eh.unsqueeze(0).cuda(), em.unsqueeze(0).cuda()
            toks = v["bpe"][:440].tolist()
            lp_ft = teacher_force_logprobs(ft_model, eh_g, em_g, toks, new_lid)
            best_b = np.full_like(lp_ft, -1e9)
            for nn_k in top3_nn:
                best_b = np.maximum(best_b, teacher_force_logprobs(base_model, eh_g, em_g, toks, lang_to_id[nn_k]))
            cal_leaks.extend((best_b - lp_ft).tolist())
            cal_nlls.extend((-lp_ft).tolist())
        leak_mu, leak_sd = float(np.mean(cal_leaks)), max(0.2, float(np.std(cal_leaks)))
        nll_mu, nll_sd = float(np.mean(cal_nlls)), max(0.2, float(np.std(cal_nlls)))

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
            gen_bpe, nlls, _ents = ft_model.generate(eh_g, em_g, new_lid, max_len=440, min_len=10, repetition_penalty=1.15)
            if len(gen_bpe) < 3:
                gen_bpe = [0, 1, 2]
                nlls = [5.0] * 3

            lp_ft = teacher_force_logprobs(ft_model, eh_g, em_g, gen_bpe, new_lid)
            best_b = np.full_like(lp_ft, -1e9)
            best_lang = [top3_nn[0]] * len(gen_bpe)
            for nn_k in top3_nn:
                lp_b = teacher_force_logprobs(base_model, eh_g, em_g, gen_bpe, lang_to_id[nn_k])
                better = lp_b > best_b
                best_b = np.where(better, lp_b, best_b)
                for idx_u, is_b in enumerate(better):
                    if is_b:
                        best_lang[idx_u] = nn_k
            leak_delta = best_b - lp_ft
            z_u = 0.55 * ((leak_delta - leak_mu) / leak_sd) + 0.45 * (((-lp_ft) - nll_mu) / nll_sd)
            if len(z_u) >= 5:
                z_u = np.convolve(z_u, np.ones(5) / 5.0, mode="same")

            medoid_units = expand_bpe_to_medoids(gen_bpe, token_to_medoids)
            if len(medoid_units) < 4:
                medoid_units = [0, 1, 2, 3]
            u_t = torch.tensor([medoid_units], dtype=torch.long, device="cuda")
            spkr = torch.tensor([[7 + iso_idx * 5]], dtype=torch.long, device="cuda")
            vlid = torch.tensor([[voc_lang_for.get(iso, 0)]], dtype=torch.long, device="cuda")
            with torch.no_grad():
                wav_t, _ = vocoder(input_ids=u_t, speaker_id=spkr, lang_id=vlid)
            wav_np = wav_t[0].float().cpu().numpy()
            dur_s = len(wav_np) / 16000.0
            vslug = vr.replace(" ", "_").replace(":", "_")
            out_wav = wav_dir / f"{vslug}_arm1.wav"
            write_wav_pcm16(out_wav, wav_np, 16000)

            inp = mms_proc(wav_np, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                ids = mms_model(inp.input_values.cuda()).logits.argmax(dim=-1)
            mms_txt = mms_proc.batch_decode(ids)[0].strip()

            r1_row = r1_by_vref[vr]
            gt_audio_txt = r1_row.get("mms_gt_mimi_text", "")
            gold_txt = r1_row.get("gold_target_text", "")
            eng_txt = eng_text_by_vref[vr]
            unseen_src = sorted({w for w in tokenize_english_words(eng_txt) if w not in STOPWORDS and len(w) >= 3 and w not in luke_eng_vocab})
            spans = []
            i, n_u = 0, max(1, len(gen_bpe))
            while i < len(z_u):
                if z_u[i] >= 1.1:
                    j = i
                    while j < len(z_u) and z_u[j] >= 0.8:
                        j += 1
                    if j - i >= 2:
                        spans.append({
                            "start_frac": round(i / n_u, 4),
                            "end_frac": round(j / n_u, 4),
                            "start_s": round(i / n_u * dur_s, 3),
                            "end_s": round(j / n_u * dur_s, 3),
                            "peak_z": round(float(np.max(z_u[i:j])), 3),
                            "leaked_train_lang": Counter(best_lang[i:j]).most_common(1)[0][0],
                        })
                    i = j
                else:
                    i += 1

            verses_out.append({
                "vref": vr,
                "book": r1_row["book"],
                "wav": str(out_wav),
                "duration_s": round(dur_s, 3),
                "n_bpe": len(gen_bpe),
                "n_medoids": len(medoid_units),
                "mms_text": mms_txt,
                "chrf_vs_gold": round(chrf(gold_txt, mms_txt), 2) if gold_txt else 0.0,
                "chrf_vs_gt_audio": round(chrf(gt_audio_txt, mms_txt), 2) if gt_audio_txt else 0.0,
                "cer_vs_gt_audio": round(cer(gt_audio_txt, mms_txt), 4) if gt_audio_txt else 1.0,
                "run1_chrf": r1_row.get("gen_chrf"),
                "mean_nll": round(float(np.mean(nlls)), 4),
                "mean_leak_delta": round(float(np.mean(leak_delta)), 4),
                "max_oov_z": round(float(np.max(z_u)), 4),
                "has_unseen_oov": len(unseen_src) > 0,
                "flagged_spans": spans,
                "is_showcase": bool(r1_row.get("saved_gen_wav")),
            })

        gold_chrfs = [r["chrf_vs_gold"] for r in verses_out]
        gt_chrfs = [r["chrf_vs_gt_audio"] for r in verses_out]
        r1_chrfs = [float(r["run1_chrf"]) for r in verses_out if r.get("run1_chrf") is not None]
        g_m, g_lo, g_hi = bootstrap_ci(gold_chrfs)
        a_m, a_lo, a_hi = bootstrap_ci(gt_chrfs)
        r1_m, _, _ = bootstrap_ci(r1_chrfs)
        y_oov = [1 if r["has_unseen_oov"] else 0 for r in verses_out]
        auroc_oov_leak = roc_auc_score(y_oov, [r["mean_leak_delta"] for r in verses_out]) if len(set(y_oov)) == 2 else 0.5
        auroc_oov_z = roc_auc_score(y_oov, [r["max_oov_z"] for r in verses_out]) if len(set(y_oov)) == 2 else 0.5
        q25 = float(np.percentile(gold_chrfs, 25))
        y_poor = [1 if c <= q25 else 0 for c in gold_chrfs]
        auroc_err = roc_auc_score(y_poor, [r["mean_nll"] for r in verses_out]) if len(set(y_poor)) == 2 else 0.5

        per_lang_summary[iso] = {
            "n_verses": len(verses_out),
            "chrf_vs_gold": {"mean": round(g_m, 2), "ci_low": round(g_lo, 2), "ci_high": round(g_hi, 2)},
            "chrf_vs_gt_audio": {"mean": round(a_m, 2), "ci_low": round(a_lo, 2), "ci_high": round(a_hi, 2)},
            "run1_mimi_chrf": round(r1_m, 2),
            "delta_vs_run1": round(g_m - r1_m, 2),
            "mean_cer": round(float(np.mean([r["cer_vs_gt_audio"] for r in verses_out])), 4),
            "oov_auroc_leak": round(float(auroc_oov_leak), 4),
            "oov_auroc_max_z": round(float(auroc_oov_z), 4),
            "err_auroc_nll": round(float(auroc_err), 4),
            "discovered_neighbors_87lang": nn_ranked[:5],
        }
        (args.out_dir / f"arm1_eval_{iso}.json").write_text(
            json.dumps({"summary": per_lang_summary[iso], "verses": verses_out}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(f"  [Arm1 {iso}] {json.dumps(per_lang_summary[iso], indent=2)}", flush=True)
        del ft_model
        torch.cuda.empty_cache()

    out_summary = {
        "arm": "v3_arm1_nllb_speech_bpe_87lang",
        "train_languages": len(lang_to_id),
        "train_pairs": len(train_samples),
        "vocab_size": vocab_size,
        "per_language": per_lang_summary,
    }
    (args.out_dir.parent / "arm1_nllb_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\n[v3-Arm1] COMPLETE -> {args.out_dir.parent / 'arm1_nllb_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
