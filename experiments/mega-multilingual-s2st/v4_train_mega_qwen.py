"""Mega-S2ST v4: All-5-Sources Qwen3-4B bf16 LoRA + Dedicated Speech-BPE Head (vocab=4,096).

Trains on ALL FIVE unified Audio Bible corpora simultaneously on Google Colab L4/A100:
  1. Bible Brain (79 studio languages)
  2. LangQuest CC0 (8 oral community languages)
  3. Snow Mountain CC BY-SA 4.0 (13 Indian studio languages; `dgo` Dogri strictly held out)
  4. BibleTTS OpenSLR 129 CC BY-SA 4.0 (5 African 48 kHz studio languages; `hau` Hausa strictly held out)
  5. Jesus Film Project `1_jf-0-0` (80+ diverse frame-locked languages, incl. unwritten oral languages)

Key v4 innovations over v3 (87 languages):
  - Domain-conditioned prompting (`studio` | `oral` | `film`) so Jesus Film's typological
    diversity transfers into clean studio Scripture translation without drama-prosody bleed.
  - Balanced multi-source sampling across ~185+ languages (~200k+ parallel pairs).
  - Exact apples-to-apples evaluation against v3 on `btt`, `abi`, `asm`, `pap`, PLUS
    brand-new zero-leakage holdouts on `dgo` (Snow Mountain India, Davar TLF overlap!)
    and `hau` (BibleTTS 48 kHz studio Africa!).
"""

from __future__ import annotations

import argparse
import json
import math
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
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score
from torch import nn
from transformers import (
    AutoModelForCausalLM,
    AutoProcessor,
    AutoTokenizer,
    SeamlessM4Tv2ForTextToSpeech,
    Wav2Vec2ForCTC,
)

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

V3_BASELINE_GOLD = {"btt": 21.50, "abi": 16.75, "asm": 18.31, "pap": 17.49}
V3_BASELINE_GT_AUDIO = {"btt": 23.99, "abi": 18.38, "asm": 19.31, "pap": 20.37}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def bootstrap_ci(vals: list[float]) -> tuple[float, float, float]:
    if not vals:
        return 0.0, 0.0, 0.0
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


def source_to_domain(source: str) -> str:
    s = (source or "").lower()
    if "jesusfilm" in s:
        return "film"
    if "langquest" in s:
        return "oral"
    return "studio"


def format_prompt(lang_key: str, eng_text: str, domain: str = "studio") -> str:
    return f"Translate English Scripture to [{lang_key}] ({domain}) speech units.\nEnglish: {eng_text.strip()}\nSpeech:"


class QwenSpeechBPEModel(nn.Module):
    """Wraps Qwen3-4B (LoRA) with a compact dedicated Speech-BPE embedding & output head."""

    def __init__(self, qwen_peft: Any, vocab_size: int) -> None:
        super().__init__()
        self.qwen = qwen_peft
        self.hidden_size = int(qwen_peft.config.hidden_size)
        self.vocab_size = vocab_size
        self.bos_id = vocab_size
        self.eos_id = vocab_size + 1
        self.pad_id = vocab_size + 2
        self.total_speech = vocab_size + 3

        self.speech_emb = nn.Embedding(self.total_speech, self.hidden_size, padding_idx=self.pad_id, dtype=torch.bfloat16)
        self.speech_head = nn.Linear(self.hidden_size, self.total_speech, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.speech_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.speech_emb.weight[self.pad_id].zero_()
        nn.init.normal_(self.speech_head.weight, mean=0.0, std=0.02)

    def _get_text_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.qwen.get_input_embeddings()(input_ids)

    def forward_batch(
        self,
        prompt_ids_list: list[list[int]],
        speech_ids_list: list[list[int]],
    ) -> torch.Tensor:
        dev = next(self.speech_emb.parameters()).device
        B = len(prompt_ids_list)
        seqs_emb: list[torch.Tensor] = []
        seqs_lbl: list[torch.Tensor] = []
        max_l = 0
        for p_ids, s_ids in zip(prompt_ids_list, speech_ids_list, strict=True):
            p_t = torch.tensor(p_ids, dtype=torch.long, device=dev)
            s_in = torch.tensor([self.bos_id] + s_ids, dtype=torch.long, device=dev)
            s_tgt = torch.tensor(s_ids + [self.eos_id], dtype=torch.long, device=dev)
            emb = torch.cat([self._get_text_embed(p_t), self.speech_emb(s_in)], dim=0)
            lbl = torch.cat([torch.full((len(p_ids),), -100, dtype=torch.long, device=dev), s_tgt], dim=0)
            seqs_emb.append(emb)
            seqs_lbl.append(lbl)
            max_l = max(max_l, emb.shape[0])

        inp_embeds = torch.zeros((B, max_l, self.hidden_size), dtype=torch.bfloat16, device=dev)
        att_mask = torch.zeros((B, max_l), dtype=torch.long, device=dev)
        labels = torch.full((B, max_l), -100, dtype=torch.long, device=dev)
        for i, (e, lb) in enumerate(zip(seqs_emb, seqs_lbl, strict=True)):
            L = e.shape[0]
            inp_embeds[i, :L] = e
            att_mask[i, :L] = 1
            labels[i, :L] = lb

        base_core = self.qwen.base_model.model.model
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = base_core(inputs_embeds=inp_embeds, attention_mask=att_mask, use_cache=False).last_hidden_state
            logits = self.speech_head(h)
            loss = F.cross_entropy(logits.reshape(-1, self.total_speech), labels.reshape(-1), ignore_index=-100)
        return loss

    @torch.no_grad()
    def teacher_force_logprobs(self, prompt_ids: list[int], speech_ids: list[int]) -> tuple[np.ndarray, np.ndarray]:
        if not speech_ids:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
        dev = next(self.speech_emb.parameters()).device
        p_t = torch.tensor(prompt_ids, dtype=torch.long, device=dev)
        s_in = torch.tensor([self.bos_id] + speech_ids[:-1], dtype=torch.long, device=dev)
        s_tgt = torch.tensor(speech_ids, dtype=torch.long, device=dev)
        emb = torch.cat([self._get_text_embed(p_t), self.speech_emb(s_in)], dim=0).unsqueeze(0)
        base_core = self.qwen.base_model.model.model
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = base_core(inputs_embeds=emb, use_cache=False).last_hidden_state[0, len(prompt_ids) :]
            logits = self.speech_head(h).float()
        logp = F.log_softmax(logits, dim=-1)
        probs = logp.exp()
        ent = -(probs * logp).sum(dim=-1)
        tok_lp = logp.gather(1, s_tgt.unsqueeze(1)).squeeze(1)
        return tok_lp.cpu().numpy(), ent.cpu().numpy()

    @torch.no_grad()
    def generate_speech(
        self,
        prompt_ids: list[int],
        *,
        max_len: int = 380,
        min_len: int = 10,
        repetition_penalty: float = 1.15,
    ) -> tuple[list[int], list[float], list[float]]:
        dev = next(self.speech_emb.parameters()).device
        p_t = torch.tensor(prompt_ids, dtype=torch.long, device=dev)
        bos_t = torch.tensor([self.bos_id], dtype=torch.long, device=dev)
        init_emb = torch.cat([self._get_text_embed(p_t), self.speech_emb(bos_t)], dim=0).unsqueeze(0)
        base_core = self.qwen.base_model.model.model

        out_ids: list[int] = []
        nlls: list[float] = []
        ents: list[float] = []
        past_kv = None
        cur_emb = init_emb

        for step in range(max_len):
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                res = base_core(inputs_embeds=cur_emb, past_key_values=past_kv, use_cache=True)
                past_kv = res.past_key_values
                logits = self.speech_head(res.last_hidden_state[0, -1]).float()
            logits[self.bos_id] = -1e9
            logits[self.pad_id] = -1e9
            if step < min_len:
                logits[self.eos_id] = -1e9
            for tok in set(out_ids[-16:]):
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
            out_ids.append(nxt)
            nlls.append(float(-logp[nxt].item()))
            ents.append(ent)
            cur_emb = self.speech_emb(torch.tensor([[nxt]], dtype=torch.long, device=dev))
        return out_ids, nlls, ents


def train_qwen_speech(
    wrapper: QwenSpeechBPEModel,
    examples: list[tuple[list[int], list[int]]],
    *,
    lr: float,
    batch_size: int,
    grad_accum: int,
    max_steps: int,
    label: str,
    save_every: int = 0,
    save_fn: Any = None,
) -> None:
    wrapper.train()
    params = [p for p in wrapper.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    idx_order = list(range(len(examples)))
    random.shuffle(idx_order)
    ptr = 0
    step = 0
    losses: list[float] = []
    t0 = time.time()
    opt.zero_grad(set_to_none=True)

    while step < max_steps:
        step_loss = 0.0
        for _ in range(grad_accum):
            if ptr + batch_size > len(idx_order):
                random.shuffle(idx_order)
                ptr = 0
            b_idx = idx_order[ptr : ptr + batch_size]
            ptr += batch_size
            p_batch = [examples[i][0] for i in b_idx]
            s_batch = [examples[i][1] for i in b_idx]
            loss = wrapper.forward_batch(p_batch, s_batch) / grad_accum
            if torch.isfinite(loss):
                loss.backward()
                step_loss += float(loss.item())
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        warm = max(1, int(0.05 * max_steps))
        scale = (step + 1) / warm if step < warm else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * (step - warm) / max(1, max_steps - warm)))
        for pg in opt.param_groups:
            pg["lr"] = lr * scale
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        losses.append(step_loss)
        if step == 1 or step % 25 == 0 or step == max_steps:
            print(f"  [{label}] step {step}/{max_steps} loss={float(np.mean(losses[-25:])):.4f} ({time.time()-t0:.1f}s)", flush=True)
        if save_every > 0 and save_fn is not None and step % save_every == 0 and step < max_steps:
            save_fn(step)
    wrapper.eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("/content/v4_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/v4_out"))
    ap.add_argument("--qwen-model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--base-steps", type=int, default=1400)
    ap.add_argument("--luke-steps", type=int, default=180)
    ap.add_argument("--max-per-lang", type=int, default=450)
    ap.add_argument("--n-eval-verses", type=int, default=40)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_meta = json.loads((args.work_dir / "speech_bpe_4096.json").read_text(encoding="utf-8"))
    vocab_size = int(tok_meta["vocab_size"])
    token_to_medoids: list[list[int]] = tok_meta["token_to_medoids"]

    eng_map = json.loads((args.work_dir / "eng_ENGESVN1DA.json").read_text(encoding="utf-8"))
    eng_text_by_vref = {vr: row["text"] for vr, row in eng_map.items() if row.get("text")}
    luke_eng_vocab = {
        w
        for vr, txt in eng_text_by_vref.items()
        if vr.startswith("LUK ")
        for w in tokenize_english_words(txt)
        if w not in STOPWORDS and len(w) >= 3
    }

    tokenizer = AutoTokenizer.from_pretrained(args.qwen_model)
    train_enc = torch.load(str(args.work_dir / "mega_v4_train_bpe.pt"), map_location="cpu", weights_only=False)
    held_enc = torch.load(str(args.work_dir / "mega_v4_heldout_bpe.pt"), map_location="cpu", weights_only=False)

    # Prepare multi-source balanced training pairs across ALL 5 SOURCES
    train_examples: list[tuple[list[int], list[int]]] = []
    train_profiles: dict[str, Counter[Any]] = {}
    by_source_pairs: Counter[str] = Counter()
    by_source_langs: Counter[str] = Counter()

    for lang_key in sorted(train_enc.keys()):
        blob = train_enc[lang_key]
        src = str(blob.get("source", "bible-brain"))
        domain = source_to_domain(src)
        vmap = blob["verses"]
        paired: list[tuple[str, np.ndarray]] = []
        for vr, v in vmap.items():
            bpe = v.get("bpe")
            if bpe is None or len(bpe) < 2:
                continue
            eng_txt = v.get("eng_text") or eng_text_by_vref.get(vr)
            if not eng_txt:
                continue
            paired.append((eng_txt, bpe))
        if not paired:
            continue
        by_source_langs[src] += 1
        train_profiles[lang_key] = build_bpe_bigram_vec([b for _, b in paired[:600]])
        random.shuffle(paired)
        for eng_txt, bpe in paired[: args.max_per_lang]:
            p_ids = tokenizer.encode(format_prompt(lang_key, eng_txt, domain=domain), add_special_tokens=True)
            train_examples.append((p_ids, bpe[:400].tolist()))
            by_source_pairs[src] += 1

    random.shuffle(train_examples)
    print(f"[v4-Mega] Prepared {len(train_examples):,} pairs across {len(train_profiles)} languages!", flush=True)
    print(f"  Languages by source: {dict(by_source_langs)}", flush=True)
    print(f"  Pairs by source:     {dict(by_source_pairs)}", flush=True)

    # Load Qwen3-4B bf16 + LoRA (r=24 for expanded 200-lang capacity) + Speech-BPE head
    t0 = time.time()
    base_lm = AutoModelForCausalLM.from_pretrained(args.qwen_model, torch_dtype=torch.bfloat16, device_map={"": 0})
    base_lm.config.use_cache = False
    base_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(
        r=24,
        lora_alpha=48,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_lm = get_peft_model(base_lm, lora_cfg, adapter_name="mega_v4_base")
    wrapper = QwenSpeechBPEModel(peft_lm, vocab_size=vocab_size).cuda()
    print(f"[v4-Mega] Loaded {args.qwen_model} bf16 + LoRA(r=24) + Speech-BPE({vocab_size}) in {time.time()-t0:.1f}s.", flush=True)

    base_dir = args.out_dir / "mega_v4_base"
    if (base_dir / "speech_head.pt").is_file() and (base_dir / "adapter_config.json").is_file():
        print(f"[v4-Mega] Loading cached base from {base_dir}", flush=True)
        peft_lm.load_adapter(str(base_dir), adapter_name="mega_v4_base")
        sh = torch.load(str(base_dir / "speech_head.pt"), weights_only=True)
        wrapper.speech_emb.load_state_dict(sh["emb"])
        wrapper.speech_head.load_state_dict(sh["head"])
    else:
        def _save_base(step_num: int) -> None:
            ckpt_d = args.out_dir / f"mega_v4_base_step{step_num}"
            ckpt_d.mkdir(parents=True, exist_ok=True)
            peft_lm.save_pretrained(str(ckpt_d), selected_adapters=["mega_v4_base"])
            torch.save({"emb": wrapper.speech_emb.state_dict(), "head": wrapper.speech_head.state_dict()}, ckpt_d / "speech_head.pt")
            print(f"  [v4-MegaBase] checkpoint saved -> {ckpt_d}", flush=True)

        print(f"[v4-Mega] Pretraining 5-source Mega-S2ST v4 ({args.base_steps} steps, eff_bs=32)...", flush=True)
        train_qwen_speech(
            wrapper,
            train_examples,
            lr=3.0e-4,
            batch_size=8,
            grad_accum=4,
            max_steps=args.base_steps,
            label="v4-MegaBase",
            save_every=200,
            save_fn=_save_base,
        )
        base_dir.mkdir(parents=True, exist_ok=True)
        peft_lm.save_pretrained(str(base_dir), selected_adapters=["mega_v4_base"])
        torch.save({"emb": wrapper.speech_emb.state_dict(), "head": wrapper.speech_head.state_dict()}, base_dir / "speech_head.pt")

    base_lora_sd = {k: v.detach().cpu().clone() for k, v in peft_lm.state_dict().items() if "mega_v4_base" in k}
    base_emb_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_emb.state_dict().items()}
    base_head_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_head.state_dict().items()}

    # Load Meta SeamlessM4T-v2 studio CodeHiFiGAN vocoder on CPU
    print("[v4-Mega] Loading Meta SeamlessM4T-v2 CodeHiFiGAN vocoder...", flush=True)
    sm4t = SeamlessM4Tv2ForTextToSpeech.from_pretrained("facebook/seamless-m4t-v2-large")
    vocoder = sm4t.vocoder.eval()
    voc_lang_map = sm4t.generation_config.vocoder_lang_code_to_id
    del sm4t
    voc_lang_for = {
        "btt": voc_lang_map.get("swh", 0),
        "abi": voc_lang_map.get("swh", 0),
        "asm": voc_lang_map.get("ben", voc_lang_map.get("hin", 0)),
        "pap": voc_lang_map.get("spa", 0),
        "dgo": voc_lang_map.get("hin", 0),
        "hau": voc_lang_map.get("swh", 0),
    }

    eval_isos = [iso for iso in ["btt", "abi", "asm", "pap", "dgo", "hau"] if iso in held_enc]
    wav_root = args.out_dir / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)

    for iso in eval_isos:
        if (args.out_dir / f"v4_eval_{iso}.json").is_file():
            print(f"[v4-Mega] Skipping cached {iso} (already synthesized)", flush=True)
            continue
        print(f"\n[v4-Mega] === 1-Book Luke Adaptation & Blind Holdout for [{iso}] ===", flush=True)
        vmap = held_enc[iso]["verses"]
        luke_rows = [v for v in vmap.values() if v["book"] == "LUK" and v["vref"] in eng_text_by_vref and len(v["bpe"]) >= 2]
        # Held-out unseen books (ACT / MRK / ROM) — strictly zero Luke overlap!
        test_rows = [v for v in vmap.values() if v["book"] != "LUK" and v["vref"] in eng_text_by_vref and len(v["bpe"]) >= 4]
        test_rows.sort(key=lambda r: r["vref"])
        if len(test_rows) > args.n_eval_verses:
            step = len(test_rows) / args.n_eval_verses
            test_rows = [test_rows[int(i * step)] for i in range(args.n_eval_verses)]

        luke_prof = build_bpe_bigram_vec([v["bpe"] for v in luke_rows])
        nn_ranked = sorted(
            [(tr_k, round(cosine_counter(luke_prof, tr_p), 4)) for tr_k, tr_p in train_profiles.items()],
            key=lambda x: -x[1],
        )
        top3_nn = [x[0] for x in nn_ranked[:3]]
        print(f"  [BPE-NN] {iso} top-5 acoustic neighbors across {len(train_profiles)} languages: {nn_ranked[:5]}", flush=True)

        target_adapter = f"luke_{iso}"
        peft_lm.add_adapter(target_adapter, lora_cfg)
        peft_lm.set_adapter(target_adapter)
        with torch.no_grad():
            cur_sd = dict(peft_lm.named_parameters())
            for k, v in base_lora_sd.items():
                tk = k.replace("mega_v4_base", target_adapter)
                if tk in cur_sd:
                    cur_sd[tk].copy_(v.to(cur_sd[tk].device, dtype=cur_sd[tk].dtype))
            wrapper.speech_emb.load_state_dict({k: v.cuda() for k, v in base_emb_sd.items()})
            wrapper.speech_head.load_state_dict({k: v.cuda() for k, v in base_head_sd.items()})
        for name, param in peft_lm.named_parameters():
            param.requires_grad = target_adapter in name
        for param in list(wrapper.speech_emb.parameters()) + list(wrapper.speech_head.parameters()):
            param.requires_grad = True

        luke_examples = [
            (tokenizer.encode(format_prompt(iso, eng_text_by_vref[v["vref"]], domain="studio"), add_special_tokens=True), v["bpe"][:400].tolist())
            for v in luke_rows
        ]
        peft_lm.config.use_cache = False
        train_qwen_speech(wrapper, luke_examples, lr=1.8e-4, batch_size=8, grad_accum=4, max_steps=args.luke_steps, label=f"v4-Luke-{iso}")
        wrapper.eval()

        luke_emb_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_emb.state_dict().items()}
        luke_head_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_head.state_dict().items()}
        luke_dir = args.out_dir / f"luke_{iso}"
        luke_dir.mkdir(parents=True, exist_ok=True)
        peft_lm.save_pretrained(str(luke_dir), selected_adapters=[target_adapter])
        torch.save({"emb": luke_emb_sd, "head": luke_head_sd}, luke_dir / "speech_head.pt")

        # Synthesize predicted & GT-unit-reconstructed WAVs for fair GT-audio comparison
        vocoder = vocoder.cuda()
        lid_t = torch.tensor([[voc_lang_for.get(iso, 0)]], dtype=torch.long, device="cuda")
        spk_t = torch.tensor([[0]], dtype=torch.long, device="cuda")
        lang_wav_dir = wav_root / iso
        lang_wav_dir.mkdir(parents=True, exist_ok=True)

        verses_out: list[dict[str, Any]] = []
        for idx, row in enumerate(test_rows):
            vr = row["vref"]
            eng_txt = eng_text_by_vref[vr]
            p_ids = tokenizer.encode(format_prompt(iso, eng_txt, domain="studio"), add_special_tokens=True)
            pred_bpe, nlls, _ents = wrapper.generate_speech(p_ids, max_len=360, min_len=8)

            # Contrastive OOV leak score vs top-3 base neighbors
            peft_lm.set_adapter("mega_v4_base")
            wrapper.speech_emb.load_state_dict({k: v.cuda() for k, v in base_emb_sd.items()})
            wrapper.speech_head.load_state_dict({k: v.cuda() for k, v in base_head_sd.items()})
            best_b = np.full(len(pred_bpe), -1e9, dtype=np.float32)
            for nn_k in top3_nn:
                nn_src = str(train_enc[nn_k].get("source", "bible-brain"))
                nn_p = tokenizer.encode(format_prompt(nn_k, eng_txt, domain=source_to_domain(nn_src)), add_special_tokens=True)
                lp_nn, _ = wrapper.teacher_force_logprobs(nn_p, pred_bpe)
                best_b = np.maximum(best_b, lp_nn)
            # Restore Luke adapter
            peft_lm.set_adapter(target_adapter)
            wrapper.speech_emb.load_state_dict({k: v.cuda() for k, v in luke_emb_sd.items()})
            wrapper.speech_head.load_state_dict({k: v.cuda() for k, v in luke_head_sd.items()})

            lp_luke = -np.asarray(nlls, dtype=np.float32)
            leak_delta = best_b - lp_luke

            pred_medoids = expand_bpe_to_medoids(pred_bpe, token_to_medoids)
            gt_medoids = expand_bpe_to_medoids(row["bpe"].tolist(), token_to_medoids)
            safe_vr = vr.replace(" ", "_").replace(":", "_")
            pred_wav_p = lang_wav_dir / f"{safe_vr}_pred.wav"
            gt_wav_p = lang_wav_dir / f"{safe_vr}_gt_recon.wav"
            with torch.no_grad():
                u_pred = torch.tensor([pred_medoids[:1200]], dtype=torch.long, device="cuda")
                w_pred = vocoder(u_pred, spk_t, lid_t)[0].squeeze().float().cpu().numpy()
                write_wav_pcm16(pred_wav_p, w_pred, 16000)

                u_gt = torch.tensor([gt_medoids[:1200]], dtype=torch.long, device="cuda")
                w_gt = vocoder(u_gt, spk_t, lid_t)[0].squeeze().float().cpu().numpy()
                write_wav_pcm16(gt_wav_p, w_gt, 16000)

            eng_words = [w for w in tokenize_english_words(eng_txt) if w not in STOPWORDS and len(w) >= 3]
            unseen_oov = [w for w in eng_words if w not in luke_eng_vocab]
            verses_out.append(
                {
                    "vref": vr,
                    "book": row["book"],
                    "eng_text": eng_txt,
                    "gold_text": row.get("text", ""),
                    "pred_wav": str(pred_wav_p),
                    "gt_recon_wav": str(gt_wav_p),
                    "n_pred_bpe": len(pred_bpe),
                    "mean_nll": round(float(np.mean(nlls)) if nlls else 0.0, 4),
                    "mean_leak_delta": round(float(np.mean(leak_delta)) if len(leak_delta) else 0.0, 4),
                    "has_unseen_oov": bool(unseen_oov),
                    "unseen_oov_words": unseen_oov[:6],
                }
            )
            if (idx + 1) % 10 == 0 or (idx + 1) == len(test_rows):
                print(f"  [{iso}] synthesized {idx+1}/{len(test_rows)} unseen verses", flush=True)

        vocoder = vocoder.cpu()
        (args.out_dir / f"v4_eval_{iso}.json").write_text(
            json.dumps({"discovered_neighbors": nn_ranked[:8], "verses": verses_out}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        peft_lm.set_adapter("mega_v4_base")
        peft_lm.delete_adapter(target_adapter)
        torch.cuda.empty_cache()

    del wrapper, peft_lm, base_lm, vocoder
    torch.cuda.empty_cache()

    # Score ALL 6 held-out languages blindly with MMS-1B-all CTC ASR!
    print("\n[v4-Mega] Scoring all held-out languages with MMS-1B-all CTC...", flush=True)
    mms_lang_map = {"btt": "btt", "abi": "abi", "asm": "asm", "pap": "pap", "dgo": "hin", "hau": "hau"}
    mms_proc = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="btt")
    mms_model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="btt", ignore_mismatched_sizes=True).cuda().eval()

    def _decode_wav(p: str) -> str:
        with wave.open(p, "rb") as wf:
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
        inp = mms_proc(raw, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            ids = mms_model(inp.input_values.cuda()).logits.argmax(dim=-1)
        return mms_proc.batch_decode(ids)[0].strip()

    per_lang_summary: dict[str, Any] = {}
    for iso in eval_isos:
        ep = args.out_dir / f"v4_eval_{iso}.json"
        blob = json.loads(ep.read_text(encoding="utf-8"))
        verses_out = blob["verses"]
        mms_iso = mms_lang_map[iso]
        mms_proc.tokenizer.set_target_lang(mms_iso)
        mms_model.load_adapter(mms_iso)

        for r in verses_out:
            pred_txt = _decode_wav(r["pred_wav"])
            gt_txt = _decode_wav(r["gt_recon_wav"])
            r["mms_pred_text"] = pred_txt
            r["mms_gt_recon_text"] = gt_txt
            r["chrf_vs_gt_audio"] = round(chrf(gt_txt, pred_txt), 2) if gt_txt else 0.0
            r["cer_vs_gt_audio"] = round(cer(gt_txt, pred_txt), 4) if gt_txt else 1.0
            r["chrf_vs_gold"] = round(chrf(r["gold_text"], pred_txt), 2) if r.get("gold_text") else None

        gt_chrfs = [r["chrf_vs_gt_audio"] for r in verses_out]
        a_m, a_lo, a_hi = bootstrap_ci(gt_chrfs)
        gold_chrfs = [r["chrf_vs_gold"] for r in verses_out if r["chrf_vs_gold"] is not None]
        g_m = round(float(np.mean(gold_chrfs)), 2) if gold_chrfs else None

        y_oov = [1 if r["has_unseen_oov"] else 0 for r in verses_out]
        auroc_oov = roc_auc_score(y_oov, [r["mean_leak_delta"] for r in verses_out]) if len(set(y_oov)) == 2 else 0.5
        q25 = float(np.percentile(gt_chrfs, 25))
        y_poor = [1 if c <= q25 else 0 for c in gt_chrfs]
        auroc_err = roc_auc_score(y_poor, [r["mean_nll"] for r in verses_out]) if len(set(y_poor)) == 2 else 0.5

        v3_ref = V3_BASELINE_GT_AUDIO.get(iso)
        per_lang_summary[iso] = {
            "n_verses": len(verses_out),
            "mms_adapter": mms_iso,
            "chrf_vs_gt_audio": {"mean": round(a_m, 2), "ci_low": round(a_lo, 2), "ci_high": round(a_hi, 2)},
            "v3_87lang_chrf_vs_gt_audio": v3_ref,
            "delta_vs_v3": round(a_m - v3_ref, 2) if v3_ref is not None else None,
            "chrf_vs_gold_text": g_m,
            "mean_cer_vs_gt_audio": round(float(np.mean([r["cer_vs_gt_audio"] for r in verses_out])), 4),
            "oov_auroc_leak": round(float(auroc_oov), 4),
            "err_auroc_nll": round(float(auroc_err), 4),
            "discovered_neighbors_top5": blob["discovered_neighbors"][:5],
        }
        blob["summary"] = per_lang_summary[iso]
        ep.write_text(json.dumps(blob, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [v4 {iso}] {json.dumps(per_lang_summary[iso], indent=2)}", flush=True)

    final_summary = {
        "model": f"mega_v4_{args.qwen_model}_lora24_speech_bpe_4096",
        "train_languages_total": len(train_profiles),
        "train_languages_by_source": dict(by_source_langs),
        "train_pairs_total": len(train_examples),
        "train_pairs_by_source": dict(by_source_pairs),
        "base_steps": args.base_steps,
        "luke_steps": args.luke_steps,
        "per_language": per_lang_summary,
    }
    (args.out_dir / "mega_v4_summary.json").write_text(json.dumps(final_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== [v4-Mega COMPLETE] ===", flush=True)
    print(json.dumps(final_summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
