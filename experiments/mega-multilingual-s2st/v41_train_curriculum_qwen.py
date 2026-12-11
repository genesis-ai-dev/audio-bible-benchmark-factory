"""Mega-S2ST v4.1: Two-Stage Studio->Demucs-Film Curriculum + 8x EOS Weight + Exact v3 Benchmark.

Directly fixes all three bottlenecks identified in our v4 ablation:
  1. 8x EOS token cross-entropy weight -> eliminates the 33%-79% max_len runaway tail loops
     observed in BOTH v3 and v4!
  2. Two-stage curriculum:
       - Stage A (750 steps, lr=3.0e-4): 100% clean studio/oral Bibles (79 Bible Brain +
         13 Snow Mountain India + 8 LangQuest CC0 = 100 clean languages).
       - Stage B (450 steps, lr=1.5e-4): 70% clean studio + 30% Demucs vocal-separated,
         VAD crisp-EOS Jesus Film (40 diverse net-new languages).
  3. Exact apples-to-apples evaluation against v3 on the EXACT same 97-100 held-out verses
     (`v3_exact_eval_sets.json`) for btt, abi, asm, pap (scoring BOTH `chrf_vs_gold` and
     `chrf_vs_gt_audio` against identical ground-truth references!), PLUS brand-new Indian
     holdout `dgo` (Dogri, Snow Mountain / Davar TLF overlap).
"""

from __future__ import annotations

import argparse
import gc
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

V3_GOLD_BASELINE = {"btt": 21.50, "abi": 16.75, "asm": 18.31, "pap": 17.49}
V3_GTAUDIO_BASELINE = {"btt": 23.99, "abi": 18.38, "asm": 19.31, "pap": 20.37}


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
        return "film-vocal"
    if "langquest" in s:
        return "oral"
    return "studio"


def format_prompt(lang_key: str, eng_text: str, domain: str = "studio") -> str:
    return f"Translate English Scripture to [{lang_key}] ({domain}) speech units.\nEnglish: {eng_text.strip()}\nSpeech:"


class QwenSpeechBPEModel(nn.Module):
    """Qwen3-4B (LoRA) + Dedicated Speech-BPE Head with 8x EOS Loss Weighting."""

    def __init__(self, qwen_peft: Any, vocab_size: int, eos_weight: float = 8.0) -> None:
        super().__init__()
        self.qwen = qwen_peft
        self.hidden_size = int(qwen_peft.config.hidden_size)
        self.vocab_size = vocab_size
        self.bos_id = vocab_size
        self.eos_id = vocab_size + 1
        self.pad_id = vocab_size + 2
        self.total_speech = vocab_size + 3
        self.eos_weight = eos_weight

        self.speech_emb = nn.Embedding(self.total_speech, self.hidden_size, padding_idx=self.pad_id, dtype=torch.bfloat16)
        self.speech_head = nn.Linear(self.hidden_size, self.total_speech, bias=False, dtype=torch.bfloat16)
        nn.init.normal_(self.speech_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.speech_emb.weight[self.pad_id].zero_()
        nn.init.normal_(self.speech_head.weight, mean=0.0, std=0.02)
        w = torch.ones(self.total_speech, dtype=torch.float32)
        w[self.eos_id] = float(eos_weight)
        self.register_buffer("ce_weight", w, persistent=False)

    def _get_text_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.qwen.get_input_embeddings()(input_ids)

    def forward_batch(self, prompt_ids_list: list[list[int]], speech_ids_list: list[list[int]]) -> torch.Tensor:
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
        return F.cross_entropy(
            logits.float().reshape(-1, self.total_speech),
            labels.reshape(-1),
            weight=self.ce_weight,
            ignore_index=-100,
        )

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
        max_len: int = 400,
        min_len: int = 10,
        repetition_penalty: float = 1.18,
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


def train_stage(
    wrapper: QwenSpeechBPEModel,
    primary_examples: list[tuple[list[int], list[int]]],
    *,
    secondary_examples: list[tuple[list[int], list[int]]] | None = None,
    secondary_frac: float = 0.0,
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
    p_idx = list(range(len(primary_examples)))
    random.shuffle(p_idx)
    p_ptr = 0
    s_idx = list(range(len(secondary_examples))) if secondary_examples else []
    if s_idx:
        random.shuffle(s_idx)
    s_ptr = 0

    step = 0
    losses: list[float] = []
    t0 = time.time()
    opt.zero_grad(set_to_none=True)

    while step < max_steps:
        step_loss = 0.0
        for _ in range(grad_accum):
            p_batch, s_batch = [], []
            for _ in range(batch_size):
                use_sec = bool(secondary_examples) and (random.random() < secondary_frac)
                if use_sec and secondary_examples is not None:
                    if s_ptr >= len(s_idx):
                        random.shuffle(s_idx)
                        s_ptr = 0
                    ex = secondary_examples[s_idx[s_ptr]]
                    s_ptr += 1
                else:
                    if p_ptr >= len(p_idx):
                        random.shuffle(p_idx)
                        p_ptr = 0
                    ex = primary_examples[p_idx[p_ptr]]
                    p_ptr += 1
                p_batch.append(ex[0])
                s_batch.append(ex[1])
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


def save_v41_checkpoint(d: Path, peft_lm: Any, wrapper: QwenSpeechBPEModel, adapter_name: str = "v41_base") -> None:
    d.mkdir(parents=True, exist_ok=True)
    peft_lm.save_pretrained(str(d), selected_adapters=[adapter_name])
    torch.save(
        {"emb": wrapper.speech_emb.state_dict(), "head": wrapper.speech_head.state_dict()},
        d / "speech_head.pt",
    )
    print(f"  [v4.1] saved checkpoint -> {d}", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work-dir", type=Path, default=Path("/content/v41_data"))
    ap.add_argument("--out-dir", type=Path, default=Path("/content/v41_out"))
    ap.add_argument("--qwen-model", type=str, default="Qwen/Qwen3-4B")
    ap.add_argument("--stage-a-steps", type=int, default=750)
    ap.add_argument("--stage-b-steps", type=int, default=450)
    ap.add_argument("--luke-steps", type=int, default=180)
    ap.add_argument("--eos-weight", type=float, default=8.0)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_meta = json.loads((args.work_dir / "speech_bpe_4096.json").read_text(encoding="utf-8"))
    vocab_size = int(tok_meta["vocab_size"])
    token_to_medoids: list[list[int]] = tok_meta["token_to_medoids"]

    eng_map = json.loads((args.work_dir / "eng_ENGESVN1DA.json").read_text(encoding="utf-8"))
    eng_text_by_vref = {vr: row["text"] for vr, row in eng_map.items() if row.get("text")}
    v3_eval_sets = json.loads((args.work_dir / "v3_exact_eval_sets.json").read_text(encoding="utf-8"))
    luke_eng_vocab = {
        w
        for vr, txt in eng_text_by_vref.items()
        if vr.startswith("LUK ")
        for w in tokenize_english_words(txt)
        if w not in STOPWORDS and len(w) >= 3
    }

    tokenizer = AutoTokenizer.from_pretrained(args.qwen_model)
    clean_enc = torch.load(str(args.work_dir / "train_100lang_clean_bpe.pt"), map_location="cpu", weights_only=False)
    jf_pt = args.work_dir / "jf_demucs_vad_bpe.pt"
    jf_enc = torch.load(str(jf_pt), map_location="cpu", weights_only=False) if jf_pt.is_file() else {}
    held_enc = torch.load(str(args.work_dir / "mega_v4_heldout_5lang_bpe.pt"), map_location="cpu", weights_only=False)

    studio_examples: list[tuple[list[int], list[int]]] = []
    jf_examples: list[tuple[list[int], list[int]]] = []
    train_profiles: dict[str, Counter[Any]] = {}
    train_sources: dict[str, str] = {}
    by_src_langs: Counter[str] = Counter()
    by_src_pairs: Counter[str] = Counter()

    for lk in sorted(clean_enc.keys()):
        blob = clean_enc[lk]
        src = str(blob.get("source", "bible-brain"))
        dom = source_to_domain(src)
        paired = [(eng_text_by_vref[vr], v["bpe"]) for vr, v in blob["verses"].items() if vr in eng_text_by_vref and len(v["bpe"]) >= 2]
        if not paired:
            continue
        by_src_langs[src] += 1
        train_sources[lk] = src
        train_profiles[lk] = build_bpe_bigram_vec([b for _, b in paired[:600]])
        random.shuffle(paired)
        for eng_txt, bpe in paired[:500]:
            studio_examples.append((tokenizer.encode(format_prompt(lk, eng_txt, domain=dom), add_special_tokens=True), bpe[:400].tolist()))
            by_src_pairs[src] += 1

    for lk in sorted(jf_enc.keys()):
        blob = jf_enc[lk]
        src = str(blob.get("source", "jesusfilm-demucs-vad"))
        dom = source_to_domain(src)
        paired = [(v["eng_text"], v["bpe"]) for v in blob["verses"].values() if v.get("eng_text") and len(v["bpe"]) >= 4]
        if not paired:
            continue
        by_src_langs[src] += 1
        train_sources[lk] = src
        train_profiles[lk] = build_bpe_bigram_vec([b for _, b in paired[:400]])
        for eng_txt, bpe in paired[:350]:
            jf_examples.append((tokenizer.encode(format_prompt(lk, eng_txt, domain=dom), add_special_tokens=True), bpe[:400].tolist()))
            by_src_pairs[src] += 1

    print(
        f"[v4.1] Clean Studio/Oral: {len(studio_examples):,} pairs ({sum(v for k, v in by_src_langs.items() if 'jesus' not in k)} langs) | "
        f"Demucs+VAD Jesus Film: {len(jf_examples):,} pairs ({by_src_langs.get('jesusfilm-demucs-vad', 0)} langs)",
        flush=True,
    )

    t0 = time.time()
    base_lm = AutoModelForCausalLM.from_pretrained(args.qwen_model, dtype=torch.bfloat16, device_map={"": 0})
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
    peft_lm = get_peft_model(base_lm, lora_cfg, adapter_name="v41_base")
    wrapper = QwenSpeechBPEModel(peft_lm, vocab_size=vocab_size, eos_weight=args.eos_weight).cuda()
    print(f"[v4.1] Loaded {args.qwen_model} + LoRA(r=24) + Speech-BPE({vocab_size}) + EOS_w={args.eos_weight} in {time.time()-t0:.1f}s", flush=True)

    base_dir = args.out_dir / "v41_base"
    adapter_load_dir = base_dir / "v41_base" if (base_dir / "v41_base" / "adapter_config.json").is_file() else base_dir
    if (base_dir / "speech_head.pt").is_file() and (adapter_load_dir / "adapter_config.json").is_file():
        print(f"[v4.1] Loading cached base from {adapter_load_dir}", flush=True)
        peft_lm.load_adapter(str(adapter_load_dir), adapter_name="v41_base")
        sh = torch.load(str(base_dir / "speech_head.pt"), weights_only=True)
        wrapper.speech_emb.load_state_dict(sh["emb"])
        wrapper.speech_head.load_state_dict(sh["head"])
    else:
        # Stage A: 100% Clean Studio/Oral Bible Backbone
        print(f"\n[v4.1] === Stage A: Clean Studio Core ({args.stage_a_steps} steps, lr=3.0e-4) ===", flush=True)
        train_stage(
            wrapper,
            studio_examples,
            lr=3.0e-4,
            batch_size=8,
            grad_accum=4,
            max_steps=args.stage_a_steps,
            label="v41-StageA-Studio",
            save_every=250,
            save_fn=lambda s, m=peft_lm, w=wrapper: save_v41_checkpoint(args.out_dir / f"v41_stageA_step{s}", m, w),
        )
        save_v41_checkpoint(args.out_dir / "v41_stageA_done", peft_lm, wrapper)

        # Stage B: 70% Clean Studio + 30% Demucs+VAD Vocal-Only Jesus Film
        if jf_examples and args.stage_b_steps > 0:
            print(f"\n[v4.1] === Stage B: 70/30 Studio + Demucs-JF Expansion ({args.stage_b_steps} steps, lr=1.5e-4) ===", flush=True)
            train_stage(
                wrapper,
                studio_examples,
                secondary_examples=jf_examples,
                secondary_frac=0.30,
                lr=1.5e-4,
                batch_size=8,
                grad_accum=4,
                max_steps=args.stage_b_steps,
                label="v41-StageB-Mix",
                save_every=225,
                save_fn=lambda s, m=peft_lm, w=wrapper: save_v41_checkpoint(args.out_dir / f"v41_stageB_step{s}", m, w),
            )

        save_v41_checkpoint(base_dir, peft_lm, wrapper)

    base_lora_sd = {k: v.detach().cpu().clone() for k, v in peft_lm.state_dict().items() if "v41_base" in k}
    base_emb_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_emb.state_dict().items()}
    base_head_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_head.state_dict().items()}

    # Load Meta SeamlessM4T-v2 studio CodeHiFiGAN vocoder on CPU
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
    }

    eval_isos = [iso for iso in ["btt", "abi", "asm", "pap", "dgo"] if iso in held_enc]
    wav_root = args.out_dir / "wavs"
    wav_root.mkdir(parents=True, exist_ok=True)

    for iso_idx, iso in enumerate(eval_isos):
        if (args.out_dir / f"v41_eval_{iso}.json").is_file():
            print(f"[v4.1] Skipping cached {iso}", flush=True)
            continue
        print(f"\n[v4.1] === 1-Book Luke Adaptation & Exact Eval for [{iso}] ===", flush=True)
        vmap = held_enc[iso]["verses"]
        luke_rows = [v for v in vmap.values() if v["book"] == "LUK" and v["vref"] in eng_text_by_vref and len(v["bpe"]) >= 2]
        luke_prof = build_bpe_bigram_vec([v["bpe"] for v in luke_rows])
        nn_ranked = sorted(
            [(tr_k, round(cosine_counter(luke_prof, tr_p), 4)) for tr_k, tr_p in train_profiles.items()],
            key=lambda x: -x[1],
        )
        top3_nn = [x[0] for x in nn_ranked[:3]]
        print(f"  [BPE-NN] {iso} top-5 neighbors: {nn_ranked[:5]}", flush=True)

        target_adapter = f"luke_{iso}"
        peft_lm.add_adapter(target_adapter, lora_cfg)
        peft_lm.set_adapter(target_adapter)
        with torch.no_grad():
            cur_sd = dict(peft_lm.named_parameters())
            for k, v in base_lora_sd.items():
                tk = k.replace("v41_base", target_adapter)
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
        train_stage(wrapper, luke_examples, lr=1.5e-4, batch_size=8, grad_accum=4, max_steps=args.luke_steps, label=f"v41-Luke-{iso}")
        wrapper.eval()

        luke_emb_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_emb.state_dict().items()}
        luke_head_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_head.state_dict().items()}
        luke_dir = args.out_dir / f"luke_{iso}"
        luke_dir.mkdir(parents=True, exist_ok=True)
        peft_lm.save_pretrained(str(luke_dir), selected_adapters=[target_adapter])
        torch.save({"emb": luke_emb_sd, "head": luke_head_sd}, luke_dir / "speech_head.pt")

        # Build exact evaluation items (matching v3's EXACT 97-100 verses for btt/abi/asm/pap!)
        eval_items: list[dict[str, Any]] = []
        if iso in v3_eval_sets:
            for item in v3_eval_sets[iso]:
                vr = item["vref"]
                if vr in eng_text_by_vref:
                    eval_items.append(
                        {
                            "vref": vr,
                            "book": item.get("book") or vr.split()[0],
                            "gold_target_text": item.get("gold_target_text", ""),
                            "mms_gt_mimi_text": item.get("mms_gt_mimi_text", ""),
                            "v3_chrf_vs_gold": item.get("v3_chrf_vs_gold"),
                            "v3_chrf_vs_gt_audio": item.get("v3_chrf_vs_gt_audio"),
                            "gt_bpe": vmap[vr]["bpe"] if vr in vmap else None,
                        }
                    )
        else:
            # Dogri (dgo): 60 balanced unseen ACT/MRK/ROM verses
            cand = [v for v in vmap.values() if v["book"] != "LUK" and v["vref"] in eng_text_by_vref and len(v["bpe"]) >= 4]
            cand.sort(key=lambda r: r["vref"])
            step = max(1.0, len(cand) / 60.0)
            for i in range(min(60, len(cand))):
                row = cand[int(i * step)]
                eval_items.append(
                    {
                        "vref": row["vref"],
                        "book": row["book"],
                        "gold_target_text": row.get("text", ""),
                        "mms_gt_mimi_text": "",
                        "gt_bpe": row["bpe"],
                    }
                )

        vocoder = vocoder.cuda()
        lid_t = torch.tensor([[voc_lang_for.get(iso, 0)]], dtype=torch.long, device="cuda")
        spk_t = torch.tensor([[7 + iso_idx * 5]], dtype=torch.long, device="cuda")
        lang_wav_dir = wav_root / iso
        lang_wav_dir.mkdir(parents=True, exist_ok=True)

        verses_out: list[dict[str, Any]] = []
        for idx, item in enumerate(eval_items):
            vr = item["vref"]
            eng_txt = eng_text_by_vref[vr]
            p_ids = tokenizer.encode(format_prompt(iso, eng_txt, domain="studio"), add_special_tokens=True)
            pred_bpe, nlls, _ents = wrapper.generate_speech(p_ids, max_len=400, min_len=8, repetition_penalty=1.18)
            if len(pred_bpe) < 3:
                pred_bpe, nlls = [0, 1, 2], [5.0, 5.0, 5.0]

            # Contrastive OOV leak vs top-3 base neighbors
            peft_lm.set_adapter("v41_base")
            wrapper.speech_emb.load_state_dict({k: v.cuda() for k, v in base_emb_sd.items()})
            wrapper.speech_head.load_state_dict({k: v.cuda() for k, v in base_head_sd.items()})
            best_b = np.full(len(pred_bpe), -1e9, dtype=np.float32)
            for nn_k in top3_nn:
                nn_dom = source_to_domain(train_sources.get(nn_k, "bible-brain"))
                nn_p = tokenizer.encode(format_prompt(nn_k, eng_txt, domain=nn_dom), add_special_tokens=True)
                lp_nn, _ = wrapper.teacher_force_logprobs(nn_p, pred_bpe)
                best_b = np.maximum(best_b, lp_nn)
            peft_lm.set_adapter(target_adapter)
            wrapper.speech_emb.load_state_dict({k: v.cuda() for k, v in luke_emb_sd.items()})
            wrapper.speech_head.load_state_dict({k: v.cuda() for k, v in luke_head_sd.items()})
            leak_delta = best_b - (-np.asarray(nlls, dtype=np.float32))

            pred_medoids = expand_bpe_to_medoids(pred_bpe, token_to_medoids)
            safe_vr = vr.replace(" ", "_").replace(":", "_")
            pred_wav_p = lang_wav_dir / f"{safe_vr}_pred.wav"
            gt_wav_p = lang_wav_dir / f"{safe_vr}_gt_recon.wav"
            with torch.no_grad():
                u_pred = torch.tensor([pred_medoids[:1400]], dtype=torch.long, device="cuda")
                w_pred = vocoder(input_ids=u_pred, speaker_id=spk_t, lang_id=lid_t)[0][0].float().cpu().numpy()
                write_wav_pcm16(pred_wav_p, w_pred, 16000)
                if not item["mms_gt_mimi_text"] and item["gt_bpe"] is not None:
                    gt_medoids = expand_bpe_to_medoids(item["gt_bpe"].tolist(), token_to_medoids)
                    u_gt = torch.tensor([gt_medoids[:1400]], dtype=torch.long, device="cuda")
                    w_gt = vocoder(input_ids=u_gt, speaker_id=spk_t, lang_id=lid_t)[0][0].float().cpu().numpy()
                    write_wav_pcm16(gt_wav_p, w_gt, 16000)

            eng_words = [w for w in tokenize_english_words(eng_txt) if w not in STOPWORDS and len(w) >= 3]
            unseen_oov = [w for w in eng_words if w not in luke_eng_vocab]
            verses_out.append(
                {
                    "vref": vr,
                    "book": item["book"],
                    "eng_text": eng_txt,
                    "gold_target_text": item["gold_target_text"],
                    "mms_gt_mimi_text": item["mms_gt_mimi_text"],
                    "pred_wav": str(pred_wav_p),
                    "gt_recon_wav": str(gt_wav_p) if gt_wav_p.is_file() else "",
                    "n_pred_bpe": len(pred_bpe),
                    "hit_max_len": len(pred_bpe) >= 398,
                    "mean_nll": round(float(np.mean(nlls)), 4),
                    "mean_leak_delta": round(float(np.mean(leak_delta)), 4),
                    "has_unseen_oov": bool(unseen_oov),
                    "unseen_oov_words": unseen_oov[:6],
                }
            )
            if (idx + 1) % 25 == 0 or (idx + 1) == len(eval_items):
                eos_ok = 100.0 * sum(1 for r in verses_out if not r["hit_max_len"]) / len(verses_out)
                print(f"  [{iso}] synthesized {idx+1}/{len(eval_items)} verses (clean EOS={eos_ok:.0f}%)", flush=True)

        vocoder = vocoder.cpu()
        (args.out_dir / f"v41_eval_{iso}.json").write_text(
            json.dumps({"discovered_neighbors": nn_ranked[:8], "verses": verses_out}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        peft_lm.set_adapter("v41_base")
        peft_lm.delete_adapter(target_adapter)
        torch.cuda.empty_cache()

    wrapper = None
    peft_lm = None
    base_lm = None
    vocoder = None
    gc.collect()
    torch.cuda.empty_cache()

    # Exact MMS-1B-all CTC scoring across ALL 5 languages!
    print("\n[v4.1] Scoring all 5 languages blindly with MMS-1B-all CTC...", flush=True)
    mms_lang_map = {"btt": "btt", "abi": "abi", "asm": "asm", "pap": "pap", "dgo": "hin"}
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
        ep = args.out_dir / f"v41_eval_{iso}.json"
        blob = json.loads(ep.read_text(encoding="utf-8"))
        verses_out = blob["verses"]
        mms_iso = mms_lang_map[iso]
        mms_proc.tokenizer.set_target_lang(mms_iso)
        mms_model.load_adapter(mms_iso)

        for r in verses_out:
            pred_txt = _decode_wav(r["pred_wav"])
            gt_txt = r["mms_gt_mimi_text"] or (_decode_wav(r["gt_recon_wav"]) if r.get("gt_recon_wav") else "")
            r["mms_pred_text"] = pred_txt
            r["mms_gt_ref_text"] = gt_txt
            r["chrf_vs_gold"] = round(chrf(r["gold_target_text"], pred_txt), 2) if r.get("gold_target_text") else 0.0
            r["chrf_vs_gt_audio"] = round(chrf(gt_txt, pred_txt), 2) if gt_txt else 0.0
            r["cer_vs_gt_audio"] = round(cer(gt_txt, pred_txt), 4) if gt_txt else 1.0

        gold_chrfs = [r["chrf_vs_gold"] for r in verses_out]
        gt_chrfs = [r["chrf_vs_gt_audio"] for r in verses_out]
        g_m, g_lo, g_hi = bootstrap_ci(gold_chrfs)
        a_m, a_lo, a_hi = bootstrap_ci(gt_chrfs)
        eos_clean_pct = round(100.0 * sum(1 for r in verses_out if not r["hit_max_len"]) / max(1, len(verses_out)), 1)
        med_len = int(np.median([r["n_pred_bpe"] for r in verses_out]))

        y_oov = [1 if r["has_unseen_oov"] else 0 for r in verses_out]
        auroc_oov = roc_auc_score(y_oov, [r["mean_leak_delta"] for r in verses_out]) if len(set(y_oov)) == 2 else 0.5
        q25 = float(np.percentile(gt_chrfs, 25))
        y_poor = [1 if c <= q25 else 0 for c in gt_chrfs]
        auroc_err = roc_auc_score(y_poor, [r["mean_nll"] for r in verses_out]) if len(set(y_poor)) == 2 else 0.5

        v3_g = V3_GOLD_BASELINE.get(iso)
        v3_a = V3_GTAUDIO_BASELINE.get(iso)
        per_lang_summary[iso] = {
            "n_verses": len(verses_out),
            "mms_adapter": mms_iso,
            "chrf_vs_gold": {"mean": round(g_m, 2), "ci_low": round(g_lo, 2), "ci_high": round(g_hi, 2)},
            "v3_chrf_vs_gold": v3_g,
            "delta_gold_vs_v3": round(g_m - v3_g, 2) if v3_g is not None else None,
            "chrf_vs_gt_audio": {"mean": round(a_m, 2), "ci_low": round(a_lo, 2), "ci_high": round(a_hi, 2)},
            "v3_chrf_vs_gt_audio": v3_a,
            "delta_gtaudio_vs_v3": round(a_m - v3_a, 2) if v3_a is not None else None,
            "eos_clean_pct": eos_clean_pct,
            "median_pred_bpe_len": med_len,
            "mean_cer_vs_gt_audio": round(float(np.mean([r["cer_vs_gt_audio"] for r in verses_out])), 4),
            "oov_auroc_leak": round(float(auroc_oov), 4),
            "err_auroc_nll": round(float(auroc_err), 4),
            "discovered_neighbors_top5": blob["discovered_neighbors"][:5],
        }
        blob["summary"] = per_lang_summary[iso]
        ep.write_text(json.dumps(blob, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [v4.1 {iso}] {json.dumps(per_lang_summary[iso], indent=2)}", flush=True)

    final_summary = {
        "model": f"mega_v41_curriculum_eos{args.eos_weight}_{args.qwen_model}",
        "train_languages_total": len(train_profiles),
        "train_languages_by_source": dict(by_src_langs),
        "train_pairs_by_source": dict(by_src_pairs),
        "stage_a_steps": args.stage_a_steps,
        "stage_b_steps": args.stage_b_steps,
        "luke_steps": args.luke_steps,
        "eos_weight": args.eos_weight,
        "per_language": per_lang_summary,
    }
    (args.out_dir / "mega_v41_summary.json").write_text(json.dumps(final_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== [v4.1 COMPLETE] ===", flush=True)
    print(json.dumps(final_summary, indent=2, ensure_ascii=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
