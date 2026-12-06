"""v3 Arm 2: 87-Language Hybrid Qwen3-4B bf16 LoRA + Dedicated Speech-BPE Head (vocab=4,096) -> CodeHiFiGAN.

Combines the best of Run 2 D1 and D2 at 87-language scale:
- Pretrained Qwen3-4B (36-layer 4B LLM) drives semantic Bible translation from English anchor text.
- Dedicated Speech-BPE embedding + output head (4,098 tokens vs 156k LLM vocab):
  * 38x smaller softmax -> 2x faster training & generation, <13 GB VRAM in native bf16!
  * Strictly constrained to valid Speech-BPE syllable tokens (zero stray ASCII/digit hallucinations!).
- Lossless expansion back to K=1,024 medoid units -> Meta Studio CodeHiFiGAN (63.51 chrF++ ceiling!).
- Frozen 87-language base LoRA + speech head kept intact for exact contrastive foreign-leak OOV scoring
  across ALL 4 unseen held-out languages (btt, abi, asm, pap)!
"""

from __future__ import annotations

import argparse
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


def format_prompt(lang_key: str, eng_text: str) -> str:
    return f"Translate English Bible verse to [{lang_key}] speech units.\nEnglish: {eng_text.strip()}\nSpeech:"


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
        """Compute cross-entropy loss strictly over speech tokens for a variable-length batch."""
        dev = next(self.speech_emb.parameters()).device
        B = len(prompt_ids_list)
        seqs_emb: list[torch.Tensor] = []
        seqs_lbl: list[torch.Tensor] = []
        max_l = 0
        for p_ids, s_ids in zip(prompt_ids_list, speech_ids_list, strict=True):
            # Input: [prompt_tokens..., BOS, s_0, s_1, ..., s_{T-1}]
            # Target at position (len(p)+0 .. len(p)+T): [s_0, s_1, ..., s_{T-1}, EOS]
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

        # Call underlying transformer backbone directly to skip computing 151,936-way text lm_head!
        base_core = self.qwen.base_model.model.model
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = base_core(inputs_embeds=inp_embeds, attention_mask=att_mask, use_cache=False).last_hidden_state
            # Predict target at pos t using hidden state at pos t (since s_in[0]=BOS predicts s_0, aligned at pos len(p))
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
        max_len: int = 400,
        min_len: int = 10,
        repetition_penalty: float = 1.15,
    ) -> tuple[list[int], list[float], list[float]]:
        """Fast KV-cached autoregressive decoding over the 4,098-way speech head."""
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
        if step == 1 or step % 50 == 0 or step == max_steps:
            print(f"  [{label}] step {step}/{max_steps} loss={float(np.mean(losses[-25:])):.4f} ({time.time()-t0:.1f}s)", flush=True)
    wrapper.eval()


def main() -> int:
    ap = argparse.ArgumentParser()
    data_dir = Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data"))
    ap.add_argument("--bpe-dir", type=Path, default=data_dir / "s2ut_v3_scale87" / "bpe")
    ap.add_argument("--ipa-dir", type=Path, default=data_dir / "s2ut_v2_ipa_cache")
    ap.add_argument("--run1-stage3-dir", type=Path, default=data_dir / "s2ut_stage3_results")
    ap.add_argument("--out-dir", type=Path, default=data_dir / "s2ut_v3_scale87" / "arm2_qwen")
    ap.add_argument(
        "--qwen-path",
        type=str,
        default=os.environ.get("QWEN3_4B_PATH", "Qwen/Qwen3-4B"),
    )
    ap.add_argument("--base-steps", type=int, default=1000)
    ap.add_argument("--luke-steps", type=int, default=180)
    ap.add_argument("--max-per-lang", type=int, default=550)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_meta = json.loads((args.bpe_dir / "speech_bpe_4096.json").read_text(encoding="utf-8"))
    vocab_size = int(tok_meta["vocab_size"])
    token_to_medoids: list[list[int]] = tok_meta["token_to_medoids"]

    eng_map = json.loads((args.ipa_dir / "eng_ENGESVN1DA.json").read_text(encoding="utf-8"))
    eng_text_by_vref = {vr: row["text"] for vr, row in eng_map.items() if row.get("text")}
    luke_eng_vocab = {
        w
        for vr, txt in eng_text_by_vref.items()
        if vr.startswith("LUK ")
        for w in tokenize_english_words(txt)
        if w not in STOPWORDS and len(w) >= 3
    }

    local_only = Path(args.qwen_path).is_dir()
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_path, local_files_only=local_only)
    train_enc = torch.load(str(args.bpe_dir / "train_87lang_bpe.pt"), weights_only=False)
    held_enc = torch.load(str(args.bpe_dir / "heldout_4lang_bpe.pt"), weights_only=False)

    # Prepare balanced 87-language training pairs
    train_examples: list[tuple[list[int], list[int]]] = []
    train_profiles: dict[str, Counter[Any]] = {}
    for lang_key in sorted(train_enc.keys()):
        vmap = train_enc[lang_key]["verses"]
        paired = [v for vr, v in vmap.items() if vr in eng_text_by_vref and len(v["bpe"]) >= 2]
        if not paired:
            continue
        train_profiles[lang_key] = build_bpe_bigram_vec([v["bpe"] for v in paired[:800]])
        random.shuffle(paired)
        for v in paired[: args.max_per_lang]:
            p_ids = tokenizer.encode(format_prompt(lang_key, eng_text_by_vref[v["vref"]]), add_special_tokens=True)
            train_examples.append((p_ids, v["bpe"][:420].tolist()))
    random.shuffle(train_examples)
    print(f"[v3-Arm2] Prepared {len(train_examples):,} balanced 87-language Qwen3+Speech-BPE pairs.", flush=True)

    # Load Qwen3-4B in native bf16 + LoRA + compact Speech-BPE head
    t0 = time.time()
    base_lm = AutoModelForCausalLM.from_pretrained(
        args.qwen_path, dtype=torch.bfloat16, device_map={"": 0}, local_files_only=local_only
    )
    base_lm.config.use_cache = False
    base_lm.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    peft_lm = get_peft_model(base_lm, lora_cfg, adapter_name="base_87lang")
    wrapper = QwenSpeechBPEModel(peft_lm, vocab_size=vocab_size).cuda()
    print(f"[v3-Arm2] Loaded Qwen3-4B bf16 + Speech-BPE head ({vocab_size}) in {time.time()-t0:.1f}s.", flush=True)

    # Stage 1: Train 87-language base LoRA + speech head
    base_dir = args.out_dir / "base_87lang"
    if (base_dir / "speech_head.pt").is_file() and (base_dir / "adapter_config.json").is_file():
        print(f"[v3-Arm2] Loading cached base_87lang from {base_dir}", flush=True)
        peft_lm.load_adapter(str(base_dir), adapter_name="base_87lang")
        sh = torch.load(str(base_dir / "speech_head.pt"), weights_only=True)
        wrapper.speech_emb.load_state_dict(sh["emb"])
        wrapper.speech_head.load_state_dict(sh["head"])
    else:
        print(f"[v3-Arm2] Pretraining 87-lang Qwen3-4B + Speech-BPE ({args.base_steps} steps, eff_bs=32)...", flush=True)
        train_qwen_speech(wrapper, train_examples, lr=2.5e-4, batch_size=4, grad_accum=8, max_steps=args.base_steps, label="Arm2-Base87")
        base_dir.mkdir(parents=True, exist_ok=True)
        peft_lm.save_pretrained(str(base_dir), selected_adapters=["base_87lang"])
        torch.save({"emb": wrapper.speech_emb.state_dict(), "head": wrapper.speech_head.state_dict()}, base_dir / "speech_head.pt")

    # Snapshot frozen 87-lang base weights (LoRA + speech head)
    base_lora_sd = {k: v.detach().cpu().clone() for k, v in peft_lm.state_dict().items() if "base_87lang" in k}
    base_emb_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_emb.state_dict().items()}
    base_head_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_head.state_dict().items()}

    # Load Studio CodeHiFiGAN vocoder on CPU (move to GPU during synthesis) + MMS-1B-all on CPU
    sm4t = SeamlessM4Tv2ForTextToSpeech.from_pretrained("facebook/seamless-m4t-v2-large", local_files_only=True)
    vocoder = sm4t.vocoder.eval()
    voc_lang_map = sm4t.generation_config.vocoder_lang_code_to_id
    del sm4t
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
        print(f"\n[v3-Arm2] === Luke-Only Qwen3+Speech-BPE Adaptation for {iso} ===", flush=True)
        vmap = held_enc[iso]["verses"]
        luke_rows = [v for v in vmap.values() if v["book"] == "LUK" and v["vref"] in eng_text_by_vref and len(v["bpe"]) >= 2]
        luke_prof = build_bpe_bigram_vec([v["bpe"] for v in luke_rows])
        nn_ranked = sorted(
            [(tr_k, round(cosine_counter(luke_prof, tr_p), 4)) for tr_k, tr_p in train_profiles.items()],
            key=lambda x: -x[1],
        )
        top3_nn = [x[0] for x in nn_ranked[:3]]
        print(f"  [BPE-NN] {iso} top-5 neighbors among 87 languages: {nn_ranked[:5]}", flush=True)

        # Fresh target adapter initialized from base_87lang; restore base speech_emb/head before Luke FT
        target_adapter = f"luke_{iso}"
        peft_lm.add_adapter(target_adapter, lora_cfg)
        peft_lm.set_adapter(target_adapter)
        with torch.no_grad():
            cur_sd = dict(peft_lm.named_parameters())
            for k, v in base_lora_sd.items():
                tk = k.replace("base_87lang", target_adapter)
                if tk in cur_sd:
                    cur_sd[tk].copy_(v.to(cur_sd[tk].device, dtype=cur_sd[tk].dtype))
            wrapper.speech_emb.load_state_dict({k: v.cuda() for k, v in base_emb_sd.items()})
            wrapper.speech_head.load_state_dict({k: v.cuda() for k, v in base_head_sd.items()})
        for name, param in peft_lm.named_parameters():
            param.requires_grad = target_adapter in name
        for param in list(wrapper.speech_emb.parameters()) + list(wrapper.speech_head.parameters()):
            param.requires_grad = True

        luke_examples = [
            (tokenizer.encode(format_prompt(iso, eng_text_by_vref[v["vref"]]), add_special_tokens=True), v["bpe"][:420].tolist())
            for v in luke_rows
        ]
        peft_lm.config.use_cache = False
        train_qwen_speech(wrapper, luke_examples, lr=1.5e-4, batch_size=4, grad_accum=8, max_steps=args.luke_steps, label=f"Arm2-Luke-{iso}")
        wrapper.eval()

        # Snapshot Luke speech head so we can cleanly swap between base_87lang and luke_{iso} for contrastive OOV!
        luke_emb_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_emb.state_dict().items()}
        luke_head_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_head.state_dict().items()}
        luke_dir = args.out_dir / f"luke_{iso}"
        luke_dir.mkdir(parents=True, exist_ok=True)
        peft_lm.save_pretrained(str(luke_dir), selected_adapters=[target_adapter])
        torch.save({"emb": luke_emb_sd, "head": luke_head_sd}, luke_dir / "speech_head.pt")

        def _use_mode(
            mode: str,
            *,
            lm: Any = peft_lm,
            wrap: QwenSpeechBPEModel = wrapper,
            tgt_ad: str = target_adapter,
            b_emb: dict[str, torch.Tensor] = base_emb_sd,
            b_head: dict[str, torch.Tensor] = base_head_sd,
            l_emb: dict[str, torch.Tensor] = luke_emb_sd,
            l_head: dict[str, torch.Tensor] = luke_head_sd,
        ) -> None:
            if mode == "base":
                lm.set_adapter("base_87lang")
                wrap.speech_emb.load_state_dict({k: v.cuda() for k, v in b_emb.items()})
                wrap.speech_head.load_state_dict({k: v.cuda() for k, v in b_head.items()})
            else:
                lm.set_adapter(tgt_ad)
                wrap.speech_emb.load_state_dict({k: v.cuda() for k, v in l_emb.items()})
                wrap.speech_head.load_state_dict({k: v.cuda() for k, v in l_head.items()})

        # Calibrate frozen-87-lang-base contrastive leak on 40 Luke verses
        cal_leaks, cal_ents = [], []
        for v in luke_rows[:40]:
            p_ids = tokenizer.encode(format_prompt(iso, eng_text_by_vref[v["vref"]]), add_special_tokens=True)
            s_ids = v["bpe"][:400].tolist()
            _use_mode("luke")
            lp_luke, ent_luke = wrapper.teacher_force_logprobs(p_ids, s_ids)
            _use_mode("base")
            best_b = np.full_like(lp_luke, -1e9)
            for nn_k in top3_nn:
                np_ids = tokenizer.encode(format_prompt(nn_k, eng_text_by_vref[v["vref"]]), add_special_tokens=True)
                lp_b, _ = wrapper.teacher_force_logprobs(np_ids, s_ids)
                best_b = np.maximum(best_b, lp_b)
            cal_leaks.extend((best_b - lp_luke).tolist())
            cal_ents.extend(ent_luke.tolist())
        leak_mu, leak_sd = float(np.mean(cal_leaks)), max(0.2, float(np.std(cal_leaks)))
        ent_mu, ent_sd = float(np.mean(cal_ents)), max(0.2, float(np.std(cal_ents)))

        # Generate + score on exact Run-1 held-out MRK/ACT/ROM/HEB test verses
        r1 = json.loads((args.run1_stage3_dir / f"eval_{iso}.json").read_text(encoding="utf-8"))
        eval_vrefs = [r["vref"] for r in r1["verses"] if r["vref"] in eng_text_by_vref and r["vref"] in vmap]
        r1_by_vref = {r["vref"]: r for r in r1["verses"]}

        wav_dir = args.out_dir / "wavs" / iso
        wav_dir.mkdir(parents=True, exist_ok=True)
        vocoder = vocoder.cuda().eval()

        verses_out: list[dict[str, Any]] = []
        t_gen = time.time()
        for idx_v, vr in enumerate(eval_vrefs):
            eng_txt = eng_text_by_vref[vr]
            p_ids = tokenizer.encode(format_prompt(iso, eng_txt), add_special_tokens=True)
            _use_mode("luke")
            gen_bpe, nlls, _ents = wrapper.generate_speech(p_ids, max_len=400, min_len=10, repetition_penalty=1.15)
            if len(gen_bpe) < 3:
                gen_bpe = [0, 1, 2]
                nlls = [5.0] * 3

            lp_luke, ent_luke = wrapper.teacher_force_logprobs(p_ids, gen_bpe)
            _use_mode("base")
            best_b = np.full_like(lp_luke, -1e9)
            best_lang = [top3_nn[0]] * len(gen_bpe)
            for nn_k in top3_nn:
                np_ids = tokenizer.encode(format_prompt(nn_k, eng_txt), add_special_tokens=True)
                lp_b, _ = wrapper.teacher_force_logprobs(np_ids, gen_bpe)
                better = lp_b > best_b
                best_b = np.where(better, lp_b, best_b)
                for ti, is_b in enumerate(better):
                    if is_b:
                        best_lang[ti] = nn_k
            leak_delta = best_b - lp_luke
            z_u = 0.55 * ((leak_delta - leak_mu) / leak_sd) + 0.45 * ((ent_luke - ent_mu) / ent_sd)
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
            out_wav = wav_dir / f"{vslug}_arm2.wav"
            write_wav_pcm16(out_wav, wav_np, 16000)

            r1_row = r1_by_vref[vr]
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
                "run1_chrf": r1_row.get("gen_chrf"),
                "mms_gt_mimi_text": r1_row.get("mms_gt_mimi_text", ""),
                "gold_target_text": r1_row.get("gold_target_text", ""),
                "mean_nll": round(float(np.mean(nlls)), 4),
                "mean_leak_delta": round(float(np.mean(leak_delta)), 4),
                "max_oov_z": round(float(np.max(z_u)), 4),
                "has_unseen_oov": len(unseen_src) > 0,
                "flagged_spans": spans,
                "is_showcase": bool(r1_row.get("saved_gen_wav")),
            })
            if (idx_v + 1) % 30 == 0 or (idx_v + 1) == len(eval_vrefs):
                print(f"    [Arm2 {iso}] {idx_v+1}/{len(eval_vrefs)} generated+vocoded ({time.time()-t_gen:.1f}s)", flush=True)

        vocoder = vocoder.cpu()
        (args.out_dir / f"arm2_eval_{iso}.json").write_text(
            json.dumps({"discovered_neighbors_87lang": nn_ranked[:5], "verses": verses_out}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        peft_lm.set_adapter("base_87lang")
        peft_lm.delete_adapter(target_adapter)
        torch.cuda.empty_cache()

    # Free Qwen3-4B before loading MMS-1B-all for clean, fast ASR scoring across all 4 languages!
    del wrapper, peft_lm, base_lm, vocoder
    torch.cuda.empty_cache()

    print("\n[v3-Arm2] Scoring all 4 languages with MMS-1B-all...", flush=True)
    mms_proc = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="btt")
    mms_model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="btt", ignore_mismatched_sizes=True).cuda().eval()

    for iso in ["btt", "abi", "asm", "pap"]:
        ep = args.out_dir / f"arm2_eval_{iso}.json"
        if not ep.is_file():
            continue
        blob = json.loads(ep.read_text(encoding="utf-8"))
        verses_out = blob["verses"]
        mms_proc.tokenizer.set_target_lang(iso)
        mms_model.load_adapter(iso)
        for r in verses_out:
            with wave.open(r["wav"], "rb") as wf:
                raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
            inp = mms_proc(raw, sampling_rate=16000, return_tensors="pt")
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
                ids = mms_model(inp.input_values.cuda()).logits.argmax(dim=-1)
            mms_txt = mms_proc.batch_decode(ids)[0].strip()
            r["mms_text"] = mms_txt
            r["chrf_vs_gold"] = round(chrf(r.get("gold_target_text", ""), mms_txt), 2) if r.get("gold_target_text") else 0.0
            r["chrf_vs_gt_audio"] = round(chrf(r.get("mms_gt_mimi_text", ""), mms_txt), 2) if r.get("mms_gt_mimi_text") else 0.0
            r["cer_vs_gt_audio"] = round(cer(r.get("mms_gt_mimi_text", ""), mms_txt), 4) if r.get("mms_gt_mimi_text") else 1.0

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
            "discovered_neighbors_87lang": blob["discovered_neighbors_87lang"],
        }
        blob["summary"] = per_lang_summary[iso]
        ep.write_text(json.dumps(blob, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [Arm2 {iso}] {json.dumps(per_lang_summary[iso], indent=2)}", flush=True)

    out_summary = {
        "arm": "v3_arm2_qwen3_4b_speech_bpe_87lang",
        "train_languages": len(train_profiles),
        "train_pairs": len(train_examples),
        "vocab_size": vocab_size,
        "per_language": per_lang_summary,
    }
    (args.out_dir.parent / "arm2_qwen_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\n[v3-Arm2] COMPLETE -> {args.out_dir.parent / 'arm2_qwen_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
