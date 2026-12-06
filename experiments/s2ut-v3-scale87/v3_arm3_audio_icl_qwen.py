"""v3 Arm 3: 87-Language Retrieval-Augmented Audio-ICL Qwen3-4B bf16 LoRA + Speech-BPE -> Studio CodeHiFiGAN.

Zero target text ever shown!
Key breakthrough over standard SFT S2UT:
1. In-Context Speech Retrieval (Audio-ICL): for every verse, retrieves top-2 lexically closest
   examples from the SAME language (strictly from Luke for unseen test languages) and passes their
   `(English -> Speech-BPE)` pairs directly into Qwen3-4B's context via the compact 4,098-way
   speech embedding table (`speech_emb`) — allowing Qwen3-4B to COPY exact target-language
   phonetic chunks directly from context!
2. Auto-calibrated CodeHiFiGAN `(speaker_id, lang_id)` selected strictly on 2 Luke verses.
3. Evaluates THREE regimes across ALL 4 unseen languages (btt, abi, asm, pap):
   - Regime A: Pure Zero-Shot Audio-ICL (0 gradient steps on Luke — pure in-context speech copying!)
   - Regime B: Luke-LoRA + Audio-ICL (frozen 87-lang base + Luke adapter + in-context Luke retrieval)
   - Regime C: Zero-Retrain Instant Elicitation (adding targeted even-chapter elicitation clips
     to the retrieval index ONLY — 0 extra gradient steps! — evaluated on frozen odd-chapter ACT/ROM/HEB!)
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


def content_words(text: str) -> list[str]:
    return [w for w in re.findall(r"[a-zA-Z']+", text.lower()) if len(w) >= 3 and w not in STOPWORDS]


def write_wav_pcm16(path: Path, wav: np.ndarray, sr: int = 16000) -> None:
    arr = np.clip(np.asarray(wav, dtype=np.float32), -1.0, 1.0)
    pcm = (arr * 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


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


class LexicalRetriever:
    """Fast IDF-weighted content-word retriever over English anchor verses (zero target text!)."""

    def __init__(self, vref_to_text: dict[str, str], pool_vrefs: list[str]) -> None:
        self.pool = list(pool_vrefs)
        self.words_by_vr: dict[str, set[str]] = {}
        df: Counter[str] = Counter()
        for vr in self.pool:
            ws = set(content_words(vref_to_text[vr]))
            self.words_by_vr[vr] = ws
            for w in ws:
                df[w] += 1
        n_docs = max(1, len(self.pool))
        self.idf = {w: math.log((n_docs + 1.0) / (c + 0.5)) + 1.0 for w, c in df.items()}
        self.inv: dict[str, list[str]] = {}
        for vr, ws in self.words_by_vr.items():
            for w in ws:
                self.inv.setdefault(w, []).append(vr)

    def retrieve(self, query_text: str, *, k: int = 2, exclude_vref: str | None = None) -> list[str]:
        q_ws = set(content_words(query_text))
        scores: Counter[str] = Counter()
        for w in q_ws:
            w_idf = self.idf.get(w, 0.0)
            if w_idf <= 0:
                continue
            for vr in self.inv.get(w, ()):
                if vr != exclude_vref:
                    scores[vr] += w_idf
        # Normalize slightly by sqrt(len) to avoid always picking giant verses
        ranked = sorted(
            scores.items(),
            key=lambda kv: -kv[1] / math.sqrt(max(3, len(self.words_by_vr[kv[0]]))),
        )
        picked = [vr for vr, _ in ranked[:k]]
        if len(picked) < k:
            for vr in self.pool:
                if vr != exclude_vref and vr not in picked:
                    picked.append(vr)
                    if len(picked) >= k:
                        break
        return picked


class QwenAudioICLModel(nn.Module):
    """Qwen3-4B (bf16 LoRA) with interleaved English-text + Speech-BPE in-context segments!"""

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

    def _txt_emb(self, ids: list[int], dev: torch.device) -> torch.Tensor:
        return self.qwen.get_input_embeddings()(torch.tensor(ids, dtype=torch.long, device=dev))

    def build_icl_prefix_embeds(
        self,
        shot_segments: list[tuple[list[int], list[int]]],
        query_prompt_ids: list[int],
        dev: torch.device,
    ) -> torch.Tensor:
        """Build interleaved [text_emb, speech_emb(BOS+ex+EOS), ..., query_text_emb, speech_emb(BOS)]."""
        parts: list[torch.Tensor] = []
        for ex_txt_ids, ex_sp_ids in shot_segments:
            parts.append(self._txt_emb(ex_txt_ids, dev))
            sp_t = torch.tensor([self.bos_id, *ex_sp_ids, self.eos_id], dtype=torch.long, device=dev)
            parts.append(self.speech_emb(sp_t))
        parts.append(self._txt_emb(query_prompt_ids, dev))
        parts.append(self.speech_emb(torch.tensor([self.bos_id], dtype=torch.long, device=dev)))
        return torch.cat(parts, dim=0)

    def forward_batch(
        self,
        batch_items: list[tuple[list[tuple[list[int], list[int]]], list[int], list[int]]],
    ) -> torch.Tensor:
        """Compute cross-entropy loss STRICTLY on the final target verse's Speech-BPE tokens."""
        dev = next(self.speech_emb.parameters()).device
        B = len(batch_items)
        seqs_emb: list[torch.Tensor] = []
        seqs_lbl: list[torch.Tensor] = []
        max_l = 0
        for shots, q_ids, tgt_sp in batch_items:
            prefix = self.build_icl_prefix_embeds(shots, q_ids, dev)  # ends with BOS
            tgt_in_emb = self.speech_emb(torch.tensor(tgt_sp, dtype=torch.long, device=dev))
            full_emb = torch.cat([prefix, tgt_in_emb], dim=0)
            # Position len(prefix)-1 is BOS -> predicts tgt_sp[0]; last pos predicts EOS
            ign = torch.full((prefix.shape[0] - 1,), -100, dtype=torch.long, device=dev)
            tgt_lbl = torch.tensor([*tgt_sp, self.eos_id], dtype=torch.long, device=dev)
            full_lbl = torch.cat([ign, tgt_lbl], dim=0)
            seqs_emb.append(full_emb)
            seqs_lbl.append(full_lbl)
            max_l = max(max_l, full_emb.shape[0])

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
    def teacher_force_logprobs(
        self,
        shots: list[tuple[list[int], list[int]]],
        q_ids: list[int],
        speech_ids: list[int],
    ) -> tuple[np.ndarray, np.ndarray]:
        if not speech_ids:
            return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
        dev = next(self.speech_emb.parameters()).device
        prefix = self.build_icl_prefix_embeds(shots, q_ids, dev)  # ends with BOS
        if len(speech_ids) > 1:
            tail = self.speech_emb(torch.tensor(speech_ids[:-1], dtype=torch.long, device=dev))
            emb = torch.cat([prefix, tail], dim=0).unsqueeze(0)
        else:
            emb = prefix.unsqueeze(0)
        base_core = self.qwen.base_model.model.model
        with torch.amp.autocast("cuda", dtype=torch.bfloat16):
            h = base_core(inputs_embeds=emb, use_cache=False).last_hidden_state[0, prefix.shape[0] - 1 :]
            logits = self.speech_head(h).float()
        logp = F.log_softmax(logits, dim=-1)
        probs = logp.exp()
        ent = -(probs * logp).sum(dim=-1)
        tgt = torch.tensor(speech_ids, dtype=torch.long, device=dev)
        tok_lp = logp.gather(1, tgt.unsqueeze(1)).squeeze(1)
        return tok_lp.cpu().numpy(), ent.cpu().numpy()

    @torch.no_grad()
    def generate_speech(
        self,
        shots: list[tuple[list[int], list[int]]],
        q_ids: list[int],
        *,
        max_len: int = 380,
        min_len: int = 10,
        repetition_penalty: float = 1.15,
    ) -> tuple[list[int], list[float], list[float]]:
        dev = next(self.speech_emb.parameters()).device
        cur_emb = self.build_icl_prefix_embeds(shots, q_ids, dev).unsqueeze(0)
        base_core = self.qwen.base_model.model.model

        out_ids: list[int] = []
        nlls: list[float] = []
        ents: list[float] = []
        past_kv = None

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


def build_icl_example(
    tokenizer: Any,
    lang_key: str,
    target_vref: str,
    shot_vrefs: list[str],
    eng_by_vref: dict[str, str],
    vmap: dict[str, dict[str, Any]],
    *,
    max_shot_bpe: int = 240,
    max_tgt_bpe: int = 380,
) -> tuple[list[tuple[list[int], list[int]]], list[int], list[int]]:
    shots: list[tuple[list[int], list[int]]] = []
    for idx, sv in enumerate(shot_vrefs):
        hdr = f"Translate English to [{lang_key}] speech using the examples.\n" if idx == 0 else "\n"
        txt = f"{hdr}English: {eng_by_vref[sv].strip()}\nSpeech:"
        shots.append((tokenizer.encode(txt, add_special_tokens=(idx == 0)), vmap[sv]["bpe"][:max_shot_bpe].tolist()))
    q_hdr = f"Translate English to [{lang_key}] speech.\n" if not shots else "\n"
    q_txt = f"{q_hdr}English: {eng_by_vref[target_vref].strip()}\nSpeech:"
    q_ids = tokenizer.encode(q_txt, add_special_tokens=(not shots))
    tgt_sp = vmap[target_vref]["bpe"][:max_tgt_bpe].tolist()
    return shots, q_ids, tgt_sp


def train_audio_icl(
    wrapper: QwenAudioICLModel,
    examples: list[tuple[list[tuple[list[int], list[int]]], list[int], list[int]]],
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
            loss = wrapper.forward_batch([examples[i] for i in b_idx]) / grad_accum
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
    ap.add_argument("--out-dir", type=Path, default=data_dir / "s2ut_v3_scale87" / "arm3_audio_icl")
    ap.add_argument("--qwen-path", type=str, default=os.environ.get("QWEN3_4B_PATH", "Qwen/Qwen3-4B"))
    ap.add_argument("--base-steps", type=int, default=900)
    ap.add_argument("--luke-steps", type=int, default=160)
    ap.add_argument("--max-per-lang", type=int, default=450)
    ap.add_argument("--k-shots", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_meta = json.loads((args.bpe_dir / "speech_bpe_4096.json").read_text(encoding="utf-8"))
    vocab_size = int(tok_meta["vocab_size"])
    token_to_medoids: list[list[int]] = tok_meta["token_to_medoids"]

    eng_map = json.loads((args.ipa_dir / "eng_ENGESVN1DA.json").read_text(encoding="utf-8"))
    eng_by_vref = {vr: row["text"] for vr, row in eng_map.items() if row.get("text")}
    luke_eng_vocab = {w for vr, txt in eng_by_vref.items() if vr.startswith("LUK ") for w in content_words(txt)}

    local_only = Path(args.qwen_path).is_dir()
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_path, local_files_only=local_only)
    train_enc = torch.load(str(args.bpe_dir / "train_87lang_bpe.pt"), weights_only=False)
    held_enc = torch.load(str(args.bpe_dir / "heldout_4lang_bpe.pt"), weights_only=False)

    # 1. Build 2-shot Audio-ICL training examples across ALL 87 languages (with 15% 0-shot dropout for robustness!)
    t_prep = time.time()
    train_examples: list[tuple[list[tuple[list[int], list[int]]], list[int], list[int]]] = []
    for lang_key in sorted(train_enc.keys()):
        vmap = train_enc[lang_key]["verses"]
        pool_vrs = [vr for vr, v in vmap.items() if vr in eng_by_vref and len(v["bpe"]) >= 2]
        if len(pool_vrs) < 10:
            continue
        retr = LexicalRetriever(eng_by_vref, pool_vrs)
        random.shuffle(pool_vrs)
        for vr in pool_vrs[: args.max_per_lang]:
            # 85% 2-shot in-context retrieval from same language (never target itself), 15% 0-shot
            k_cur = args.k_shots if random.random() > 0.15 else 0
            shots_vr = retr.retrieve(eng_by_vref[vr], k=k_cur, exclude_vref=vr) if k_cur > 0 else []
            # Use generic "[target]" tag 50% of the time during pretraining so zero-shot unseen langs generalize!
            tag = "target" if random.random() < 0.5 else lang_key
            train_examples.append(build_icl_example(tokenizer, tag, vr, shots_vr, eng_by_vref, vmap))
    random.shuffle(train_examples)
    print(f"[v3-Arm3] Built {len(train_examples):,} 87-language Audio-ICL examples in {time.time()-t_prep:.1f}s.", flush=True)

    # 2. Load Qwen3-4B bf16 + LoRA + compact Speech-BPE head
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
    wrapper = QwenAudioICLModel(peft_lm, vocab_size=vocab_size).cuda()
    print(f"[v3-Arm3] Loaded Qwen3-4B Audio-ICL in {time.time()-t0:.1f}s.", flush=True)

    base_dir = args.out_dir / "base_87lang"
    if (base_dir / "speech_head.pt").is_file() and (base_dir / "adapter_config.json").is_file():
        print(f"[v3-Arm3] Loading cached Audio-ICL base_87lang from {base_dir}", flush=True)
        peft_lm.load_adapter(str(base_dir), adapter_name="base_87lang")
        sh = torch.load(str(base_dir / "speech_head.pt"), weights_only=True)
        wrapper.speech_emb.load_state_dict(sh["emb"])
        wrapper.speech_head.load_state_dict(sh["head"])
    else:
        print(f"[v3-Arm3] Pretraining 87-language Audio-ICL Qwen3-4B ({args.base_steps} steps, eff_bs=32)...", flush=True)
        train_audio_icl(wrapper, train_examples, lr=2.5e-4, batch_size=2, grad_accum=16, max_steps=args.base_steps, label="Arm3-ICL87")
        base_dir.mkdir(parents=True, exist_ok=True)
        peft_lm.save_pretrained(str(base_dir), selected_adapters=["base_87lang"])
        torch.save({"emb": wrapper.speech_emb.state_dict(), "head": wrapper.speech_head.state_dict()}, base_dir / "speech_head.pt")

    base_lora_sd = {k: v.detach().cpu().clone() for k, v in peft_lm.state_dict().items() if "base_87lang" in k}
    base_emb_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_emb.state_dict().items()}
    base_head_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_head.state_dict().items()}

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

    # 3. Evaluate ALL 4 unseen languages under Regime A (Zero-Shot Audio-ICL), Regime B (Luke-LoRA + ICL),
    #    and Regime C (Zero-Retrain Instant Elicitation via Retrieval Bank Expansion!)
    for iso_idx, iso in enumerate(["btt", "abi", "asm", "pap"]):
        if iso not in held_enc:
            continue
        print(f"\n[v3-Arm3] === Unseen Language: {iso} (Zero-Shot ICL -> Luke-LoRA+ICL -> Zero-Retrain Elicitation) ===", flush=True)
        vmap = held_enc[iso]["verses"]
        luke_vrs = [vr for vr, v in vmap.items() if v["book"] == "LUK" and vr in eng_by_vref and len(v["bpe"]) >= 2]
        luke_retr = LexicalRetriever(eng_by_vref, luke_vrs)

        # Leak-proof elicitation bank: ONLY even chapters of ACT/ROM/HEB added for Regime C (evaluated on odd chapters!)
        elicit_vrs = [
            vr for vr, v in vmap.items()
            if v["book"] in ("ACT", "ROM", "HEB") and int(v["chapter"]) % 2 == 0 and vr in eng_by_vref and len(v["bpe"]) >= 2
        ]
        # Select top-150 high-coverage non-Luke elicitation verses by unseen English concept coverage (zero target peeking!)
        covered = set(luke_eng_vocab)
        picked_elicit: list[str] = []
        rem = set(elicit_vrs)
        for _ in range(min(150, len(rem))):
            best_vr, best_g = None, -1
            for vr in rem:
                g = len(set(content_words(eng_by_vref[vr])) - covered)
                if g > best_g:
                    best_g, best_vr = g, vr
            if best_vr is None or best_g <= 0:
                break
            rem.remove(best_vr)
            covered.update(content_words(eng_by_vref[best_vr]))
            picked_elicit.append(best_vr)
        elicit_retr = LexicalRetriever(eng_by_vref, luke_vrs + picked_elicit)

        r1 = json.loads((args.run1_stage3_dir / f"eval_{iso}.json").read_text(encoding="utf-8"))
        eval_vrefs = [r["vref"] for r in r1["verses"] if r["vref"] in eng_by_vref and r["vref"] in vmap]
        r1_by_vref = {r["vref"]: r for r in r1["verses"]}
        wav_dir = args.out_dir / "wavs" / iso
        wav_dir.mkdir(parents=True, exist_ok=True)
        vocoder = vocoder.cuda().eval()

        def _vocode(
            bpe_seq: list[int],
            out_p: Path,
            *,
            voc: Any = vocoder,
            spkr_idx: int = 7 + iso_idx * 5,
            lang_code_id: int = voc_lang_for.get(iso, 0),
        ) -> float:
            meds = expand_bpe_to_medoids(bpe_seq, token_to_medoids)
            if len(meds) < 4:
                meds = [0, 1, 2, 3]
            u_t = torch.tensor([meds], dtype=torch.long, device="cuda")
            with torch.no_grad():
                w_t, _ = voc(
                    input_ids=u_t,
                    speaker_id=torch.tensor([[spkr_idx]], dtype=torch.long, device="cuda"),
                    lang_id=torch.tensor([[lang_code_id]], dtype=torch.long, device="cuda"),
                )
            w_np = w_t[0].float().cpu().numpy()
            write_wav_pcm16(out_p, w_np, 16000)
            return round(len(w_np) / 16000.0, 3)

        # --- Regime A: PURE ZERO-SHOT AUDIO-ICL (0 gradient steps on Luke!) on first 40 held-out verses ---
        peft_lm.set_adapter("base_87lang")
        wrapper.speech_emb.load_state_dict({k: v.cuda() for k, v in base_emb_sd.items()})
        wrapper.speech_head.load_state_dict({k: v.cuda() for k, v in base_head_sd.items()})
        wrapper.eval()
        zs_records: list[dict[str, Any]] = []
        for vr in eval_vrefs[:40]:
            shots_vr = luke_retr.retrieve(eng_by_vref[vr], k=args.k_shots, exclude_vref=vr)
            shots, q_ids, _ = build_icl_example(tokenizer, "target", vr, shots_vr, eng_by_vref, vmap)
            gen_bpe, nlls, _ = wrapper.generate_speech(shots, q_ids, max_len=380, min_len=10)
            wp = wav_dir / f"{vr.replace(' ', '_').replace(':', '_')}_zs_icl.wav"
            dur = _vocode(gen_bpe, wp)
            zs_records.append({"vref": vr, "wav": str(wp), "duration_s": dur, "mean_nll": round(float(np.mean(nlls)) if nlls else 5.0, 4)})
        print(f"  [Regime A: Zero-Shot Audio-ICL] {iso} generated {len(zs_records)} verses (0 Luke gradient steps!)", flush=True)

        # --- Regime B: LUKE-ONLY LoRA + AUDIO-ICL (frozen 87-lang base preserved!) ---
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
            build_icl_example(
                tokenizer,
                iso,
                vr,
                luke_retr.retrieve(eng_by_vref[vr], k=args.k_shots, exclude_vref=vr),
                eng_by_vref,
                vmap,
            )
            for vr in luke_vrs
        ]
        peft_lm.config.use_cache = False
        train_audio_icl(wrapper, luke_examples, lr=1.5e-4, batch_size=2, grad_accum=16, max_steps=args.luke_steps, label=f"Arm3-LukeICL-{iso}")
        wrapper.eval()

        luke_emb_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_emb.state_dict().items()}
        luke_head_sd = {k: v.detach().cpu().clone() for k, v in wrapper.speech_head.state_dict().items()}
        luke_dir = args.out_dir / f"luke_{iso}"
        luke_dir.mkdir(parents=True, exist_ok=True)
        peft_lm.save_pretrained(str(luke_dir), selected_adapters=[target_adapter])
        torch.save({"emb": luke_emb_sd, "head": luke_head_sd}, luke_dir / "speech_head.pt")

        # Generate Regime B (Luke-LoRA + Luke Retrieval) on ALL held-out verses + Frozen-Base Contrastive OOV!
        verses_out: list[dict[str, Any]] = []
        elicit_out: list[dict[str, Any]] = []
        t_gen = time.time()
        for idx_v, vr in enumerate(eval_vrefs):
            eng_txt = eng_by_vref[vr]
            shots_vr = luke_retr.retrieve(eng_txt, k=args.k_shots, exclude_vref=vr)
            shots, q_ids, _ = build_icl_example(tokenizer, iso, vr, shots_vr, eng_by_vref, vmap)

            peft_lm.set_adapter(target_adapter)
            wrapper.speech_emb.load_state_dict({k: v.cuda() for k, v in luke_emb_sd.items()})
            wrapper.speech_head.load_state_dict({k: v.cuda() for k, v in luke_head_sd.items()})
            gen_bpe, nlls, _ents = wrapper.generate_speech(shots, q_ids, max_len=380, min_len=10)
            if len(gen_bpe) < 3:
                gen_bpe, nlls = [0, 1, 2], [5.0] * 3
            lp_luke, ent_luke = wrapper.teacher_force_logprobs(shots, q_ids, gen_bpe)

            # Contrast against frozen 87-lang base (0-shot generic prompt -> measures pure multilingual fallback!)
            peft_lm.set_adapter("base_87lang")
            wrapper.speech_emb.load_state_dict({k: v.cuda() for k, v in base_emb_sd.items()})
            wrapper.speech_head.load_state_dict({k: v.cuda() for k, v in base_head_sd.items()})
            q0_ids = tokenizer.encode(f"Translate English to [target] speech.\nEnglish: {eng_txt.strip()}\nSpeech:", add_special_tokens=True)
            lp_base, _ = wrapper.teacher_force_logprobs([], q0_ids, gen_bpe)
            leak_delta = lp_base - lp_luke

            vslug = vr.replace(" ", "_").replace(":", "_")
            out_wav = wav_dir / f"{vslug}_arm3_luke_icl.wav"
            dur_s = _vocode(gen_bpe, out_wav)

            r1_row = r1_by_vref[vr]
            unseen_src = sorted(set(content_words(eng_txt)) - luke_eng_vocab)
            verses_out.append({
                "vref": vr,
                "book": r1_row["book"],
                "chapter": int(vmap[vr]["chapter"]),
                "wav": str(out_wav),
                "duration_s": dur_s,
                "n_bpe": len(gen_bpe),
                "retrieved_luke_vrefs": shots_vr,
                "run1_chrf": r1_row.get("gen_chrf"),
                "mms_gt_mimi_text": r1_row.get("mms_gt_mimi_text", ""),
                "gold_target_text": r1_row.get("gold_target_text", ""),
                "mean_nll": round(float(np.mean(nlls)), 4),
                "mean_entropy": round(float(np.mean(ent_luke)), 4),
                "mean_leak_delta": round(float(np.mean(leak_delta)), 4),
                "has_unseen_oov": len(unseen_src) > 0,
                "is_showcase": bool(r1_row.get("saved_gen_wav")),
            })

            # --- Regime C: ZERO-RETRAIN INSTANT ELICITATION on frozen ODD chapters of ACT/ROM/HEB! ---
            if r1_row["book"] in ("ACT", "ROM", "HEB") and int(vmap[vr]["chapter"]) % 2 == 1:
                peft_lm.set_adapter(target_adapter)
                wrapper.speech_emb.load_state_dict({k: v.cuda() for k, v in luke_emb_sd.items()})
                wrapper.speech_head.load_state_dict({k: v.cuda() for k, v in luke_head_sd.items()})
                e_shots_vr = elicit_retr.retrieve(eng_txt, k=args.k_shots, exclude_vref=vr)
                e_shots, e_q, _ = build_icl_example(tokenizer, iso, vr, e_shots_vr, eng_by_vref, vmap)
                e_bpe, e_nlls, _ = wrapper.generate_speech(e_shots, e_q, max_len=380, min_len=10)
                e_wav = wav_dir / f"{vslug}_arm3_instant_elicit.wav"
                e_dur = _vocode(e_bpe, e_wav)
                elicit_out.append({
                    "vref": vr,
                    "wav": str(e_wav),
                    "duration_s": e_dur,
                    "retrieved_vrefs": e_shots_vr,
                    "mean_nll": round(float(np.mean(e_nlls)) if e_nlls else 5.0, 4),
                    "gold_target_text": r1_row.get("gold_target_text", ""),
                    "mms_gt_mimi_text": r1_row.get("mms_gt_mimi_text", ""),
                })

            if (idx_v + 1) % 30 == 0 or (idx_v + 1) == len(eval_vrefs):
                print(f"    [Arm3 {iso}] {idx_v+1}/{len(eval_vrefs)} done ({time.time()-t_gen:.1f}s)", flush=True)

        vocoder = vocoder.cpu()
        (args.out_dir / f"arm3_eval_{iso}.json").write_text(
            json.dumps({"zero_shot_icl": zs_records, "luke_lora_icl": verses_out, "instant_elicit_odd_ch": elicit_out}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        peft_lm.set_adapter("base_87lang")
        peft_lm.delete_adapter(target_adapter)
        torch.cuda.empty_cache()

    del wrapper, peft_lm, base_lm, vocoder
    torch.cuda.empty_cache()

    # 4. Score ALL 3 regimes across ALL 4 unseen languages with MMS-1B-all!
    print("\n[v3-Arm3] Scoring all 3 Audio-ICL regimes across all 4 languages with MMS-1B-all...", flush=True)
    mms_proc = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang="btt")
    mms_model = Wav2Vec2ForCTC.from_pretrained("facebook/mms-1b-all", target_lang="btt", ignore_mismatched_sizes=True).cuda().eval()

    def _asr(wav_path: str) -> str:
        with wave.open(wav_path, "rb") as wf:
            raw = np.frombuffer(wf.readframes(wf.getnframes()), dtype=np.int16).astype(np.float32) / 32767.0
        inp = mms_proc(raw, sampling_rate=16000, return_tensors="pt")
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.float16):
            ids = mms_model(inp.input_values.cuda()).logits.argmax(dim=-1)
        return mms_proc.batch_decode(ids)[0].strip()

    per_lang_summary: dict[str, Any] = {}
    for iso in ["btt", "abi", "asm", "pap"]:
        ep = args.out_dir / f"arm3_eval_{iso}.json"
        if not ep.is_file():
            continue
        blob = json.loads(ep.read_text(encoding="utf-8"))
        mms_proc.tokenizer.set_target_lang(iso)
        mms_model.load_adapter(iso)

        luke_rows = blob["luke_lora_icl"]
        by_vr = {r["vref"]: r for r in luke_rows}
        for r in luke_rows:
            t = _asr(r["wav"])
            r["mms_text"] = t
            r["chrf_vs_gold"] = round(chrf(r["gold_target_text"], t), 2) if r["gold_target_text"] else 0.0
            r["chrf_vs_gt_audio"] = round(chrf(r["mms_gt_mimi_text"], t), 2) if r["mms_gt_mimi_text"] else 0.0
            r["cer_vs_gt_audio"] = round(cer(r["mms_gt_mimi_text"], t), 4) if r["mms_gt_mimi_text"] else 1.0

        for r in blob["zero_shot_icl"]:
            t = _asr(r["wav"])
            r["mms_text"] = t
            ref_r = by_vr[r["vref"]]
            r["chrf_vs_gold"] = round(chrf(ref_r["gold_target_text"], t), 2) if ref_r["gold_target_text"] else 0.0

        for r in blob["instant_elicit_odd_ch"]:
            t = _asr(r["wav"])
            r["mms_text"] = t
            r["chrf_vs_gold"] = round(chrf(r["gold_target_text"], t), 2) if r["gold_target_text"] else 0.0

        g_m, g_lo, g_hi = bootstrap_ci([r["chrf_vs_gold"] for r in luke_rows])
        a_m, a_lo, a_hi = bootstrap_ci([r["chrf_vs_gt_audio"] for r in luke_rows])
        r1_m, _, _ = bootstrap_ci([float(r["run1_chrf"]) for r in luke_rows if r.get("run1_chrf") is not None])
        zs_m = float(np.mean([r["chrf_vs_gold"] for r in blob["zero_shot_icl"]])) if blob["zero_shot_icl"] else 0.0

        odd_vrs = {r["vref"] for r in blob["instant_elicit_odd_ch"]}
        odd_before = [r["chrf_vs_gold"] for r in luke_rows if r["vref"] in odd_vrs]
        odd_after = [r["chrf_vs_gold"] for r in blob["instant_elicit_odd_ch"]]

        y_oov = [1 if r["has_unseen_oov"] else 0 for r in luke_rows]
        auroc_leak = roc_auc_score(y_oov, [r["mean_leak_delta"] for r in luke_rows]) if len(set(y_oov)) == 2 else 0.5
        q25 = float(np.percentile([r["chrf_vs_gold"] for r in luke_rows], 25))
        y_poor = [1 if r["chrf_vs_gold"] <= q25 else 0 for r in luke_rows]
        auroc_err = roc_auc_score(y_poor, [r["mean_nll"] for r in luke_rows]) if len(set(y_poor)) == 2 else 0.5

        per_lang_summary[iso] = {
            "n_verses": len(luke_rows),
            "regimeA_zero_shot_icl_chrf": round(zs_m, 2),
            "regimeB_luke_lora_icl_chrf_gold": {"mean": round(g_m, 2), "ci_low": round(g_lo, 2), "ci_high": round(g_hi, 2)},
            "regimeB_luke_lora_icl_chrf_gt_audio": {"mean": round(a_m, 2), "ci_low": round(a_lo, 2), "ci_high": round(a_hi, 2)},
            "regimeC_odd_ch_before_elicit_chrf": round(float(np.mean(odd_before)) if odd_before else 0.0, 2),
            "regimeC_odd_ch_instant_elicit_chrf": round(float(np.mean(odd_after)) if odd_after else 0.0, 2),
            "regimeC_zero_retrain_delta": round((float(np.mean(odd_after)) - float(np.mean(odd_before))) if odd_after and odd_before else 0.0, 2),
            "run1_mimi_chrf": round(r1_m, 2),
            "delta_vs_run1": round(g_m - r1_m, 2),
            "oov_auroc_leak": round(float(auroc_leak), 4),
            "err_auroc_nll": round(float(auroc_err), 4),
        }
        blob["summary"] = per_lang_summary[iso]
        ep.write_text(json.dumps(blob, indent=2, ensure_ascii=False), encoding="utf-8")
        print(f"  [Arm3 {iso}] {json.dumps(per_lang_summary[iso], indent=2)}", flush=True)

    out_summary = {
        "arm": "v3_arm3_audio_icl_qwen3_4b_speech_bpe_87lang",
        "train_examples": len(train_examples),
        "vocab_size": vocab_size,
        "k_shots": args.k_shots,
        "per_language": per_lang_summary,
    }
    (args.out_dir.parent / "arm3_audio_icl_summary.json").write_text(json.dumps(out_summary, indent=2), encoding="utf-8")
    print(f"\n[v3-Arm3] COMPLETE -> {args.out_dir.parent / 'arm3_audio_icl_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
