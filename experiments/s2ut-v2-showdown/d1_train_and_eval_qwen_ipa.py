"""Direction 1 — Stage 2: Train Qwen3-4B QLoRA (20-lang frozen base + Luke-only target adapters) for Universal IPA-Pivot S2ST.

Strictly target-textless: target languages are represented ONLY by speaker-free IPA
extracted from raw audio via wav2vec2-xlsr-53-espeak-cv-ft.

Key architectural upgrades over Run 1 (51M Mimi S2UT):
1. Pretrained 4B LLM reasoning & lexical transfer (Qwen3-4B, 4-bit NF4 QLoRA).
2. Speaker-free IPA target representation (eliminates timbre/mic confounding).
3. Frozen 20-language base adapter kept intact alongside each Luke-only target adapter
   for exact contrastive foreign-leak OOV scoring at every generated IPA token.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from sklearn.metrics import roc_auc_score
from transformers import AutoModelForCausalLM, AutoTokenizer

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


def format_prompt(iso3: str, eng_text: str) -> str:
    return f"Translate English to [{iso3}] IPA.\nEnglish: {eng_text.strip()}\nIPA:"


def build_ipa_trigram_vec(ipa_strings: list[str]) -> Counter[str]:
    c: Counter[str] = Counter()
    for s in ipa_strings:
        toks = ["^"] + s.split() + ["$"]
        for i in range(len(toks) - 2):
            c[f"{toks[i]} {toks[i+1]} {toks[i+2]}"] += 1
        for i in range(len(toks) - 1):
            c[f"{toks[i]} {toks[i+1]}"] += 1
    return c


def cosine_counter(a: Counter[str], b: Counter[str]) -> float:
    if not a or not b:
        return 0.0
    keys = set(a.keys()) & set(b.keys())
    num = sum(a[k] * b[k] for k in keys)
    na = math.sqrt(sum(v * v for v in a.values()))
    nb = math.sqrt(sum(v * v for v in b.values()))
    return float(num / max(1e-9, na * nb))


class IPATrigramLM:
    """Smoothed IPA phone trigram LM fit strictly on a language's Luke IPA."""

    def __init__(self, ipa_strings: list[str]) -> None:
        self.uni: Counter[str] = Counter()
        self.bi: Counter[tuple[str, str]] = Counter()
        self.tri: Counter[tuple[str, str, str]] = Counter()
        for s in ipa_strings:
            toks = ["^", "^"] + s.split() + ["$"]
            for i in range(2, len(toks)):
                self.uni[toks[i]] += 1
                self.bi[(toks[i - 1], toks[i])] += 1
                self.tri[(toks[i - 2], toks[i - 1], toks[i])] += 1
        self.vocab_sz = max(1, len(self.uni))
        self.total_uni = max(1, sum(self.uni.values()))

    def phone_surprisals(self, ipa_str: str) -> list[float]:
        toks = ["^", "^"] + ipa_str.split()
        out: list[float] = []
        for i in range(2, len(toks)):
            p2, p1, p0 = toks[i - 2], toks[i - 1], toks[i]
            bi_denom = self.bi.get((p2, p1), 0)
            p_tri = (self.tri.get((p2, p1, p0), 0) + 0.1) / (bi_denom + 0.1 * self.vocab_sz)
            p_uni = (self.uni.get(p0, 0) + 0.5) / (self.total_uni + 0.5 * self.vocab_sz)
            p = 0.75 * p_tri + 0.25 * p_uni
            out.append(float(-math.log(max(1e-8, p))))
        return out


def encode_sft_example(
    tokenizer: Any,
    iso3: str,
    eng_text: str,
    ipa_text: str,
    max_len: int = 384,
) -> dict[str, list[int]]:
    prompt = format_prompt(iso3, eng_text)
    target = " " + ipa_text.strip() + tokenizer.eos_token
    p_ids = tokenizer.encode(prompt, add_special_tokens=True)
    t_ids = tokenizer.encode(target, add_special_tokens=False)
    ids = (p_ids + t_ids)[:max_len]
    labels = ([-100] * len(p_ids) + t_ids)[:max_len]
    return {"input_ids": ids, "labels": labels}


def collate_batch(batch: list[dict[str, list[int]]], pad_id: int) -> dict[str, torch.Tensor]:
    max_l = max(len(x["input_ids"]) for x in batch)
    inp = torch.full((len(batch), max_l), pad_id, dtype=torch.long)
    att = torch.zeros((len(batch), max_l), dtype=torch.long)
    lab = torch.full((len(batch), max_l), -100, dtype=torch.long)
    for i, x in enumerate(batch):
        n = len(x["input_ids"])
        inp[i, :n] = torch.tensor(x["input_ids"], dtype=torch.long)
        att[i, :n] = 1
        lab[i, :n] = torch.tensor(x["labels"], dtype=torch.long)
    return {"input_ids": inp, "attention_mask": att, "labels": lab}


def train_adapter(
    model: Any,
    tokenizer: Any,
    examples: list[dict[str, list[int]]],
    *,
    lr: float,
    batch_size: int,
    grad_accum: int,
    max_steps: int,
    label: str,
) -> list[float]:
    model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    losses: list[float] = []
    step = 0
    idx_order = list(range(len(examples)))
    ptr = 0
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
            batch = collate_batch([examples[i] for i in b_idx], pad_id)
            batch = {k: v.cuda(non_blocking=True) for k, v in batch.items()}
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                out = model(**batch)
                loss = out.loss / grad_accum
            loss.backward()
            step_loss += float(loss.item())

        torch.nn.utils.clip_grad_norm_(params, 1.0)
        # Cosine LR with 5% warmup
        warm = max(1, int(0.05 * max_steps))
        if step < warm:
            scale = (step + 1) / warm
        else:
            prog = (step - warm) / max(1, max_steps - warm)
            scale = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for pg in opt.param_groups:
            pg["lr"] = lr * scale

        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        losses.append(step_loss)
        if step == 1 or step % 50 == 0 or step == max_steps:
            avg_l = float(np.mean(losses[-25:]))
            print(f"  [{label}] step {step}/{max_steps} loss={avg_l:.4f} ({time.time()-t0:.1f}s)", flush=True)
    model.eval()
    return losses


@torch.no_grad()
def teacher_forced_token_logprobs_and_entropy(
    model: Any,
    prompt_ids: list[int],
    gen_ids: list[int],
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-generated-token (log_prob, entropy) under currently active adapter."""
    if not gen_ids:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)
    full = torch.tensor([prompt_ids + gen_ids], dtype=torch.long, device="cuda")
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        logits = model(input_ids=full).logits[0]  # [L, V]
    p_len = len(prompt_ids)
    # logits at position p_len - 1 + i predicts gen_ids[i]
    pred_logits = logits[p_len - 1 : p_len - 1 + len(gen_ids)].float()
    logp = F.log_softmax(pred_logits, dim=-1)
    probs = logp.exp()
    ent = -(probs * logp).sum(dim=-1)
    tgt = torch.tensor(gen_ids, dtype=torch.long, device="cuda")
    tok_lp = logp.gather(1, tgt.unsqueeze(1)).squeeze(1)
    return tok_lp.cpu().numpy(), ent.cpu().numpy()


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=Path, default=Path("experiments/s2ut-oov-golden-path/panel_20plus4.json"))
    ap.add_argument(
        "--ipa-dir",
        type=Path,
        default=Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data")) / "s2ut_v2_ipa_cache",
    )
    ap.add_argument(
        "--run1-stage3-dir",
        type=Path,
        default=Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data")) / "s2ut_stage3_results",
    )
    ap.add_argument(
        "--out-dir",
        type=Path,
        default=Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data")) / "s2ut_v2_d1_results",
    )
    ap.add_argument(
        "--qwen-path",
        type=str,
        default="/home/clear/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c",
    )
    ap.add_argument("--base-steps", type=int, default=450)
    ap.add_argument("--luke-steps", type=int, default=160)
    ap.add_argument("--max-per-train-lang", type=int, default=900)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    panel = json.loads(args.panel.read_text(encoding="utf-8"))

    # Load English anchor text
    eng_fs = panel["english_anchor"]["fileset_id"]
    eng_map: dict[str, dict[str, Any]] = json.loads((args.ipa_dir / f"eng_{eng_fs}.json").read_text(encoding="utf-8"))
    eng_text_by_vref = {vr: row["text"] for vr, row in eng_map.items() if row.get("text")}
    luke_eng_vocab = {
        w
        for vr, txt in eng_text_by_vref.items()
        if vr.startswith("LUK ")
        for w in tokenize_english_words(txt)
        if w not in STOPWORDS and len(w) >= 3
    }
    print(f"[D1-Qwen] Loaded {len(eng_text_by_vref)} English anchor verses (Luke content vocab={len(luke_eng_vocab)})", flush=True)

    # Load 20 training languages IPA + compute speaker-free IPA trigram profiles
    train_examples_raw: list[tuple[str, str, str]] = []
    train_profiles: dict[str, Counter[str]] = {}
    for row in panel["pretrain_languages"]:
        iso, fs_id = row["iso3"], row["fileset_id"]
        p = args.ipa_dir / f"{iso}_{fs_id}.json"
        if not p.is_file():
            continue
        vmap = json.loads(p.read_text(encoding="utf-8"))
        paired = [(iso, eng_text_by_vref[vr], v["ipa"]) for vr, v in vmap.items() if vr in eng_text_by_vref and v.get("ipa")]
        train_profiles[iso] = build_ipa_trigram_vec([v["ipa"] for v in vmap.values() if v.get("ipa")][:1000])
        random.shuffle(paired)
        train_examples_raw.extend(paired[: args.max_per_train_lang])
    random.shuffle(train_examples_raw)
    print(f"[D1-Qwen] Prepared {len(train_examples_raw)} balanced 20-language IPA training pairs.", flush=True)

    # Load Qwen3-4B in native bfloat16 (~8 GB weights, fits easily on 24 GB RTX 4090 & trains 2x faster than 4-bit!)
    t0 = time.time()
    print(f"[D1-Qwen] Loading Qwen3-4B (bf16) from {args.qwen_path}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.qwen_path, local_files_only=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    base_model = AutoModelForCausalLM.from_pretrained(
        args.qwen_path,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        local_files_only=True,
    )
    base_model.config.use_cache = False
    base_model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})

    lora_cfg = LoraConfig(
        r=16,
        lora_alpha=32,
        lora_dropout=0.05,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"],
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(base_model, lora_cfg, adapter_name="base_20lang")
    print(f"[D1-Qwen] Loaded Qwen3-4B + LoRA in {time.time()-t0:.1f}s.", flush=True)

    # Stage 1: Train 20-language multilingual IPA base adapter
    base_ckpt_dir = args.out_dir / "base_20lang_lora"
    if (base_ckpt_dir / "adapter_config.json").is_file():
        print(f"[D1-Qwen] Loading cached base_20lang_lora from {base_ckpt_dir}", flush=True)
        model.load_adapter(str(base_ckpt_dir), adapter_name="base_20lang")
    else:
        enc_train = [encode_sft_example(tokenizer, iso, eng, ipa) for iso, eng, ipa in train_examples_raw]
        print(f"[D1-Qwen] Stage 1: Training 20-lang base IPA LoRA ({args.base_steps} steps, eff_bs=32)...", flush=True)
        train_adapter(
            model,
            tokenizer,
            enc_train,
            lr=2.5e-4,
            batch_size=4,
            grad_accum=8,
            max_steps=args.base_steps,
            label="Base20Lang",
        )
        model.save_pretrained(str(base_ckpt_dir), selected_adapters=["base_20lang"])

    # Snapshot base_20lang LoRA state dict so we can initialize each unseen language's Luke adapter from it
    # while keeping base_20lang 100% FROZEN for contrastive foreign-leak OOV scoring!
    base_adapter_sd = {
        k: v.detach().cpu().clone()
        for k, v in model.state_dict().items()
        if "base_20lang" in k
    }

    summary_out: dict[str, Any] = {"languages": {}}

    for hspec in panel["heldout_languages"]:
        iso = hspec["iso3"]
        if iso not in ("btt", "abi"):
            continue
        fs_id = hspec["fileset_id"]
        print(f"\n[D1-Qwen] === Unseen Target Language: {iso} ({hspec['language']}) ===", flush=True)
        vmap = json.loads((args.ipa_dir / f"{iso}_{fs_id}.json").read_text(encoding="utf-8"))

        # STRICTLY LUKE-ONLY IPA for training + neighbor discovery + IPA LM!
        luke_rows = [v for v in vmap.values() if v["book"] == "LUK" and v["vref"] in eng_text_by_vref and v.get("ipa")]
        luke_prof = build_ipa_trigram_vec([v["ipa"] for v in luke_rows])
        nn_ranked = sorted(
            [(tr_iso, round(cosine_counter(luke_prof, tr_prof), 4)) for tr_iso, tr_prof in train_profiles.items()],
            key=lambda x: -x[1],
        )
        top3_nn = [x[0] for x in nn_ranked[:3]]
        print(f"  [IPA-NN] {iso} nearest phonological neighbors (from Luke IPA only!): {nn_ranked[:5]}", flush=True)

        luke_ipa_lm = IPATrigramLM([v["ipa"] for v in luke_rows])

        # Create fresh Luke adapter initialized from base_20lang weights (keeping base_20lang FROZEN!)
        target_adapter = f"luke_{iso}"
        model.add_adapter(target_adapter, lora_cfg)
        model.set_adapter(target_adapter)
        with torch.no_grad():
            cur_sd = dict(model.named_parameters())
            for k, v in base_adapter_sd.items():
                tk = k.replace("base_20lang", target_adapter)
                if tk in cur_sd:
                    cur_sd[tk].copy_(v.to(cur_sd[tk].device, dtype=cur_sd[tk].dtype))
        # Freeze base_20lang, unfreeze only target_adapter
        for name, param in model.named_parameters():
            param.requires_grad = target_adapter in name

        luke_ckpt = args.out_dir / f"{target_adapter}_lora"
        if (luke_ckpt / "adapter_config.json").is_file():
            model.load_adapter(str(luke_ckpt), adapter_name=target_adapter)
            model.set_adapter(target_adapter)
        else:
            enc_luke = [
                encode_sft_example(tokenizer, iso, eng_text_by_vref[v["vref"]], v["ipa"])
                for v in luke_rows
            ]
            print(f"  [Luke-FT] Training {target_adapter} on {len(enc_luke)} Luke-only IPA verses ({args.luke_steps} steps)...", flush=True)
            train_adapter(
                model,
                tokenizer,
                enc_luke,
                lr=1.8e-4,
                batch_size=4,
                grad_accum=8,
                max_steps=args.luke_steps,
                label=f"Luke-{iso}",
            )
            model.save_pretrained(str(luke_ckpt), selected_adapters=[target_adapter])

        # Calibrate Luke self-distribution (on 40 Luke verses) for z-scoring OOV signals
        model.eval()
        model.config.use_cache = True
        cal_leaks, cal_ents, cal_surps = [], [], []
        for v in luke_rows[:40]:
            p_ids = tokenizer.encode(format_prompt(iso, eng_text_by_vref[v["vref"]]), add_special_tokens=True)
            g_ids = tokenizer.encode(" " + v["ipa"].strip(), add_special_tokens=False)
            model.set_adapter(target_adapter)
            lp_luke, ent_luke = teacher_forced_token_logprobs_and_entropy(model, p_ids, g_ids)
            model.set_adapter("base_20lang")
            best_base_lp = np.full_like(lp_luke, -1e9)
            for nn_iso in top3_nn:
                np_ids = tokenizer.encode(format_prompt(nn_iso, eng_text_by_vref[v["vref"]]), add_special_tokens=True)
                lp_b, _ = teacher_forced_token_logprobs_and_entropy(model, np_ids, g_ids)
                best_base_lp = np.maximum(best_base_lp, lp_b)
            cal_leaks.extend((best_base_lp - lp_luke).tolist())
            cal_ents.extend(ent_luke.tolist())
            cal_surps.extend(luke_ipa_lm.phone_surprisals(v["ipa"]))

        cal_stats = {
            "leak_mu": float(np.mean(cal_leaks)),
            "leak_sd": max(0.2, float(np.std(cal_leaks))),
            "ent_mu": float(np.mean(cal_ents)),
            "ent_sd": max(0.2, float(np.std(cal_ents))),
            "surp_mu": float(np.mean(cal_surps)),
            "surp_sd": max(0.2, float(np.std(cal_surps))),
        }
        print(f"  [Cal] {iso} Luke calibration stats: { {k: round(v, 3) for k, v in cal_stats.items()} }", flush=True)

        # Load EXACT Run 1 held-out verse set (120 verses across MRK/ACT/ROM/HEB) for 100% apples-to-apples!
        r1_eval = json.loads((args.run1_stage3_dir / f"eval_{iso}.json").read_text(encoding="utf-8"))
        eval_vrefs = [r["vref"] for r in r1_eval["verses"] if r["vref"] in eng_text_by_vref and r["vref"] in vmap]
        r1_by_vref = {r["vref"]: r for r in r1_eval["verses"]}
        print(f"  [Eval] Generating IPA + Contrastive OOV scores for {len(eval_vrefs)} exact Run-1 held-out verses...", flush=True)

        preds_out: list[dict[str, Any]] = []
        t_gen = time.time()
        for idx, vr in enumerate(eval_vrefs):
            eng_txt = eng_text_by_vref[vr]
            gt_row = vmap[vr]
            r1_row = r1_by_vref[vr]

            prompt = format_prompt(iso, eng_txt)
            p_ids = tokenizer.encode(prompt, add_special_tokens=True)
            inp_t = torch.tensor([p_ids], dtype=torch.long, device="cuda")

            model.set_adapter(target_adapter)
            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                gen_out = model.generate(
                    input_ids=inp_t,
                    max_new_tokens=200,
                    do_sample=False,
                    repetition_penalty=1.08,
                    pad_token_id=tokenizer.pad_token_id,
                    eos_token_id=tokenizer.eos_token_id,
                )
            gen_ids = gen_out[0][len(p_ids) :].tolist()
            if tokenizer.eos_token_id in gen_ids:
                gen_ids = gen_ids[: gen_ids.index(tokenizer.eos_token_id)]
            pred_ipa = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            # Keep only first line if any stray newline
            pred_ipa = pred_ipa.splitlines()[0].strip() if pred_ipa else ""
            gen_ids = tokenizer.encode(" " + pred_ipa, add_special_tokens=False) if pred_ipa else []

            # Frozen-base contrastive OOV scoring per generated token
            model.set_adapter(target_adapter)
            lp_luke, ent_luke = teacher_forced_token_logprobs_and_entropy(model, p_ids, gen_ids)

            model.set_adapter("base_20lang")
            best_base_lp = np.full_like(lp_luke, -1e9)
            best_base_lang = [""] * len(gen_ids)
            for nn_iso in top3_nn:
                np_ids = tokenizer.encode(format_prompt(nn_iso, eng_txt), add_special_tokens=True)
                lp_b, _ = teacher_forced_token_logprobs_and_entropy(model, np_ids, gen_ids)
                better = lp_b > best_base_lp
                best_base_lp = np.where(better, lp_b, best_base_lp)
                for ti, is_b in enumerate(better):
                    if is_b:
                        best_base_lang[ti] = nn_iso

            leak_delta = best_base_lp - lp_luke
            # Map token-level scores onto space-separated IPA phones cleanly
            phones = pred_ipa.split()
            phone_surps = luke_ipa_lm.phone_surprisals(pred_ipa)
            n_ph = max(1, len(phones))
            # Resample token-level z-scores to phone count
            tok_z_leak = (leak_delta - cal_stats["leak_mu"]) / cal_stats["leak_sd"]
            tok_z_ent = (ent_luke - cal_stats["ent_mu"]) / cal_stats["ent_sd"]
            ph_z_surp = (np.array(phone_surps, dtype=np.float32) - cal_stats["surp_mu"]) / cal_stats["surp_sd"] if phone_surps else np.zeros(n_ph)
            if len(tok_z_leak) > 0:
                ph_idx = np.linspace(0, len(tok_z_leak) - 1, n_ph).astype(int)
                ph_z_leak = tok_z_leak[ph_idx]
                ph_z_ent = tok_z_ent[ph_idx]
                ph_leak_lang = [best_base_lang[i] for i in ph_idx]
            else:
                ph_z_leak = np.zeros(n_ph)
                ph_z_ent = np.zeros(n_ph)
                ph_leak_lang = [""] * n_ph

            # Composite OOV z-score per phone: frozen-base foreign leak + Luke entropy + IPA phonotactic surprisal
            ph_z = 0.45 * ph_z_leak + 0.35 * ph_z_ent + 0.20 * ph_z_surp
            # Smooth over 3-phone window to extract crisp word-sized spans
            if len(ph_z) >= 3:
                ph_z_smooth = np.convolve(ph_z, np.ones(3) / 3.0, mode="same")
            else:
                ph_z_smooth = ph_z

            # Extract contiguous flagged spans (z >= 1.0, len >= 2 phones)
            spans: list[dict[str, Any]] = []
            i = 0
            while i < len(ph_z_smooth):
                if ph_z_smooth[i] >= 1.0:
                    j = i
                    while j < len(ph_z_smooth) and ph_z_smooth[j] >= 0.75:
                        j += 1
                    if j - i >= 2:
                        seg_langs = [ph_leak_lang[k] for k in range(i, j) if ph_leak_lang[k]]
                        dom_lang = Counter(seg_langs).most_common(1)[0][0] if seg_langs else top3_nn[0]
                        spans.append(
                            {
                                "start_phone": int(i),
                                "end_phone": int(j),
                                "start_frac": round(i / n_ph, 4),
                                "end_frac": round(j / n_ph, 4),
                                "ipa_segment": " ".join(phones[i:j]),
                                "peak_z": round(float(np.max(ph_z_smooth[i:j])), 3),
                                "mean_leak_z": round(float(np.mean(ph_z_leak[i:j])), 3),
                                "leaked_train_lang": dom_lang,
                            }
                        )
                    i = j
                else:
                    i += 1

            # Ground-truth unseen-in-Luke English concepts in this verse
            src_content = [w for w in tokenize_english_words(eng_txt) if w not in STOPWORDS and len(w) >= 3]
            unseen_src = sorted({w for w in src_content if w not in luke_eng_vocab})

            preds_out.append(
                {
                    "vref": vr,
                    "book": gt_row["book"],
                    "chapter": gt_row["chapter"],
                    "english_text": eng_txt,
                    "gold_target_text": r1_row.get("gold_target_text", ""),
                    "gt_ipa": gt_row["ipa"],
                    "pred_ipa": pred_ipa,
                    "unseen_source_words": unseen_src,
                    "has_unseen_oov": len(unseen_src) > 0,
                    "mean_nll": round(float(-np.mean(lp_luke)) if len(lp_luke) else 0.0, 4),
                    "mean_entropy": round(float(np.mean(ent_luke)) if len(ent_luke) else 0.0, 4),
                    "mean_leak_delta": round(float(np.mean(leak_delta)) if len(leak_delta) else 0.0, 4),
                    "max_oov_z": round(float(np.max(ph_z_smooth)) if len(ph_z_smooth) else 0.0, 4),
                    "p90_oov_z": round(float(np.percentile(ph_z_smooth, 90)) if len(ph_z_smooth) else 0.0, 4),
                    "flagged_spans": spans,
                    "phone_z_scores": [round(float(x), 3) for x in ph_z_smooth.tolist()],
                    "is_showcase": bool(r1_row.get("saved_gen_wav")),
                    "run1_gen_wav": r1_row.get("saved_gen_wav", ""),
                    "run1_gt_wav": r1_row.get("saved_gt_wav", ""),
                    "run1_chrf_vs_gt_audio": r1_row.get("chrf_vs_gt_audio"),
                    "run1_mms_gen_text": r1_row.get("mms_gen_target_text", ""),
                }
            )
            if (idx + 1) % 30 == 0 or (idx + 1) == len(eval_vrefs):
                print(f"    [{iso}] {idx+1}/{len(eval_vrefs)} done ({time.time()-t_gen:.1f}s)", flush=True)

        # Compute OOV Presence AUROC (does our frozen-base contrastive detector separate OOV vs in-Luke verses?)
        y_oov = [1 if r["has_unseen_oov"] else 0 for r in preds_out]
        auroc_max_z = roc_auc_score(y_oov, [r["max_oov_z"] for r in preds_out]) if len(set(y_oov)) == 2 else 0.5
        auroc_leak = roc_auc_score(y_oov, [r["mean_leak_delta"] for r in preds_out]) if len(set(y_oov)) == 2 else 0.5
        auroc_ent = roc_auc_score(y_oov, [r["mean_entropy"] for r in preds_out]) if len(set(y_oov)) == 2 else 0.5

        mrk_nll = [r["mean_nll"] for r in preds_out if r["book"] == "MRK"]
        ep_nll = [r["mean_nll"] for r in preds_out if r["book"] in ("ROM", "HEB")]
        lang_summary = {
            "iso3": iso,
            "language": hspec["language"],
            "expected_neighbor": hspec["expected_neighbor"],
            "discovered_ipa_neighbors": nn_ranked[:5],
            "luke_train_verses": len(luke_rows),
            "eval_verses": len(preds_out),
            "mrk_mean_nll": round(float(np.mean(mrk_nll)) if mrk_nll else 0.0, 4),
            "rom_heb_mean_nll": round(float(np.mean(ep_nll)) if ep_nll else 0.0, 4),
            "oov_presence_auroc_max_z": round(float(auroc_max_z), 4),
            "oov_presence_auroc_leak": round(float(auroc_leak), 4),
            "oov_presence_auroc_ent": round(float(auroc_ent), 4),
            "cal_stats": cal_stats,
        }
        summary_out["languages"][iso] = lang_summary
        print(f"  [Summary {iso}] {json.dumps(lang_summary, indent=2)}", flush=True)

        (args.out_dir / f"d1_predictions_{iso}.json").write_text(
            json.dumps({"summary": lang_summary, "verses": preds_out}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        # Clean up target adapter before next language to keep VRAM crisp
        model.set_adapter("base_20lang")
        model.delete_adapter(target_adapter)
        model.config.use_cache = False
        torch.cuda.empty_cache()

    (args.out_dir / "d1_qwen_summary.json").write_text(json.dumps(summary_out, indent=2), encoding="utf-8")
    print(f"\n[D1-Qwen] COMPLETE -> {args.out_dir / 'd1_qwen_summary.json'}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
