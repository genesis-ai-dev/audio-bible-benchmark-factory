"""Stage 3: Automatic Waveform Foreign-Vocab Detection (Frozen-Base Contrastive Leak +
Luke-Calibrated Z-Scores + Cross-Attention Source Attribution) and Independent MMS-1B-all Verification.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.nn.functional as F
import torchaudio
from models import (
    BOS_UNIT,
    EOS_UNIT,
    MIMI_VOCAB,
    AcousticRefiner,
    EnglishWordVocab,
    SemanticS2UTModel,
    tokenize_english_words,
)
from transformers import AutoProcessor, MimiModel, Wav2Vec2ForCTC

from audiofactory.config import FactoryConfig
from audiofactory.metrics import cer, chrf, language_clustered_bootstrap

STOPWORDS = frozenset(
    {
        "the", "and", "of", "to", "in", "a", "that", "is", "for", "it", "with", "as", "was",
        "be", "by", "on", "not", "this", "but", "from", "or", "at", "are", "an", "so", "if",
        "they", "he", "him", "his", "you", "your", "we", "us", "our", "i", "me", "my", "who",
        "which", "their", "them", "she", "her", "all", "will", "have", "has", "had", "were",
        "been", "do", "does", "did", "when", "then", "into", "out", "up", "about", "what",
        "there", "one", "no", "also", "now", "shall", "unto", "upon", "said", "saying",
    }
)


class UnitBigramLM:
    """Fast Laplace-smoothed Mimi RVQ[0] bigram LM fit strictly on a language's Luke audio units."""

    def __init__(self, verses: list[dict[str, Any]], alpha: float = 0.25) -> None:
        self.alpha = alpha
        self.unigram = np.zeros(MIMI_VOCAB, dtype=np.float64)
        self.bigram: dict[int, Counter[int]] = defaultdict(Counter)
        self.bigram_tot = np.zeros(MIMI_VOCAB, dtype=np.float64)
        for v in verses:
            q0 = [int(u) for u in v["codes"][0] if 0 <= int(u) < MIMI_VOCAB]
            for i, u in enumerate(q0):
                self.unigram[u] += 1.0
                if i > 0:
                    prev = q0[i - 1]
                    self.bigram[prev][u] += 1.0
                    self.bigram_tot[prev] += 1.0
        self.total = float(self.unigram.sum())

    def surprisal(self, units: list[int]) -> list[float]:
        out: list[float] = []
        for i, u in enumerate(units):
            if not (0 <= u < MIMI_VOCAB):
                out.append(0.0)
                continue
            p_uni = (self.unigram[u] + self.alpha) / (self.total + self.alpha * MIMI_VOCAB)
            if i == 0:
                p = p_uni
            else:
                prev = units[i - 1]
                if 0 <= prev < MIMI_VOCAB and self.bigram_tot[prev] > 0:
                    c = self.bigram[prev].get(u, 0)
                    p_bi = (c + self.alpha) / (self.bigram_tot[prev] + self.alpha * MIMI_VOCAB)
                    p = 0.75 * p_bi + 0.25 * p_uni
                else:
                    p = p_uni
            out.append(float(-math.log(max(p, 1e-12))))
        return out


def compute_auroc(labels: list[int], scores: list[float]) -> float:
    pos = [s for y, s in zip(labels, scores) if y == 1]
    neg = [s for y, s in zip(labels, scores) if y == 0]
    if not pos or not neg:
        return 0.5
    wins = 0.0
    for p in pos:
        for n in neg:
            if p > n:
                wins += 1.0
            elif p == n:
                wins += 0.5
    return wins / (len(pos) * len(neg))


@torch.no_grad()
def contrastive_foreign_leak_vs_base(
    ft_model: SemanticS2UTModel,
    base_model: SemanticS2UTModel,
    src_ids_1d: list[int],
    gen_units: list[int],
    new_lang_id: int,
    train_lang_ids: list[int],
    id_to_iso: dict[int, str],
) -> tuple[list[float], list[str], list[float]]:
    """Compare logP_ft(u_t | H, lang_new) against FROZEN 20-language base model max_{j} logP_base(u_t | H, lang_j).

    Because `base_model` never saw `lang_new`, clean target-language spans score strongly negative
    (ft >> base), whereas foreign training-language drop-ins spike positive and reveal which
    exact training language j* leaked!
    """
    if not gen_units:
        return [], [], []

    src = torch.tensor(src_ids_1d, dtype=torch.long, device="cuda").unsqueeze(0)
    tgt_in_1 = torch.tensor([BOS_UNIT] + gen_units[:-1], dtype=torch.long, device="cuda").unsqueeze(0)
    tgt_out = torch.tensor(gen_units, dtype=torch.long, device="cuda")

    # 1. Target-language probability under Luke-adapted ft_model
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        ft_logits, _ = ft_model(src, tgt_in_1, torch.tensor([new_lang_id], device="cuda"), return_cross_attn=False)
    ft_lp = F.log_softmax(ft_logits[0].float(), dim=-1).gather(1, tgt_out.unsqueeze(1)).squeeze(1)  # [T]

    # 2. All 20 training languages' probabilities under FROZEN base_model in one batched pass
    B = len(train_lang_ids)
    b_mem, b_pad = base_model.encode(src)
    b_mem = b_mem.expand(B, -1, -1)
    b_pad = b_pad.expand(B, -1)
    b_tin = tgt_in_1.expand(B, -1)
    b_lids = torch.tensor(train_lang_ids, dtype=torch.long, device="cuda")

    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        b_logits, _ = base_model.decode(b_tin, b_mem, b_pad, b_lids, return_cross_attn=False)
    b_lp = F.log_softmax(b_logits.float(), dim=-1).gather(2, tgt_out.view(1, -1, 1).expand(B, -1, 1)).squeeze(2)  # [20, T]

    max_tr_lp, argmax_tr = b_lp.max(dim=0)  # [T]
    delta = (max_tr_lp - ft_lp).cpu().tolist()
    top_isos = [id_to_iso[train_lang_ids[int(i)]] for i in argmax_tr.cpu().tolist()]
    new_nll = (-ft_lp).cpu().tolist()
    return delta, top_isos, new_nll


def extract_calibrated_flagged_spans(
    *,
    leak_delta: list[float],
    top_train_isos: list[str],
    luke_surprisal: list[float],
    entropies: list[float],
    cross_attn_words: np.ndarray,  # [T, L_words]
    eng_words: list[str],
    luke_eng_vocab: set[str],
    cal_stats: dict[str, tuple[float, float]],
    frame_rate: float = 12.5,
    window: int = 5,
    z_thresh: float = 1.15,
) -> tuple[list[float], list[dict[str, Any]], dict[str, list[float]]]:
    """Self-calibrated per-frame OOV/foreign-leak detector (normalized strictly on Luke distribution)."""
    T = len(leak_delta)
    if T == 0:
        return [], [], {}

    ld = np.asarray(leak_delta, dtype=np.float64)
    ls = np.asarray(luke_surprisal, dtype=np.float64)
    en = np.asarray(entropies, dtype=np.float64)

    def _z(arr: np.ndarray, key: str) -> np.ndarray:
        mu, sd = cal_stats[key]
        return (arr - mu) / max(sd, 0.15)

    z_ld = _z(ld, "leak")
    z_ls = _z(ls, "surp")
    z_en = _z(en, "ent")

    # Purely acoustic/model-internal fused z-score (ZERO target text AND zero source OOV cheating!)
    fused = 0.50 * z_ld + 0.25 * z_ls + 0.25 * z_en
    kernel = np.ones(min(window, T), dtype=np.float64) / min(window, T)
    smooth = np.convolve(fused, kernel, mode="same")

    # Map every frame to its cross-attended English source word
    L_w = len(eng_words)
    frame_src_words: list[str] = []
    word_scores: dict[str, list[float]] = defaultdict(list)
    for t in range(T):
        if L_w > 0 and cross_attn_words.shape[1] >= L_w:
            w_idx = int(np.argmax(cross_attn_words[t, :L_w]))
            w = eng_words[w_idx]
            frame_src_words.append(w)
            if w and w not in STOPWORDS and len(w) >= 3:
                word_scores[w].append(float(smooth[t]))
        else:
            frame_src_words.append("")

    spans: list[dict[str, Any]] = []
    in_span = False
    s_start = 0
    for t in range(T + 1):
        flagged = (t < T) and (smooth[t] >= z_thresh)
        if flagged and not in_span:
            in_span = True
            s_start = t
        elif not flagged and in_span:
            in_span = False
            if t - s_start >= 3:  # >= 240 ms contiguous span
                seg_isos = top_train_isos[s_start:t]
                seg_words = [w for w in frame_src_words[s_start:t] if w and w not in STOPWORDS and len(w) >= 3]
                dom_iso = Counter(seg_isos).most_common(1)[0][0] if seg_isos else "?"
                dom_word = Counter(seg_words).most_common(1)[0][0] if seg_words else (
                    frame_src_words[s_start] if frame_src_words[s_start] else ""
                )
                spans.append(
                    {
                        "start_frame": s_start,
                        "end_frame": t,
                        "start_s": round(s_start / frame_rate, 3),
                        "end_s": round(t / frame_rate, 3),
                        "leaked_train_lang": dom_iso,
                        "source_word": dom_word,
                        "source_word_oov_in_luke": bool(dom_word and dom_word not in luke_eng_vocab),
                        "mean_leak_delta": round(float(np.mean(ld[s_start:t])), 3),
                        "mean_luke_surprisal": round(float(np.mean(ls[s_start:t])), 3),
                        "mean_entropy": round(float(np.mean(en[s_start:t])), 3),
                        "score": round(float(np.mean(smooth[s_start:t])), 3),
                    }
                )

    return [round(float(x), 4) for x in smooth], spans, word_scores


@torch.no_grad()
def synthesize_wav_from_q0(
    q0_list: list[int],
    refiner: AcousticRefiner,
    spk_emb: torch.Tensor,
    mimi: MimiModel,
) -> np.ndarray:
    q0 = torch.tensor(q0_list, dtype=torch.long, device="cuda").unsqueeze(0)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16):
        q1_7_logits = refiner(q0, spk_emb)
    q1_7 = q1_7_logits.argmax(dim=-1)
    codes = torch.cat([q0.unsqueeze(1), q1_7], dim=1)
    return mimi.decode(codes).audio_values.squeeze().float().cpu().numpy()


class MMSVerifier:
    def __init__(self, initial_iso: str) -> None:
        self.processor = AutoProcessor.from_pretrained("facebook/mms-1b-all", target_lang=initial_iso)
        self.model = Wav2Vec2ForCTC.from_pretrained(
            "facebook/mms-1b-all", target_lang=initial_iso, ignore_mismatched_sizes=True
        ).cuda().eval()
        self.current_iso = initial_iso
        self.resampler = torchaudio.transforms.Resample(24000, 16000)

    def switch_lang(self, iso: str) -> None:
        if iso == self.current_iso:
            return
        self.processor.tokenizer.set_target_lang(iso)
        self.model.load_adapter(iso)
        self.current_iso = iso

    @torch.no_grad()
    def transcribe_batch(self, wavs_24k: list[np.ndarray], iso: str) -> list[dict[str, Any]]:
        self.switch_lang(iso)
        results: list[dict[str, Any]] = []
        for w24 in wavs_24k:
            w16 = self.resampler(torch.from_numpy(w24).float()).numpy()
            inp = self.processor(w16, sampling_rate=16000, return_tensors="pt")
            logits = self.model(inp.input_values.cuda()).logits
            probs = F.softmax(logits.float(), dim=-1)
            max_p, ids = probs.max(dim=-1)
            text = self.processor.batch_decode(ids)[0].strip()
            blank_id = self.processor.tokenizer.pad_token_id
            non_blank = ids[0] != blank_id
            conf = float(max_p[0][non_blank].mean().item()) if bool(non_blank.any()) else 0.0
            results.append({"text": text, "mean_conf": round(conf, 4)})
        return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=str, default="experiments/s2ut-oov-golden-path/panel_20plus4.json")
    ap.add_argument("--asr-per-book", type=int, default=25)
    ap.add_argument("--save-audio-examples", type=int, default=8)
    args = ap.parse_args()

    cfg = FactoryConfig.load()
    os.environ.setdefault("HF_HOME", str(cfg.data_dir / "hf-cache"))
    cache_dir = cfg.data_dir / "s2ut_mimi_cache"
    ckpt_dir = cfg.data_dir / "s2ut_checkpoints"
    out_dir = cfg.data_dir / "s2ut_stage3_results"
    out_dir.mkdir(parents=True, exist_ok=True)

    panel = json.loads(Path(args.panel).read_text(encoding="utf-8"))
    base_ck = torch.load(ckpt_dir / "s2ut_base_20lang.pt", weights_only=False)
    vocab = EnglishWordVocab.from_dict(base_ck["vocab"])
    lang_to_id: dict[str, int] = base_ck["lang_to_id"]
    id_to_iso = {v: k for k, v in lang_to_id.items()}
    train_lang_ids = sorted(id_to_iso.keys())

    base_model = SemanticS2UTModel(**base_ck["model_config"]).cuda().eval()
    base_model.load_state_dict(base_ck["state_dict"])

    eng_data = torch.load(cache_dir / f"{panel['english_anchor']['fileset_id']}.pt", weights_only=False)
    eng_by_vref = {v["vref"]: v for v in eng_data["verses"]}
    eng_encoded = {vref: vocab.encode_verse(v["text"], v["codes"][0].tolist()) for vref, v in eng_by_vref.items()}

    luke_eng_vocab: set[str] = set()
    for v in eng_by_vref.values():
        if v["book"] == "LUK":
            luke_eng_vocab.update(tokenize_english_words(v["text"]))
    print(f"[Stage 3 v2] Luke English vocab={len(luke_eng_vocab)} | Loading Mimi + MMS-1B-all...", flush=True)

    mimi = MimiModel.from_pretrained("kyutai/mimi").cuda().eval()
    mms = MMSVerifier(panel["heldout_languages"][0]["iso3"])

    eval_books = ("MRK", "ACT", "ROM", "HEB")
    global_results: dict[str, Any] = {}

    for hspec in panel["heldout_languages"]:
        iso = hspec["iso3"]
        fs_id = hspec["fileset_id"]
        t0 = time.time()
        print(f"\n[Stage 3 v2] === Evaluating {iso} ({hspec['language']}) ===", flush=True)

        ft_ck = torch.load(ckpt_dir / f"s2ut_luke_{iso}.pt", weights_only=False)
        ft_model = SemanticS2UTModel(**ft_ck["model_config"]).cuda().eval()
        ft_model.load_state_dict(ft_ck["state_dict"])
        refiner = AcousticRefiner(**ft_ck["refiner_config"]).cuda().eval()
        refiner.load_state_dict(ft_ck["refiner_state_dict"])
        new_lid = int(ft_ck["new_lang_id"])
        spk_emb = refiner.compute_speaker_embedding(ft_ck["ref_spk_codes"].unsqueeze(0).cuda())

        lang_data = torch.load(cache_dir / f"{fs_id}.pt", weights_only=False)
        luke_verses = [v for v in lang_data["verses"] if v["book"] == "LUK" and v["vref"] in eng_encoded and not v.get("is_anomalous")]
        luke_lm = UnitBigramLM(luke_verses)

        # 1. Self-calibrate detector mean/std strictly on 40 Luke verses (zero leakage!)
        cal_leak, cal_surp, cal_ent = [], [], []
        for lv in luke_verses[:: max(1, len(luke_verses) // 40)][:40]:
            src_ids, _ = eng_encoded[lv["vref"]]
            src_t = torch.tensor(src_ids, dtype=torch.long, device="cuda").unsqueeze(0)
            lid_t = torch.tensor([new_lid], dtype=torch.long, device="cuda")
            gen = ft_model.generate(src_t, lid_t, max_len=160, min_len=8, repetition_penalty=1.14)
            ru = gen["units"][0].cpu().tolist()
            if EOS_UNIT in ru:
                ru = ru[: ru.index(EOS_UNIT)]
            gu = [u for u in ru if 0 <= u < MIMI_VOCAB]
            if len(gu) < 4:
                continue
            ld, _, _ = contrastive_foreign_leak_vs_base(ft_model, base_model, src_ids, gu, new_lid, train_lang_ids, id_to_iso)
            ls = luke_lm.surprisal(gu)
            en = gen["entropies"][0][: len(gu)].cpu().tolist()
            cal_leak.extend(ld)
            cal_surp.extend(ls)
            cal_ent.extend(en)

        cal_stats = {
            "leak": (float(np.mean(cal_leak)), float(np.std(cal_leak))),
            "surp": (float(np.mean(cal_surp)), float(np.std(cal_surp))),
            "ent": (float(np.mean(cal_ent)), float(np.std(cal_ent))),
        }
        print(f"  Luke calibration (mu, sd): leak={tuple(round(x,3) for x in cal_stats['leak'])}, surp={tuple(round(x,3) for x in cal_stats['surp'])}, ent={tuple(round(x,3) for x in cal_stats['ent'])}", flush=True)

        # 2. Full book-level teacher-forced CE + cross-attention per-word surprise across ALL held-out verses
        by_book: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for v in lang_data["verses"]:
            if v["book"] in eval_books and v["vref"] in eng_encoded and not v.get("is_anomalous"):
                by_book[v["book"]].append(v)

        book_tf_ce: dict[str, list[float]] = defaultdict(list)
        book_oov_frac: dict[str, list[float]] = defaultdict(list)
        tf_word_nll: dict[str, list[float]] = defaultdict(list)

        for bk in eval_books:
            for v in by_book[bk]:
                src_ids, eng_words = eng_encoded[v["vref"]]
                content_words = [w for w in eng_words if w not in STOPWORDS and len(w) >= 3]
                oov_words = [w for w in content_words if w not in luke_eng_vocab]
                book_oov_frac[bk].append(len(oov_words) / max(1, len(content_words)))

                q0_gt = [int(u) for u in v["codes"][0][:235]]
                if len(q0_gt) < 4:
                    continue
                src_t = torch.tensor(src_ids, dtype=torch.long, device="cuda").unsqueeze(0)
                tin = torch.tensor([BOS_UNIT] + q0_gt[:-1], dtype=torch.long, device="cuda").unsqueeze(0)
                tout = torch.tensor(q0_gt, dtype=torch.long, device="cuda")
                lid_t = torch.tensor([new_lid], dtype=torch.long, device="cuda")
                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, attns = ft_model(src_t, tin, lid_t, return_cross_attn=True)
                per_tok_nll = F.cross_entropy(lg[0].float(), tout, reduction="none").cpu().numpy()
                book_tf_ce[bk].append(float(per_tok_nll.mean()))
                # Attribute per-frame NLL to cross-attended English source word
                ca = torch.stack(attns[-2:], dim=0).mean(dim=0)[0, :, : len(eng_words)].float().cpu().numpy()
                if len(eng_words) > 0 and ca.shape[1] == len(eng_words):
                    top_w_idx = ca.argmax(axis=1)
                    for t_i, wi in enumerate(top_w_idx):
                        w = eng_words[int(wi)]
                        if w not in STOPWORDS and len(w) >= 3:
                            tf_word_nll[w].append(float(per_tok_nll[t_i]))

        # Check OOV vs In-Luke word NLL separation on real held-out audio!
        in_luke_nlls = [float(np.mean(vals)) for w, vals in tf_word_nll.items() if w in luke_eng_vocab and len(vals) >= 3]
        oov_word_nlls = [float(np.mean(vals)) for w, vals in tf_word_nll.items() if w not in luke_eng_vocab and len(vals) >= 3]
        word_level_oov_auroc = compute_auroc(
            [0] * len(in_luke_nlls) + [1] * len(oov_word_nlls),
            in_luke_nlls + oov_word_nlls,
        )

        # 3. Autoregressive generation + calibrated waveform OOV flagging + MMS-1B-all ASR verification
        sampled_verses: list[dict[str, Any]] = []
        for bk in eval_books:
            pool = by_book[bk]
            step = max(1, len(pool) // args.asr_per_book)
            sampled_verses.extend(pool[::step][: args.asr_per_book])

        wavs_gen: list[np.ndarray] = []
        wavs_gt_mimi: list[np.ndarray] = []
        meta_gen: list[dict[str, Any]] = []
        flagged_word_counts: Counter[str] = Counter()
        leak_lang_counts: Counter[str] = Counter()

        for v in sampled_verses:
            vref = v["vref"]
            src_ids, eng_words = eng_encoded[vref]
            src_t = torch.tensor(src_ids, dtype=torch.long, device="cuda").unsqueeze(0)
            lid_t = torch.tensor([new_lid], dtype=torch.long, device="cuda")

            gen = ft_model.generate(src_t, lid_t, max_len=200, min_len=8, repetition_penalty=1.14)
            raw_u = gen["units"][0].cpu().tolist()
            if EOS_UNIT in raw_u:
                raw_u = raw_u[: raw_u.index(EOS_UNIT)]
            gen_u = [u for u in raw_u if 0 <= u < MIMI_VOCAB]
            if len(gen_u) < 4:
                gen_u = [0, 0, 0, 0]

            ent = gen["entropies"][0][: len(gen_u)].cpu().tolist()
            ca = gen["cross_attn"][0][: len(gen_u), : len(eng_words)].float().cpu().numpy()

            leak_delta, top_tr_isos, _new_nll = contrastive_foreign_leak_vs_base(
                ft_model, base_model, src_ids, gen_u, new_lid, train_lang_ids, id_to_iso
            )
            luke_surp = luke_lm.surprisal(gen_u)
            frame_scores, spans, _ = extract_calibrated_flagged_spans(
                leak_delta=leak_delta,
                top_train_isos=top_tr_isos,
                luke_surprisal=luke_surp,
                entropies=ent,
                cross_attn_words=ca,
                eng_words=eng_words,
                luke_eng_vocab=luke_eng_vocab,
                cal_stats=cal_stats,
                z_thresh=1.15,
            )

            for sp in spans:
                leak_lang_counts[sp["leaked_train_lang"]] += 1
                if sp["source_word"]:
                    flagged_word_counts[sp["source_word"]] += 1

            wav_pred = synthesize_wav_from_q0(gen_u, refiner, spk_emb, mimi)
            gt_codes = torch.from_numpy(v["codes"].astype(np.int64)).unsqueeze(0).cuda()
            with torch.no_grad():
                wav_gt = mimi.decode(gt_codes).audio_values.squeeze().float().cpu().numpy()

            content_words = [w for w in eng_words if w not in STOPWORDS and len(w) >= 3]
            oov_words = sorted({w for w in content_words if w not in luke_eng_vocab})

            wavs_gen.append(wav_pred)
            wavs_gt_mimi.append(wav_gt)
            meta_gen.append(
                {
                    "vref": vref,
                    "book": v["book"],
                    "chapter": v["chapter"],
                    "verse": v["verse"],
                    "english_text": eng_by_vref[vref]["text"],
                    "gold_target_text": v["text"],
                    "true_oov_source_words": oov_words,
                    "has_oov_source_word": len(oov_words) > 0,
                    "gen_duration_s": round(len(wav_pred) / 24000.0, 3),
                    "gt_duration_s": v["duration_s"],
                    "mean_leak_delta": round(float(np.mean(leak_delta)), 4),
                    "max_leak_delta": round(float(np.max(leak_delta)), 4),
                    "frac_frames_foreign_preferred": round(float(np.mean([d > 0.0 for d in leak_delta])), 4),
                    "mean_luke_surprisal": round(float(np.mean(luke_surp)), 4),
                    "mean_entropy": round(float(np.mean(ent)), 4),
                    "verse_oov_flag_score": round(float(np.max(frame_scores)) if frame_scores else 0.0, 4),
                    "mean_oov_flag_score": round(float(np.mean(frame_scores)) if frame_scores else 0.0, 4),
                    "frame_oov_scores": frame_scores,
                    "flagged_spans": spans,
                }
            )

        top_leaker_iso = leak_lang_counts.most_common(1)[0][0] if leak_lang_counts else ft_ck["acoustic_nearest_neighbors"][0][0]
        asr_gen_tgt = mms.transcribe_batch(wavs_gen, iso)
        asr_gt_tgt = mms.transcribe_batch(wavs_gt_mimi, iso)
        asr_gen_foreign = mms.transcribe_batch(wavs_gen, top_leaker_iso)

        verse_records = []
        for i, rec in enumerate(meta_gen):
            rec["mms_gen_target_text"] = asr_gen_tgt[i]["text"]
            rec["mms_gen_target_conf"] = asr_gen_tgt[i]["mean_conf"]
            rec["mms_gt_mimi_text"] = asr_gt_tgt[i]["text"]
            rec["mms_gen_foreign_lang"] = top_leaker_iso
            rec["mms_gen_foreign_text"] = asr_gen_foreign[i]["text"]
            rec["mms_gen_foreign_conf"] = asr_gen_foreign[i]["mean_conf"]
            rec["gen_chrf"] = round(chrf(rec["gold_target_text"], rec["mms_gen_target_text"]), 2)
            rec["gt_mimi_chrf"] = round(chrf(rec["gold_target_text"], rec["mms_gt_mimi_text"]), 2)
            rec["gen_cer"] = round(cer(rec["gold_target_text"], rec["mms_gen_target_text"]), 4)
            rec["gt_mimi_cer"] = round(cer(rec["gold_target_text"], rec["mms_gt_mimi_text"]), 4)
            verse_records.append(rec)

        wav_out_dir = out_dir / "audio_examples" / iso
        wav_out_dir.mkdir(parents=True, exist_ok=True)
        mrk_idxs = sorted(
            [i for i, r in enumerate(verse_records) if r["book"] == "MRK"],
            key=lambda i: verse_records[i]["gen_chrf"],
            reverse=True,
        )[:2]
        oov_idxs = sorted(
            [i for i, r in enumerate(verse_records) if r["book"] in ("ROM", "HEB", "ACT")],
            key=lambda i: (len(verse_records[i]["flagged_spans"]), verse_records[i]["verse_oov_flag_score"]),
            reverse=True,
        )[: max(1, args.save_audio_examples - 2)]
        for idx in mrk_idxs + oov_idxs:
            rec = verse_records[idx]
            slug = rec["vref"].replace(" ", "_").replace(":", "_")
            wf = wav_out_dir / f"{slug}_gen.wav"
            sf.write(wf, wavs_gen[idx], 24000)
            gf = wav_out_dir / f"{slug}_gt.wav"
            sf.write(gf, wavs_gt_mimi[idx], 24000)
            rec["saved_gen_wav"] = str(wf)
            rec["saved_gt_wav"] = str(gf)

        y_has_oov = [1 if r["has_oov_source_word"] else 0 for r in verse_records]
        s_leak = [r["max_leak_delta"] for r in verse_records]
        s_flag_max = [r["verse_oov_flag_score"] for r in verse_records]
        s_flag_mean = [r["mean_oov_flag_score"] for r in verse_records]
        med_chrf = float(np.median([r["gen_chrf"] for r in verse_records]))
        y_poor = [1 if r["gen_chrf"] < med_chrf else 0 for r in verse_records]

        per_book_summary = {}
        for bk in eval_books:
            sub = [r for r in verse_records if r["book"] == bk]
            per_book_summary[bk] = {
                "n_tf": len(book_tf_ce[bk]),
                "mean_tf_ce": round(float(np.mean(book_tf_ce[bk])), 4) if book_tf_ce[bk] else None,
                "mean_src_oov_frac": round(float(np.mean(book_oov_frac[bk])), 4) if book_oov_frac[bk] else None,
                "n_gen": len(sub),
                "mean_gen_chrf": round(float(np.mean([r["gen_chrf"] for r in sub])), 2) if sub else None,
                "mean_gt_mimi_chrf": round(float(np.mean([r["gt_mimi_chrf"] for r in sub])), 2) if sub else None,
                "mean_foreign_frame_frac": round(float(np.mean([r["frac_frames_foreign_preferred"] for r in sub])), 4) if sub else None,
                "mean_flagged_spans_per_verse": round(float(np.mean([len(r["flagged_spans"]) for r in sub])), 2) if sub else None,
            }

        # Top highest-surprise OOV source words across ALL held-out books via cross-attention!
        top_oov_nll_words = sorted(
            [
                (round(float(np.mean(vals)), 3), len(vals), w)
                for w, vals in tf_word_nll.items()
                if w not in luke_eng_vocab and len(vals) >= 4
            ],
            reverse=True,
        )[:30]

        lang_summary = {
            "iso3": iso,
            "language": hspec["language"],
            "family": hspec["family"],
            "acoustic_nearest_neighbors": ft_ck["acoustic_nearest_neighbors"][:3],
            "top_leaked_training_languages": leak_lang_counts.most_common(5),
            "top_flagged_oov_source_words": flagged_word_counts.most_common(25),
            "top_cross_attn_surprise_oov_words": [{"word": w, "mean_nll": nll, "frames": cnt} for nll, cnt, w in top_oov_nll_words],
            "word_level_oov_nll_auroc": round(word_level_oov_auroc, 4),
            "in_luke_word_mean_nll": round(float(np.mean(in_luke_nlls)), 4) if in_luke_nlls else None,
            "oov_word_mean_nll": round(float(np.mean(oov_word_nlls)), 4) if oov_word_nlls else None,
            "detector_auroc_oov_presence_leak": round(compute_auroc(y_has_oov, s_leak), 4),
            "detector_auroc_oov_presence_fused_max": round(compute_auroc(y_has_oov, s_flag_max), 4),
            "detector_auroc_oov_presence_fused_mean": round(compute_auroc(y_has_oov, s_flag_mean), 4),
            "detector_auroc_poor_quality_fused": round(compute_auroc(y_poor, s_flag_mean), 4),
            "per_book": per_book_summary,
            "elapsed_s": round(time.time() - t0, 1),
        }
        global_results[iso] = lang_summary

        (out_dir / f"eval_{iso}.json").write_text(
            json.dumps({"summary": lang_summary, "verses": verse_records}, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )
        print(json.dumps({k: v for k, v in lang_summary.items() if k != "top_cross_attn_surprise_oov_words"}, indent=2), flush=True)

    auroc_oov_by_lang = {iso: [res["detector_auroc_oov_presence_fused_mean"]] for iso, res in global_results.items()}
    auroc_word_by_lang = {iso: [res["word_level_oov_nll_auroc"]] for iso, res in global_results.items()}
    auroc_qual_by_lang = {iso: [res["detector_auroc_poor_quality_fused"]] for iso, res in global_results.items()}

    overall = {
        "auroc_oov_presence_clustered": language_clustered_bootstrap(auroc_oov_by_lang, seed=42),
        "auroc_word_oov_nll_clustered": language_clustered_bootstrap(auroc_word_by_lang, seed=42),
        "auroc_poor_quality_clustered": language_clustered_bootstrap(auroc_qual_by_lang, seed=42),
        "per_language": global_results,
    }
    (out_dir / "stage3_summary.json").write_text(json.dumps(overall, indent=2, ensure_ascii=False), encoding="utf-8")
    print("\n=== STAGE 3 v2 COMPLETE ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
