"""Stage 2: Pretrain Multilingual Semantic S2UT + Acoustic Refiner on 20 Audio Bibles,
then fine-tune ONLY on the Book of Luke (LUK) for 4 completely held-out unseen languages.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from models import (
    BOS_UNIT,
    EOS_UNIT,
    MIMI_VOCAB,
    PAD_UNIT,
    SRC_PAD,
    AcousticRefiner,
    EnglishWordVocab,
    SemanticS2UTModel,
)
from torch.utils.data import DataLoader, Dataset

from audiofactory.config import FactoryConfig


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def load_language_cache(cache_dir: Path, fileset_id: str) -> dict[str, dict[str, Any]]:
    data = torch.load(cache_dir / f"{fileset_id}.pt", weights_only=False)
    by_vref: dict[str, dict[str, Any]] = {}
    for v in data["verses"]:
        by_vref[v["vref"]] = v
    return by_vref


def build_unit_unigram_profile(verses: list[dict[str, Any]]) -> np.ndarray:
    """Compute normalized Mimi RVQ[0] unit distribution for zero-metadata nearest-language discovery."""
    hist = np.ones(MIMI_VOCAB, dtype=np.float64) * 1e-3
    for v in verses:
        q0 = v["codes"][0]
        for u in q0:
            if 0 <= int(u) < MIMI_VOCAB:
                hist[int(u)] += 1.0
    hist /= hist.sum()
    return hist


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-12))


class S2UTDataset(Dataset):
    def __init__(self, samples: list[dict[str, Any]], max_tgt_len: int = 240) -> None:
        self.samples = samples
        self.max_tgt_len = max_tgt_len

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        codes = s["tgt_codes"]  # np.int16 [8, T]
        T = min(codes.shape[1], self.max_tgt_len - 1)
        return {
            "src_ids": s["src_ids"],
            "tgt_codes": codes[:, :T],
            "lang_id": s["lang_id"],
            "vref": s["vref"],
        }


def collate_s2ut(batch: list[dict[str, Any]]) -> dict[str, Any]:
    B = len(batch)
    max_s = max(len(x["src_ids"]) for x in batch)
    max_t = max(x["tgt_codes"].shape[1] for x in batch)

    src_ids = torch.full((B, max_s), SRC_PAD, dtype=torch.long)
    tgt_in = torch.full((B, max_t + 1), PAD_UNIT, dtype=torch.long)
    tgt_out = torch.full((B, max_t + 1), PAD_UNIT, dtype=torch.long)
    q0_clean = torch.full((B, max_t), PAD_UNIT, dtype=torch.long)
    q1_7 = torch.zeros((B, 7, max_t), dtype=torch.long)
    q_mask = torch.ones((B, max_t), dtype=torch.bool)
    lang_ids = torch.zeros(B, dtype=torch.long)

    for i, x in enumerate(batch):
        s = x["src_ids"]
        src_ids[i, : len(s)] = torch.tensor(s, dtype=torch.long)
        c = x["tgt_codes"]
        T = c.shape[1]
        q0 = torch.from_numpy(c[0].astype(np.int64))
        tgt_in[i, 0] = BOS_UNIT
        tgt_in[i, 1 : T + 1] = q0
        tgt_out[i, :T] = q0
        tgt_out[i, T] = EOS_UNIT
        q0_clean[i, :T] = q0
        q1_7[i, :, :T] = torch.from_numpy(c[1:8].astype(np.int64))
        q_mask[i, :T] = False
        lang_ids[i] = x["lang_id"]

    return {
        "src_ids": src_ids,
        "tgt_in": tgt_in,
        "tgt_out": tgt_out,
        "q0_clean": q0_clean,
        "q1_7": q1_7,
        "q_mask": q_mask,
        "lang_ids": lang_ids,
    }


def sample_ref_acoustic(lang_verses: list[dict[str, Any]], max_frames: int = 120) -> torch.Tensor:
    """Concatenate up to max_frames of acoustic codes RVQ[1..7] from random Luke verses of a speaker."""
    picked = random.sample(lang_verses, k=min(3, len(lang_verses)))
    chunks = [torch.from_numpy(v["codes"][1:8].astype(np.int64)) for v in picked]
    cat = torch.cat(chunks, dim=1)[:, :max_frames]
    if cat.shape[1] < max_frames:
        pad = torch.zeros((7, max_frames - cat.shape[1]), dtype=torch.long)
        cat = torch.cat([cat, pad], dim=1)
    return cat  # [7, max_frames]


def train_semantic_s2ut(
    model: SemanticS2UTModel,
    train_samples: list[dict[str, Any]],
    val_samples: list[dict[str, Any]],
    *,
    epochs: int,
    batch_size: int,
    lr: float,
    label: str,
) -> dict[str, Any]:
    loader = DataLoader(
        S2UTDataset(train_samples),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_s2ut,
    )
    val_loader = DataLoader(
        S2UTDataset(val_samples),
        batch_size=batch_size,
        shuffle=False,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_s2ut,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01, betas=(0.9, 0.98))
    total_steps = max(1, epochs * len(loader))
    warmup = min(400, max(20, total_steps // 10))

    def lr_lambda(step: int) -> float:
        if step < warmup:
            return float(step + 1) / float(warmup)
        prog = (step - warmup) / max(1, total_steps - warmup)
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=False)  # bf16 doesn't need grad scaling

    history = []
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        tr_loss, tr_tok = 0.0, 0
        for batch in loader:
            src_ids = batch["src_ids"].cuda(non_blocking=True)
            tgt_in = batch["tgt_in"].cuda(non_blocking=True)
            tgt_out = batch["tgt_out"].cuda(non_blocking=True)
            lang_ids = batch["lang_ids"].cuda(non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                logits, _ = model(src_ids, tgt_in, lang_ids, return_cross_attn=False)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    tgt_out.reshape(-1),
                    ignore_index=PAD_UNIT,
                    label_smoothing=0.05,
                )
            scaler.scale(loss).backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()

            nt = int((tgt_out != PAD_UNIT).sum().item())
            tr_loss += float(loss.item()) * nt
            tr_tok += nt

        # Validation CE
        model.eval()
        va_loss, va_tok = 0.0, 0
        with torch.no_grad():
            for batch in val_loader:
                src_ids = batch["src_ids"].cuda(non_blocking=True)
                tgt_in = batch["tgt_in"].cuda(non_blocking=True)
                tgt_out = batch["tgt_out"].cuda(non_blocking=True)
                lang_ids = batch["lang_ids"].cuda(non_blocking=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = model(src_ids, tgt_in, lang_ids, return_cross_attn=False)
                    loss = F.cross_entropy(
                        logits.reshape(-1, logits.size(-1)),
                        tgt_out.reshape(-1),
                        ignore_index=PAD_UNIT,
                    )
                nt = int((tgt_out != PAD_UNIT).sum().item())
                va_loss += float(loss.item()) * nt
                va_tok += nt

        ep_rec = {
            "epoch": ep,
            "train_ce": round(tr_loss / max(1, tr_tok), 4),
            "val_ce": round(va_loss / max(1, va_tok), 4),
            "elapsed_s": round(time.time() - t0, 1),
        }
        history.append(ep_rec)
        if ep == 1 or ep % max(1, epochs // 5) == 0 or ep == epochs:
            print(f"[{label}] ep={ep}/{epochs} train_ce={ep_rec['train_ce']} val_ce={ep_rec['val_ce']} ({ep_rec['elapsed_s']}s)", flush=True)

    return {"history": history, "final_val_ce": history[-1]["val_ce"], "elapsed_s": round(time.time() - t0, 1)}


def train_acoustic_refiner(
    refiner: AcousticRefiner,
    samples_by_lang: dict[int, list[dict[str, Any]]],
    *,
    epochs: int = 8,
    batch_size: int = 64,
    lr: float = 5e-4,
    label: str = "AcousticRefiner",
) -> dict[str, Any]:
    all_samples = [s for lst in samples_by_lang.values() for s in lst]
    loader = DataLoader(
        S2UTDataset(all_samples),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
        collate_fn=collate_s2ut,
    )
    opt = torch.optim.AdamW(refiner.parameters(), lr=lr, weight_decay=0.01)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs * len(loader)))

    # Keep raw code arrays indexed by lang_id for on-the-fly speaker prompt sampling
    verses_by_lang_raw = {lid: [{"codes": s["tgt_codes"]} for s in lst] for lid, lst in samples_by_lang.items()}
    t0 = time.time()
    last_ce = 0.0
    for ep in range(1, epochs + 1):
        refiner.train()
        tot_loss, tot_tok = 0.0, 0
        for batch in loader:
            q0 = batch["q0_clean"].cuda(non_blocking=True)
            q1_7 = batch["q1_7"].cuda(non_blocking=True)
            q_mask = batch["q_mask"].cuda(non_blocking=True)
            lids = batch["lang_ids"].tolist()
            refs = torch.stack([sample_ref_acoustic(verses_by_lang_raw[l]) for l in lids], dim=0).cuda(non_blocking=True)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                spk = refiner.compute_speaker_embedding(refs)
                logits = refiner(q0, spk)  # [B, 7, T, 2048]
                # Mask padded positions
                valid = (~q_mask).unsqueeze(1).expand(-1, 7, -1)
                loss = F.cross_entropy(logits[valid], q1_7[valid])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(refiner.parameters(), 1.0)
            opt.step()
            sched.step()
            nt = int(valid.sum().item())
            tot_loss += float(loss.item()) * nt
            tot_tok += nt
        last_ce = round(tot_loss / max(1, tot_tok), 4)
        if ep == 1 or ep % 2 == 0 or ep == epochs:
            print(f"[{label}] ep={ep}/{epochs} acoustic_ce={last_ce} ({time.time()-t0:.1f}s)", flush=True)
    return {"final_acoustic_ce": last_ce, "elapsed_s": round(time.time() - t0, 1)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--panel", type=str, default="experiments/s2ut-oov-golden-path/panel_20plus4.json")
    ap.add_argument("--pretrain-epochs", type=int, default=14)
    ap.add_argument("--refiner-epochs", type=int, default=8)
    ap.add_argument("--ft-epochs", type=int, default=18)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    set_seed(args.seed)
    cfg = FactoryConfig.load()
    cache_dir = cfg.data_dir / "s2ut_mimi_cache"
    ckpt_dir = cfg.data_dir / "s2ut_checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    panel = json.loads(Path(args.panel).read_text(encoding="utf-8"))
    eng_by_vref = load_language_cache(cache_dir, panel["english_anchor"]["fileset_id"])
    vocab = EnglishWordVocab.build([v["text"] for v in eng_by_vref.values()], min_freq=1)
    print(f"[Stage 2] English anchor verses={len(eng_by_vref)} | word vocab size={len(vocab.word_to_id)} (total src vocab={vocab.vocab_size})", flush=True)

    # Pre-encode English source verses once (words + 6.25 Hz English Mimi RVQ0)
    eng_encoded: dict[str, tuple[list[int], list[str]]] = {}
    for vref, v in eng_by_vref.items():
        eng_encoded[vref] = vocab.encode_verse(v["text"], v["codes"][0].tolist())

    # Load 20 pretraining languages
    pretrain_specs = panel["pretrain_languages"]
    lang_to_id = {spec["iso3"]: idx for idx, spec in enumerate(pretrain_specs)}
    pretrain_train: list[dict[str, Any]] = []
    pretrain_val: list[dict[str, Any]] = []
    samples_by_lang: dict[int, list[dict[str, Any]]] = defaultdict(list)
    pretrain_unit_profiles: dict[str, np.ndarray] = {}

    for spec in pretrain_specs:
        iso = spec["iso3"]
        lid = lang_to_id[iso]
        vmap = load_language_cache(cache_dir, spec["fileset_id"])
        pretrain_unit_profiles[iso] = build_unit_unigram_profile(list(vmap.values()))
        for vref, v in vmap.items():
            if vref not in eng_encoded or v.get("is_anomalous"):
                continue
            src_ids, _ = eng_encoded[vref]
            rec = {"src_ids": src_ids, "tgt_codes": v["codes"], "lang_id": lid, "vref": vref, "book": v["book"], "chapter": v["chapter"]}
            samples_by_lang[lid].append(rec)
            # Hold out 1 chapter per book for pretrain validation monitoring
            if v["chapter"] == 1 and v["book"] in ("MRK", "ROM"):
                pretrain_val.append(rec)
            else:
                pretrain_train.append(rec)

    print(f"[Stage 2] 20-language pretrain set: train={len(pretrain_train)} val={len(pretrain_val)}", flush=True)

    base_ckpt = ckpt_dir / "s2ut_base_20lang.pt"
    refiner_ckpt = ckpt_dir / "acoustic_refiner_20lang.pt"

    if base_ckpt.is_file():
        print(f"[Stage 2] Loading cached 20-lang base S2UT from {base_ckpt}", flush=True)
        ck = torch.load(base_ckpt, weights_only=False)
        model = SemanticS2UTModel(**ck["model_config"]).cuda()
        model.load_state_dict(ck["state_dict"])
        base_stats = ck["stats"]
    else:
        model = SemanticS2UTModel(
            src_vocab_size=vocab.vocab_size,
            num_langs=len(pretrain_specs),
            d_model=512,
            n_heads=8,
            enc_layers=6,
            dec_layers=6,
            d_ff=2048,
            dropout=0.1,
        ).cuda()
        n_params = sum(p.numel() for p in model.parameters()) / 1e6
        print(f"[Stage 2] Training SemanticS2UTModel ({n_params:.1f}M params) on 20 Audio Bibles...", flush=True)
        base_stats = train_semantic_s2ut(
            model,
            pretrain_train,
            pretrain_val,
            epochs=args.pretrain_epochs,
            batch_size=args.batch_size,
            lr=4e-4,
            label="Pretrain-20Lang",
        )
        torch.save(
            {
                "model_config": model.config,
                "state_dict": model.state_dict(),
                "vocab": vocab.to_dict(),
                "lang_to_id": lang_to_id,
                "pretrain_specs": pretrain_specs,
                "stats": base_stats,
            },
            base_ckpt,
        )

    if refiner_ckpt.is_file():
        print(f"[Stage 2] Loading cached AcousticRefiner from {refiner_ckpt}", flush=True)
        rck = torch.load(refiner_ckpt, weights_only=False)
        refiner = AcousticRefiner(**rck["model_config"]).cuda()
        refiner.load_state_dict(rck["state_dict"])
        refiner_stats = rck["stats"]
    else:
        refiner = AcousticRefiner(d_model=384, n_heads=6, n_layers=6, d_ff=1536).cuda()
        r_params = sum(p.numel() for p in refiner.parameters()) / 1e6
        print(f"[Stage 2] Training AcousticRefiner ({r_params:.1f}M params) on 20 narrators...", flush=True)
        refiner_stats = train_acoustic_refiner(
            refiner, samples_by_lang, epochs=args.refiner_epochs, batch_size=args.batch_size
        )
        torch.save(
            {"model_config": refiner.config, "state_dict": refiner.state_dict(), "stats": refiner_stats},
            refiner_ckpt,
        )

    # Fine-tune on ONLY the Book of Luke (LUK) for each of the 4 held-out unseen languages!
    base_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    base_cfg = dict(model.config)
    refiner_state = {k: v.detach().cpu().clone() for k, v in refiner.state_dict().items()}
    refiner_cfg = dict(refiner.config)

    ft_summary = []
    for hspec in panel["heldout_languages"]:
        iso = hspec["iso3"]
        fs_id = hspec["fileset_id"]
        vmap = load_language_cache(cache_dir, fs_id)
        luke_verses = [v for v in vmap.values() if v["book"] == "LUK" and v["vref"] in eng_encoded and not v.get("is_anomalous")]
        mrk_verses = [v for v in vmap.values() if v["book"] == "MRK" and v["vref"] in eng_encoded and not v.get("is_anomalous")]

        # Zero-metadata acoustic nearest-neighbor discovery purely from Luke Mimi RVQ[0] distribution!
        luke_prof = build_unit_unigram_profile(luke_verses)
        ranked_neighbors = sorted(
            [(cosine_sim(luke_prof, p), tr_iso) for tr_iso, p in pretrain_unit_profiles.items()],
            reverse=True,
        )
        nearest_iso = ranked_neighbors[0][1]
        nearest_lid = lang_to_id[nearest_iso]
        print(
            f"\n[Stage 2 FT] Unseen lang={iso} ({hspec['language']}) | LUK={len(luke_verses)}v | "
            f"Acoustic nearest train neighbors: {[(n, round(s, 3)) for s, n in ranked_neighbors[:4]]}",
            flush=True,
        )

        # Fresh copy of base model + expand lang_emb initialized from acoustic nearest neighbor
        ft_model = SemanticS2UTModel(**base_cfg).cuda()
        ft_model.load_state_dict({k: v.cuda() for k, v in base_state.items()})
        new_lid = ft_model.add_new_language(init_from_lang_id=nearest_lid)

        luke_samples = [
            {"src_ids": eng_encoded[v["vref"]][0], "tgt_codes": v["codes"], "lang_id": new_lid, "vref": v["vref"]}
            for v in luke_verses
        ]
        mrk_val = [
            {"src_ids": eng_encoded[v["vref"]][0], "tgt_codes": v["codes"], "lang_id": new_lid, "vref": v["vref"]}
            for v in mrk_verses[:200]
        ]

        ft_stats = train_semantic_s2ut(
            ft_model,
            luke_samples,
            mrk_val,
            epochs=args.ft_epochs,
            batch_size=32,
            lr=1.5e-4,
            label=f"FT-Luke-{iso}",
        )

        # Quick speaker adaptation of AcousticRefiner strictly on Luke (8 epochs, ~12s)
        ft_ref = AcousticRefiner(**refiner_cfg).cuda()
        ft_ref.load_state_dict({k: v.cuda() for k, v in refiner_state.items()})
        ref_ft_stats = train_acoustic_refiner(
            ft_ref, {new_lid: luke_samples}, epochs=8, batch_size=32, lr=2e-4, label=f"Refiner-Luke-{iso}"
        )

        # Save fixed Luke speaker reference tensor (from first 3 clean Luke verses)
        ref_spk_codes = torch.cat([torch.from_numpy(v["codes"][1:8].astype(np.int64)) for v in luke_verses[:4]], dim=1)[:, :150]

        out_ft = ckpt_dir / f"s2ut_luke_{iso}.pt"
        torch.save(
            {
                "iso3": iso,
                "fileset_id": fs_id,
                "language": hspec["language"],
                "new_lang_id": new_lid,
                "acoustic_nearest_neighbors": [(n, round(s, 4)) for s, n in ranked_neighbors[:5]],
                "model_config": ft_model.config,
                "state_dict": ft_model.state_dict(),
                "refiner_config": ft_ref.config,
                "refiner_state_dict": ft_ref.state_dict(),
                "ref_spk_codes": ref_spk_codes,
                "ft_stats": ft_stats,
                "ref_ft_stats": ref_ft_stats,
            },
            out_ft,
        )
        ft_summary.append(
            {
                "iso3": iso,
                "language": hspec["language"],
                "luke_verses": len(luke_verses),
                "nearest_acoustic_train_lang": nearest_iso,
                "top3_neighbors": [(n, round(s, 4)) for s, n in ranked_neighbors[:3]],
                "final_mrk_val_ce": ft_stats["final_val_ce"],
                "refiner_ce": ref_ft_stats["final_acoustic_ce"],
            }
        )

    summary_path = ckpt_dir / "stage2_summary.json"
    summary_path.write_text(
        json.dumps({"base_stats": base_stats, "refiner_stats": refiner_stats, "heldout_luke_ft": ft_summary}, indent=2),
        encoding="utf-8",
    )
    print("\n=== STAGE 2 COMPLETE ===", flush=True)
    print(json.dumps(ft_summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
