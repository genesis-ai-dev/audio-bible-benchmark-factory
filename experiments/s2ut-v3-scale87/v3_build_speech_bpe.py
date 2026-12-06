"""v3 Stage 0: Build K=1,024 Acoustic Medoid + 3,072 Speech-BPE Tokenizer (vocab=4,096) across 87 Training Languages.

Zero benchmark leakage: fits K=1,024 medoid clusters and 3,072 BPE merges strictly on the 87 training
languages (79 Bible Brain + 8 LangQuest CC0) — NEVER touching the 4 held-out evaluation languages
(abi, asm, btt, pap).

Outputs under AUDIO_FACTORY_DATA_DIR/s2ut_v3_scale87/bpe/:
  - speech_bpe_4096.json  (unit10k_to_macro[10000], macro_to_medoid10k[1024], merges, token_to_medoids[4096])
  - train_87lang_bpe.pt   (compact pre-encoded Speech-BPE sequences for all 87 training languages)
  - heldout_4lang_bpe.pt  (compact pre-encoded Speech-BPE sequences for abi, asm, btt, pap)
"""

from __future__ import annotations

import argparse
import heapq
import json
import os
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
from sklearn.cluster import MiniBatchKMeans

HELDOUT_ISOS = {"abi", "asm", "btt", "pap"}


def dedup_list(seq: list[int]) -> list[int]:
    out: list[int] = []
    prev = -1
    for x in seq:
        if x != prev:
            out.append(x)
            prev = x
    return out


def learn_fast_bpe(
    sequences: list[list[int]],
    *,
    base_vocab: int = 1024,
    num_merges: int = 3072,
) -> tuple[list[tuple[int, int, int]], list[list[int]]]:
    """Fast indexed BPE merge learner over integer sequences (runs ~3,072 merges in ~45s)."""
    # Use linked-list arrays over concatenated sequences separated by -1 sentinels for O(N log V) BPE
    flat: list[int] = []
    for s in sequences:
        if not s:
            continue
        flat.extend(s)
        flat.append(-1)
    n = len(flat)
    tok = flat
    nxt = [i + 1 if i + 1 < n and tok[i] != -1 and tok[i + 1] != -1 else -1 for i in range(n)]
    prv = [i - 1 if i > 0 and tok[i] != -1 and tok[i - 1] != -1 else -1 for i in range(n)]

    pair_counts: Counter[tuple[int, int]] = Counter()
    pair_pos: dict[tuple[int, int], set[int]] = defaultdict(set)
    for i in range(n):
        j = nxt[i]
        if j != -1:
            p = (tok[i], tok[j])
            pair_counts[p] += 1
            pair_pos[p].add(i)

    heap: list[tuple[int, tuple[int, int]]] = [(-cnt, p) for p, cnt in pair_counts.items() if cnt >= 2]
    heapq.heapify(heap)

    merges: list[tuple[int, int, int]] = []
    token_exp: list[list[int]] = [[i] for i in range(base_vocab)]

    t0 = time.time()
    for step in range(num_merges):
        best_pair: tuple[int, int] | None = None
        best_cnt = 0
        while heap:
            neg_c, p = heapq.heappop(heap)
            real_c = pair_counts.get(p, 0)
            if real_c < 2:
                continue
            if -neg_c != real_c:
                heapq.heappush(heap, (-real_c, p))
                continue
            best_pair = p
            best_cnt = real_c
            break
        if best_pair is None or best_cnt < 2:
            break

        new_id = base_vocab + len(merges)
        a, b = best_pair
        merges.append((a, b, new_id))
        token_exp.append(token_exp[a] + token_exp[b])

        positions = sorted(pair_pos.pop(best_pair, set()))
        pair_counts[best_pair] = 0
        touched: set[tuple[int, int]] = set()

        for i in positions:
            j = nxt[i]
            if j == -1 or tok[i] != a or tok[j] != b:
                continue
            p_idx = prv[i]
            n_idx = nxt[j]
            # Remove old neighbor pairs
            if p_idx != -1:
                old_l = (tok[p_idx], a)
                pair_counts[old_l] -= 1
                pair_pos[old_l].discard(p_idx)
                touched.add(old_l)
            if n_idx != -1:
                old_r = (b, tok[n_idx])
                pair_counts[old_r] -= 1
                pair_pos[old_r].discard(j)
                touched.add(old_r)
            # Merge j into i
            tok[i] = new_id
            tok[j] = -1
            nxt[i] = n_idx
            if n_idx != -1:
                prv[n_idx] = i
            nxt[j] = -1
            prv[j] = -1
            # Add new neighbor pairs
            if p_idx != -1:
                new_l = (tok[p_idx], new_id)
                pair_counts[new_l] += 1
                pair_pos[new_l].add(p_idx)
                touched.add(new_l)
            if n_idx != -1:
                new_r = (new_id, tok[n_idx])
                pair_counts[new_r] += 1
                pair_pos[new_r].add(i)
                touched.add(new_r)

        for tp in touched:
            c = pair_counts.get(tp, 0)
            if c >= 2:
                heapq.heappush(heap, (-c, tp))

        if (step + 1) % 500 == 0 or step == 0:
            print(f"  [BPE] merge {step+1}/{num_merges}: pair=({a},{b})->{new_id} freq={best_cnt} ({time.time()-t0:.1f}s)", flush=True)

    return merges, token_exp


def encode_bpe_sequence(seq: list[int], merge_ranks: dict[tuple[int, int], tuple[int, int]]) -> list[int]:
    """Apply learned BPE merges greedily by rank order to one macro-unit sequence."""
    s = list(seq)
    if len(s) < 2:
        return s
    while True:
        best_rank = 10**9
        best_pair: tuple[int, int] | None = None
        best_new = -1
        for i in range(len(s) - 1):
            info = merge_ranks.get((s[i], s[i + 1]))
            if info is not None and info[0] < best_rank:
                best_rank, best_new = info
                best_pair = (s[i], s[i + 1])
        if best_pair is None:
            break
        a, b = best_pair
        out: list[int] = []
        i = 0
        L = len(s)
        while i < L:
            if i + 1 < L and s[i] == a and s[i + 1] == b:
                out.append(best_new)
                i += 2
            else:
                out.append(s[i])
                i += 1
        s = out
        if len(s) < 2:
            break
    return s


def main() -> int:
    ap = argparse.ArgumentParser()
    data_dir = Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data"))
    ap.add_argument("--units-dir", type=Path, default=data_dir / "s2ut_v2_seamless_units")
    ap.add_argument("--kmeans-path", type=Path, default=data_dir / "seamless_cache" / "kmeans_10k.npy")
    ap.add_argument("--out-dir", type=Path, default=data_dir / "s2ut_v3_scale87" / "bpe")
    ap.add_argument("--k-clusters", type=int, default=1024)
    ap.add_argument("--num-merges", type=int, default=3072)
    ap.add_argument("--bpe-sample-per-lang", type=int, default=120)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tok_json = args.out_dir / "speech_bpe_4096.json"
    train_pt = args.out_dir / "train_87lang_bpe.pt"
    held_pt = args.out_dir / "heldout_4lang_bpe.pt"
    if tok_json.is_file() and train_pt.is_file() and held_pt.is_file():
        print(f"[v3-BPE] Already cached in {args.out_dir}, skipping!", flush=True)
        return 0

    t0 = time.time()
    all_pts = sorted(args.units_dir.glob("*.pt"))
    train_pts: list[Path] = []
    held_pts: list[Path] = []
    for p in all_pts:
        obj = torch.load(str(p), weights_only=False)
        iso = str(obj["iso3"])
        if len(obj["verses"]) == 0:
            continue
        if not p.name.startswith("lq_") and iso in HELDOUT_ISOS:
            held_pts.append(p)
        else:
            train_pts.append(p)
    print(f"[v3-BPE] Discovered {len(train_pts)} training language caches + {len(held_pts)} held-out caches.", flush=True)

    # 1. Compute empirical 10k unit frequencies STRICTLY over the 87 training languages
    counts = np.ones(10000, dtype=np.float64)
    for p in train_pts:
        obj = torch.load(str(p), weights_only=False)
        for v in list(obj["verses"].values())[:250]:
            u = v["units"]
            valid = u[(u >= 0) & (u < 10000)]
            np.add.at(counts, valid, 1)

    print(f"[v3-BPE] Clustering 10,000 xlsr2_1b_v2 centroids -> K={args.k_clusters} acoustic medoids...", flush=True)
    km = np.load(str(args.kmeans_path)).astype(np.float32)
    mbk = MiniBatchKMeans(n_clusters=args.k_clusters, random_state=42, batch_size=2048, n_init=5).fit(
        km, sample_weight=np.log1p(counts)
    )
    unit_to_macro = mbk.labels_.astype(np.int32)  # [10000] -> 0..K-1
    macro_to_medoid = np.zeros(args.k_clusters, dtype=np.int32)
    for c in range(args.k_clusters):
        members = np.where(unit_to_macro == c)[0]
        if len(members) == 0:
            macro_to_medoid[c] = 0
        else:
            dists = np.linalg.norm(km[members] - mbk.cluster_centers_[c], axis=1)
            macro_to_medoid[c] = int(members[int(np.argmin(dists))])

    # 2. Sample balanced macro-unit sequences across all 87 training languages to learn 3,072 BPE merges
    bpe_corpus: list[list[int]] = []
    for p in train_pts:
        obj = torch.load(str(p), weights_only=False)
        for v in list(obj["verses"].values())[: args.bpe_sample_per_lang]:
            u = v["units"]
            m = dedup_list([int(unit_to_macro[x]) for x in u if 0 <= x < 10000])
            if len(m) >= 4:
                bpe_corpus.append(m)
    raw_toks = sum(len(s) for s in bpe_corpus)
    print(f"[v3-BPE] Learning {args.num_merges} BPE merges over {len(bpe_corpus)} sequences ({raw_toks:,} macro-units)...", flush=True)
    merges, token_to_macros = learn_fast_bpe(bpe_corpus, base_vocab=args.k_clusters, num_merges=args.num_merges)
    merge_ranks = {(a, b): (rank, nid) for rank, (a, b, nid) in enumerate(merges)}
    token_to_medoids = [[int(macro_to_medoid[c]) for c in mseq] for mseq in token_to_macros]

    tok_payload = {
        "k_clusters": args.k_clusters,
        "num_merges": len(merges),
        "vocab_size": args.k_clusters + len(merges),
        "unit10k_to_macro": unit_to_macro.tolist(),
        "macro_to_medoid10k": macro_to_medoid.tolist(),
        "merges": merges,
        "token_to_medoids": token_to_medoids,
    }
    tok_json.write_text(json.dumps(tok_payload), encoding="utf-8")
    print(f"[v3-BPE] Saved tokenizer (vocab={tok_payload['vocab_size']}) -> {tok_json} ({time.time()-t0:.1f}s)", flush=True)

    # 3. Pre-encode ALL 87 training languages + 4 held-out languages into compact Speech-BPE arrays
    def _encode_group(paths: list[Path], label: str) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        orig_lens, bpe_lens = [], []
        for idx, p in enumerate(paths, 1):
            obj = torch.load(str(p), weights_only=False)
            lang_key = f"lq_{obj['iso3']}" if p.name.startswith("lq_") else str(obj["iso3"])
            enc_v: dict[str, dict[str, Any]] = {}
            for vr, v in obj["verses"].items():
                u = v["units"]
                orig_lens.append(len(u))
                m = dedup_list([int(unit_to_macro[x]) for x in u if 0 <= x < 10000])
                bpe = encode_bpe_sequence(m, merge_ranks)
                if len(bpe) >= 2:
                    bpe_lens.append(len(bpe))
                    enc_v[vr] = {
                        "vref": vr,
                        "book": v["book"],
                        "chapter": v["chapter"],
                        "duration_s": v.get("duration_s", 0.0),
                        "bpe": np.asarray(bpe, dtype=np.int16),
                    }
            out[lang_key] = {
                "iso3": str(obj["iso3"]),
                "source": str(obj.get("source", "bible-brain")),
                "verses": enc_v,
            }
            if idx % 20 == 0 or idx == len(paths):
                print(
                    f"  [{label}] encoded {idx}/{len(paths)} langs | mean len: {np.mean(orig_lens):.1f} raw 10k -> {np.mean(bpe_lens):.1f} BPE ({np.mean(orig_lens)/max(1,np.mean(bpe_lens)):.2f}x compression)",
                    flush=True,
                )
        return out

    train_enc = _encode_group(train_pts, "Train87")
    held_enc = _encode_group(held_pts, "Heldout4")
    torch.save(train_enc, train_pt)
    torch.save(held_enc, held_pt)
    print(f"[v3-BPE] ALL DONE in {time.time()-t0:.1f}s!", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
