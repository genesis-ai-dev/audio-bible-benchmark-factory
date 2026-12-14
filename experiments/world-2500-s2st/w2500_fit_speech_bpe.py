"""World-2500 Stage 2: Fit Balanced World Speech-BPE-8192 Tokenizer across all R2 Language Shards.

Zero benchmark leakage: fits K=1,024 acoustic medoids (weighted across balanced samples from
hundreds of diverse training languages in R2) + 7,168 BPE merges -> vocab=8,192, NEVER touching
the held-out evaluation languages (btt, abi, asm, pap, dgo, hau).

Outputs uploaded straight to Cloudflare R2 (`audio-bible-s2st-corpus`):
  - tokenizers/speech_bpe_8192.json
  - datasets/w2500_stageA_studio_bpe8192.pt.gz
  - datasets/w2500_stageB_jf_bpe8192.pt.gz
  - datasets/w2500_heldout_5lang_bpe8192.pt.gz
"""

from __future__ import annotations

import argparse
import heapq
import random
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.cluster import MiniBatchKMeans

from audiofactory.r2_store import R2ShardStore

HELDOUT_ISOS = {"btt", "abi", "asm", "pap", "dgo", "hau"}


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
    num_merges: int = 7168,
) -> tuple[list[tuple[int, int, int]], list[list[int]]]:
    """Indexed O(N log V) BPE learner over integer macro-unit sequences."""
    flat: list[int] = []
    for s in sequences:
        if s:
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
            tok[i] = new_id
            tok[j] = -1
            nxt[i] = n_idx
            if n_idx != -1:
                prv[n_idx] = i
            nxt[j] = -1
            prv[j] = -1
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

        if (step + 1) % 1000 == 0 or step == 0:
            print(f"  [World-BPE] merge {step+1}/{num_merges}: freq={best_cnt} ({time.time()-t0:.1f}s)", flush=True)

    return merges, token_exp


def encode_bpe_seq(seq: list[int], merge_ranks: dict[tuple[int, int], tuple[int, int]]) -> np.ndarray:
    s = list(seq)
    if len(s) < 2:
        return np.asarray(s, dtype=np.uint16)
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
        out: list[int] = []
        i = 0
        n = len(s)
        a, b = best_pair
        while i < n:
            if i + 1 < n and s[i] == a and s[i + 1] == b:
                out.append(best_new)
                i += 2
            else:
                out.append(s[i])
                i += 1
        s = out
        if len(s) < 2:
            break
    return np.asarray(s, dtype=np.uint16)


_WORKER_MAP: np.ndarray | None = None
_WORKER_RANKS: dict[tuple[int, int], tuple[int, int]] | None = None


def _init_bpe_worker(unit_map: np.ndarray, merge_ranks: dict[tuple[int, int], tuple[int, int]]) -> None:
    global _WORKER_MAP, _WORKER_RANKS
    _WORKER_MAP = unit_map
    _WORKER_RANKS = merge_ranks


def _encode_one_shard_worker(args_tuple: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any] | None, int]:
    k, shard = args_tuple
    assert _WORKER_MAP is not None and _WORKER_RANKS is not None
    iso = str(shard.get("iso3", "")).lower()
    if iso in HELDOUT_ISOS:
        return k, None, 0
    lk = Path(k).name.replace(".pt.gz", "")
    enc_vs: dict[str, Any] = {}
    n_u = len(_WORKER_MAP)
    for vr, v in shard.get("verses", {}).items():
        u = np.asarray(v["units_10k"], dtype=np.int64)
        u = u[(u >= 0) & (u < n_u)]
        if len(u) < 4:
            continue
        bpe = encode_bpe_seq(dedup_list(_WORKER_MAP[u].tolist()), _WORKER_RANKS)
        if len(bpe) < 2:
            continue
        row = {
            "vref": vr,
            "book": v.get("book", ""),
            "chapter": int(v.get("chapter", 1)),
            "duration_s": float(v.get("duration_s", 0.0)),
            "bpe": bpe,
        }
        if v.get("eng_text"):
            row["eng_text"] = v["eng_text"]
        enc_vs[vr] = row
    if not enc_vs:
        return lk, None, 0
    return (
        lk,
        {
            "iso3": iso,
            "language": shard.get("language", ""),
            "source": shard.get("source", ""),
            "domain": shard.get("domain", "studio"),
            "verses": enc_vs,
        },
        len(enc_vs),
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--kmeans-path", type=Path, default=Path("/content/seamless_cache/kmeans_10k.npy"))
    ap.add_argument("--k-clusters", type=int, default=1024)
    ap.add_argument("--num-merges", type=int, default=7168)
    ap.add_argument("--sample-langs-bpe", type=int, default=600)
    ap.add_argument("--utts-per-lang-bpe", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    store = R2ShardStore.from_env()
    km = np.load(str(args.kmeans_path)).astype(np.float32)  # [10000, 1280]

    studio_keys = sorted(
        list(store.list_keys("shards/bible_brain/"))
        + list(store.list_keys("shards/snow_mountain/"))
        + list(store.list_keys("shards/langquest/"))
    )
    jf_keys = sorted(store.list_keys("shards/jesusfilm/"))
    print(f"[World-BPE] Found {len(studio_keys)} Studio/Oral shards + {len(jf_keys)} Demucs-JF shards in R2!", flush=True)

    # 1. Sample balanced utterances across up to 600 diverse languages to fit K=1024 medoids & 7,168 BPE merges
    all_keys = studio_keys + jf_keys
    sample_keys = all_keys if len(all_keys) <= args.sample_langs_bpe else rng.sample(all_keys, args.sample_langs_bpe)
    unit_freq = np.zeros(km.shape[0], dtype=np.float64)
    sampled_raw_seqs: list[np.ndarray] = []

    print(f"[World-BPE] Downloading {len(sample_keys)} diverse shards in parallel to fit K={args.k_clusters} medoids + {args.num_merges} merges...", flush=True)
    with ThreadPoolExecutor(max_workers=16) as dl_pool:
        for idx, shard in enumerate(dl_pool.map(store.download_pt_gz, sample_keys), 1):
            iso = str(shard.get("iso3", "")).lower()
            if iso in HELDOUT_ISOS:
                continue
            vs = list(shard.get("verses", {}).values())
            rng.shuffle(vs)
            for v in vs[: args.utts_per_lang_bpe]:
                u = np.asarray(v["units_10k"], dtype=np.int64)
                u = u[(u >= 0) & (u < km.shape[0])]
                if len(u) < 4:
                    continue
                np.add.at(unit_freq, u, 1.0)
                sampled_raw_seqs.append(u.astype(np.uint16))
            if idx % 100 == 0 or idx == len(sample_keys):
                print(f"  sampled {idx}/{len(sample_keys)} shards ({len(sampled_raw_seqs):,} utterances)", flush=True)

    # Fit weighted K=1024 acoustic clusters over the 10,000 kmeans centroids -> pick medoid per cluster
    weights = np.log1p(unit_freq) + 0.05
    mbk = MiniBatchKMeans(n_clusters=args.k_clusters, random_state=args.seed, batch_size=2048, n_init=3)
    labels = mbk.fit_predict(km, sample_weight=weights)
    unit10k_to_macro = labels.astype(np.int32)
    macro_to_medoid10k: list[int] = []
    for c in range(args.k_clusters):
        members = np.where(unit10k_to_macro == c)[0]
        if len(members) == 0:
            macro_to_medoid10k.append(int(np.argmax(unit_freq)))
        else:
            dists = np.linalg.norm(km[members] - mbk.cluster_centers_[c], axis=1)
            macro_to_medoid10k.append(int(members[int(np.argmin(dists))]))

    macro_seqs = [dedup_list(unit10k_to_macro[s].tolist()) for s in sampled_raw_seqs]
    merges, token_exp = learn_fast_bpe(macro_seqs, base_vocab=args.k_clusters, num_merges=args.num_merges)
    vocab_size = args.k_clusters + len(merges)
    token_to_medoids = [[macro_to_medoid10k[m] for m in exp] for exp in token_exp]
    merge_ranks = {(a, b): (rank, new_id) for rank, (a, b, new_id) in enumerate(merges)}

    tok_meta = {
        "vocab_size": vocab_size,
        "k_clusters": args.k_clusters,
        "num_merges": len(merges),
        "n_langs_fitted": len(sample_keys),
        "n_utts_fitted": len(sampled_raw_seqs),
        "unit10k_to_macro": unit10k_to_macro.tolist(),
        "macro_to_medoid10k": macro_to_medoid10k,
        "merges": merges,
        "token_to_medoids": token_to_medoids,
    }
    store.put_json("tokenizers/speech_bpe_8192.json", tok_meta)
    print(f"[World-BPE] Uploaded tokenizers/speech_bpe_8192.json (vocab={vocab_size})", flush=True)

    import os

    n_workers = max(2, min(12, os.cpu_count() or 4))

    def _encode_shards(keys: list[str], label: str) -> dict[str, Any]:
        out: dict[str, Any] = {}
        tot_u = 0
        t_enc = time.time()
        chunk_sz = 64
        with (
            ThreadPoolExecutor(max_workers=16) as dl_pool,
            ProcessPoolExecutor(
                max_workers=n_workers,
                initializer=_init_bpe_worker,
                initargs=(unit10k_to_macro, merge_ranks),
            ) as enc_pool,
        ):
            done = 0
            for start in range(0, len(keys), chunk_sz):
                batch_keys = keys[start : start + chunk_sz]
                shards = list(dl_pool.map(store.download_pt_gz, batch_keys))
                for lk, blob, n_u in enc_pool.map(_encode_one_shard_worker, zip(batch_keys, shards, strict=True)):
                    done += 1
                    if blob is not None:
                        out[lk] = blob
                        tot_u += n_u
                if done % 128 == 0 or done == len(keys):
                    print(
                        f"  [{label}] encoded {done}/{len(keys)} shards ({len(out)} langs, {tot_u:,} utts, {time.time()-t_enc:.1f}s)",
                        flush=True,
                    )
        return out

    stage_a = _encode_shards(studio_keys, "StageA-Studio")
    n_a = store.upload_pt_gz("datasets/w2500_stageA_studio_bpe8192.pt.gz", stage_a)
    print(f"[World-BPE] Uploaded datasets/w2500_stageA_studio_bpe8192.pt.gz ({len(stage_a)} langs, {n_a/1e6:.1f} MB)", flush=True)

    stage_b = _encode_shards(jf_keys, "StageB-DemucsJF")
    n_b = store.upload_pt_gz("datasets/w2500_stageB_jf_bpe8192.pt.gz", stage_b)
    print(f"[World-BPE] Uploaded datasets/w2500_stageB_jf_bpe8192.pt.gz ({len(stage_b)} langs, {n_b/1e6:.1f} MB)", flush=True)

    # Re-encode the 5 held-out evaluation languages into the exact new Speech-BPE-8192 space!
    old_tok = store.get_json("tokenizers/speech_bpe_4096.json")
    old_t2m = old_tok["token_to_medoids"]
    tmp_held = Path("/tmp/mega_v4_heldout_5lang_bpe.pt")
    store.download_file("eval/mega_v4_heldout_5lang_bpe.pt", tmp_held)
    import torch

    old_held = torch.load(str(tmp_held), map_location="cpu", weights_only=False)
    new_held: dict[str, Any] = {}
    for iso, blob in old_held.items():
        enc_vs = {}
        for vr, v in blob["verses"].items():
            meds = []
            for t in v["bpe"].tolist():
                if 0 <= t < len(old_t2m):
                    meds.extend(old_t2m[t])
            u = np.asarray(dedup_list(meds), dtype=np.int64)
            if len(u) < 4:
                continue
            bpe = encode_bpe_seq(dedup_list(unit10k_to_macro[u].tolist()), merge_ranks)
            enc_vs[vr] = {**v, "bpe": bpe}
        new_held[iso] = {**blob, "verses": enc_vs}
    n_h = store.upload_pt_gz("datasets/w2500_heldout_5lang_bpe8192.pt.gz", new_held)
    print(f"[World-BPE COMPLETE] Uploaded datasets/w2500_heldout_5lang_bpe8192.pt.gz ({len(new_held)} langs, {n_h/1e6:.1f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
