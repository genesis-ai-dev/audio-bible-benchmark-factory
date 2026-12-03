"""Reference-free Audio Anomaly Detection & Duration-Isomorphism QE Benchmark.

Directly extends the universal source-only relational-geometry paradigm into the
speech domain: evaluates whether cross-verse duration ratio + speaking-rate
isomorphism detects corrupted/misaligned Bible audio verses with zero pretrained ASR.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

import numpy as np

from audiofactory.config import FactoryConfig
from audiofactory.metrics import (
    duration_isomorphism_scores,
    language_clustered_bootstrap,
)
from audiofactory.plan import ExperimentPlan
from audiofactory.storage import RunStore


def _compute_auroc(labels: list[int], scores: list[float]) -> float:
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


def _load_materialized_verses(data_dir: Path, pattern: str) -> dict[str, list[dict[str, Any]]]:
    by_fileset: dict[str, list[dict[str, Any]]] = {}
    for path in sorted(data_dir.glob(pattern)):
        rows = []
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("is_header") or row.get("is_anomalous"):
                continue
            if not row.get("duration_s") or not row.get("english_duration_s"):
                continue
            rows.append(row)
        if len(rows) >= 6:
            by_fileset[path.parent.name] = rows
    return by_fileset


def run_experiment(
    plan: ExperimentPlan,
    config: FactoryConfig,
    store: RunStore,
    *,
    smoke: int | None = None,
) -> dict[str, Any]:
    seed = int(plan.data["execution"].get("seed", 42))
    rng = random.Random(seed)
    pattern = str(plan.data["data"].get("dataset_glob", "datasets/*/all_verses.jsonl"))
    datasets = _load_materialized_verses(config.data_dir, pattern)

    if not datasets:
        raise RuntimeError(
            f"No materialized datasets with English anchor durations found under {config.data_dir}/{pattern}. "
            "Run e.g. `audiofactory materialize ABIWBTN1DA --books MRK --max-chapters 1 --english-anchor ENGESVN1DA` first."
        )

    auroc_by_lang: dict[str, list[float]] = {}
    pearson_by_lang: dict[str, float] = {}
    total_eval_verses = 0

    for fs_id, rows in sorted(datasets.items()):
        if smoke is not None:
            rows = rows[: max(6, smoke)]
        iso3 = str(rows[0].get("iso3", fs_id[:3].lower()))
        clean_tgt = [float(r["duration_s"]) for r in rows]
        clean_anc = [float(r["english_duration_s"]) for r in rows]
        clean_chars = [len(str(r.get("text") or "")) for r in rows]

        clean_iso = duration_isomorphism_scores(clean_tgt, clean_anc, clean_chars)
        pearson_by_lang[iso3] = float(clean_iso["log_duration_pearson"])

        # Inject controlled audio-alignment corruptions on 50% of verses and score
        labels: list[int] = []
        corrupted_tgt = list(clean_tgt)
        modes = ("truncate_half", "swap_random_verse", "double_duration", "silence_pad_extreme")
        corrupt_indices = set(rng.sample(range(len(rows)), k=max(1, len(rows) // 2)))

        for i in range(len(rows)):
            if i in corrupt_indices:
                labels.append(1)
                mode = modes[i % len(modes)]
                if mode == "truncate_half":
                    corrupted_tgt[i] = max(0.2, clean_tgt[i] * 0.35)
                elif mode == "double_duration":
                    corrupted_tgt[i] = clean_tgt[i] * 2.4
                elif mode == "silence_pad_extreme":
                    corrupted_tgt[i] = clean_tgt[i] + 14.0
                else:
                    # Swap with a verse whose duration differs noticeably
                    far_j = max(range(len(rows)), key=lambda j: abs(clean_tgt[j] - clean_tgt[i]))
                    corrupted_tgt[i] = clean_tgt[far_j]
            else:
                labels.append(0)

        scored = duration_isomorphism_scores(corrupted_tgt, clean_anc, clean_chars)
        z_scores = [float(z) for z in scored["per_verse_anomaly_z"]]
        auroc = _compute_auroc(labels, z_scores)
        auroc_by_lang.setdefault(iso3, []).append(auroc)
        total_eval_verses += len(rows)

        store.append_trial(
            {
                "arm": plan.data["baseline_arm"],
                "fileset_id": fs_id,
                "iso3": iso3,
                "n_verses": len(rows),
                "clean_log_duration_pearson": clean_iso["log_duration_pearson"],
                "median_duration_ratio": clean_iso["median_duration_ratio"],
                "corruption_auroc": round(auroc, 4),
            }
        )

    boot = language_clustered_bootstrap(auroc_by_lang, seed=seed)
    mean_pearson = round(float(np.mean(list(pearson_by_lang.values()))), 4)
    summary = {
        "track": "anomaly-qe",
        "primary_metric": "auroc",
        "auroc": boot,
        "mean_clean_log_duration_pearson": mean_pearson,
        "filesets_evaluated": len(datasets),
        "verses_evaluated": total_eval_verses,
        "per_language_pearson": pearson_by_lang,
    }
    report_md = (
        f"# {plan.data['name']} — Run `{store.run_id}`\n\n"
        f"- **Filesets evaluated:** {len(datasets)} (`{total_eval_verses}` verses)\n"
        f"- **Clean cross-lingual log-duration Pearson:** `{mean_pearson}`\n"
        f"- **Corruption Detection AUROC (language-clustered):** "
        f"`{boot['mean']}` (95% CI `[{boot['ci_low']}, {boot['ci_high']}]`, `n_languages={boot['n_languages']}`)\n"
    )
    return {"summary": summary, "report_md": report_md}
