"""Synthetic vs Real Audio Bible Indistinguishability & Diversity Benchmark.

Audio counterpart to the 100 AI-Translated Bibles indistinguishability benchmark:
profiles real human narrator prosody (speaking-rate variance, pause structure,
verse-duration elasticity) from downloadable Bible Brain recordings to serve as
the ground-truth distribution against AI-synthesized audio Bibles.
"""

from __future__ import annotations

import json
from typing import Any

import numpy as np

from audiofactory.config import FactoryConfig
from audiofactory.plan import ExperimentPlan
from audiofactory.storage import RunStore


def run_experiment(
    plan: ExperimentPlan,
    config: FactoryConfig,
    store: RunStore,
    *,
    smoke: int | None = None,
) -> dict[str, Any]:
    datasets_root = config.data_dir / "datasets"
    narrator_profiles = []

    for ds_dir in sorted(p for p in datasets_root.glob("*") if (p / "all_verses.jsonl").is_file()):
        rows = [
            json.loads(line)
            for line in (ds_dir / "all_verses.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        clean = [r for r in rows if not r.get("is_header") and not r.get("is_anomalous") and r.get("duration_s", 0) > 0]
        if smoke is not None:
            clean = clean[:smoke]
        if not clean:
            continue
        durs = np.asarray([float(r["duration_s"]) for r in clean], dtype=np.float64)
        cps_vals = np.asarray([float(r["chars_per_sec"]) for r in clean if r.get("chars_per_sec")], dtype=np.float64)

        profile = {
            "fileset_id": ds_dir.name,
            "iso3": clean[0].get("iso3"),
            "is_drama": clean[0].get("is_drama"),
            "n_verses": len(clean),
            "duration_mean_s": round(float(np.mean(durs)), 3),
            "duration_cv": round(float(np.std(durs) / max(np.mean(durs), 1e-6)), 4),
            "cps_mean": round(float(np.mean(cps_vals)), 3) if len(cps_vals) else None,
            "cps_std": round(float(np.std(cps_vals)), 3) if len(cps_vals) else None,
        }
        narrator_profiles.append(profile)
        store.append_trial({"arm": plan.data["baseline_arm"], **profile})

    summary = {
        "track": "synthetic-eval",
        "real_narrator_profiles": narrator_profiles,
        "count": len(narrator_profiles),
    }
    report_md = (
        f"# {plan.data['name']} — Run `{store.run_id}`\n\n"
        f"- **Real narrator reference profiles computed:** `{len(narrator_profiles)}`\n"
        "- Feed synthetic TTS Bible manifests into this benchmark to score naturalness & uniqueness against real Bible Brain narrators.\n"
    )
    return {"summary": summary, "report_md": report_md}
