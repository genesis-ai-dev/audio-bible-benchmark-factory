"""Parallel Speech-to-Speech & Speech-to-Text Bible Translation Manifest & Eval Harness."""

from __future__ import annotations

import json
from typing import Any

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
    paired_total = 0
    per_fileset = []

    for ds_dir in sorted(p for p in datasets_root.glob("*") if (p / "all_verses.jsonl").is_file()):
        rows = [
            json.loads(line)
            for line in (ds_dir / "all_verses.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        pairs = [
            r
            for r in rows
            if not r.get("is_header")
            and not r.get("is_anomalous")
            and r.get("audio_path")
            and r.get("english_audio_path")
        ]
        if smoke is not None:
            pairs = pairs[:smoke]
        paired_total += len(pairs)
        info = {
            "fileset_id": ds_dir.name,
            "parallel_audio_pairs": len(pairs),
            "target_seconds": round(sum(float(r.get("duration_s", 0.0)) for r in pairs), 2),
            "english_seconds": round(sum(float(r.get("english_duration_s", 0.0)) for r in pairs), 2),
        }
        per_fileset.append(info)
        store.append_trial({"arm": "s2st-pair-audit", **info})

    summary = {"track": "s2st", "parallel_audio_pairs_total": paired_total, "filesets": per_fileset}
    report_md = (
        f"# {plan.data['name']} — Run `{store.run_id}`\n\n"
        f"- **Parallel English↔Target verse audio pairs ready:** `{paired_total}`\n"
    )
    return {"summary": summary, "report_md": report_md}
