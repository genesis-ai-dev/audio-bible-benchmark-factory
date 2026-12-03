"""Clean Non-Drama (*1DA) TTS Corpus Curation & Roundtrip Intelligibility Playground."""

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
    min_d = float(plan.data["data"].get("min_duration_s", 1.0))
    max_d = float(plan.data["data"].get("max_duration_s", 18.0))
    datasets_root = config.data_dir / "datasets"
    eligible_total = 0
    total_hours = 0.0
    per_fileset = []

    for ds_dir in sorted(p for p in datasets_root.glob("*") if (p / "all_verses.jsonl").is_file()):
        rows = [
            json.loads(line)
            for line in (ds_dir / "all_verses.jsonl").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        # Strictly exclude dramatized (*2DA) recordings for clean single-speaker TTS!
        clean = [
            r
            for r in rows
            if not r.get("is_drama")
            and not r.get("is_header")
            and not r.get("is_anomalous")
            and r.get("text")
            and r.get("audio_path")
            and min_d <= float(r.get("duration_s", 0.0)) <= max_d
        ]
        if smoke is not None:
            clean = clean[:smoke]
        hrs = round(sum(float(r["duration_s"]) for r in clean) / 3600.0, 4)
        eligible_total += len(clean)
        total_hours += hrs
        info = {"fileset_id": ds_dir.name, "clean_tts_verses": len(clean), "clean_hours": hrs}
        per_fileset.append(info)
        store.append_trial({"arm": "tts-corpus-curation", **info})

    summary = {
        "track": "tts",
        "eligible_non_drama_verses": eligible_total,
        "eligible_hours": round(total_hours, 4),
        "filesets": per_fileset,
    }
    report_md = (
        f"# {plan.data['name']} — Run `{store.run_id}`\n\n"
        f"- **Duration filter:** `[{min_d}s, {max_d}s]`, non-drama (`*1DA`) only\n"
        f"- **Eligible clean verses:** `{eligible_total}` (`{round(total_hours, 4)}` hours)\n"
    )
    return {"summary": summary, "report_md": report_md}
