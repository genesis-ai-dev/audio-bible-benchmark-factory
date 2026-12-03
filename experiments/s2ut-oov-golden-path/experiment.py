"""Audiofactory runner entrypoint for s2ut-oov-golden-path."""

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
    s3_path = config.data_dir / "s2ut_stage3_results" / "stage3_summary.json"
    s4_path = config.data_dir / "s2ut_stage4_results" / "stage4_summary.json"
    summary: dict[str, Any] = {"track": "s2st", "smoke": smoke}
    if s3_path.is_file():
        summary["stage3"] = json.loads(s3_path.read_text(encoding="utf-8"))
    if s4_path.is_file():
        summary["stage4"] = json.loads(s4_path.read_text(encoding="utf-8"))
    store.append_trial({"arm": plan.data["baseline_arm"], "has_stage3": s3_path.is_file(), "has_stage4": s4_path.is_file()})
    report_md = f"# {plan.data['name']} — Run `{store.run_id}`\n\nStage 3/4 artifacts loaded from `{config.data_dir}`.\n"
    return {"summary": summary, "report_md": report_md}
