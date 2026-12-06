"""Audio Bible S2ST v3 (87-Language Bible Brain + LangQuest CC0 Speech-BPE) experiment entry point."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def run_experiment(config: dict[str, Any], smoke: int | None = None) -> dict[str, Any]:
    data_dir = Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data"))
    out_dir = data_dir / "s2ut_v3_scale87"
    a1_p = out_dir / "arm1_nllb_summary.json"
    a2_p = out_dir / "arm2_qwen_summary.json"
    a1 = json.loads(a1_p.read_text(encoding="utf-8")) if a1_p.is_file() else {}
    a2 = json.loads(a2_p.read_text(encoding="utf-8")) if a2_p.is_file() else {}

    scores = []
    for block in (a1, a2):
        for v in block.get("per_language", {}).values():
            if isinstance(v, dict) and "chrf_vs_gold" in v:
                scores.append(float(v["chrf_vs_gold"]["mean"]))
    return {
        "primary_metric": config.get("primary_metric", "chrf"),
        "primary_value": round(max(scores), 2) if scores else 0.0,
        "smoke": smoke,
        "arm1_nllb": a1,
        "arm2_qwen": a2,
    }
