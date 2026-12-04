"""Audio Bible S2ST v2 Showdown experiment runner (D1 Universal IPA+Qwen3+Toucan vs D2 SeamlessM4T-v2+CodeHiFiGAN)."""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any


def run_experiment(config: dict[str, Any], smoke: int | None = None) -> dict[str, Any]:
    """Read completed D1 & D2 GPU showdown metrics and return factory registry summary."""
    data_dir = Path(os.environ.get("AUDIO_FACTORY_DATA_DIR", "data"))
    d1_path = data_dir / "s2ut_v2_d1_results" / "d1_mms_summary.json"
    d2_path = data_dir / "s2ut_v2_d2_results" / "d2_mms_summary.json"
    d1 = json.loads(d1_path.read_text(encoding="utf-8")) if d1_path.is_file() else {}
    d2 = json.loads(d2_path.read_text(encoding="utf-8")) if d2_path.is_file() else {}

    chrf_vals = [
        float(v["d1_ipa_qwen_toucan_chrf"]["mean"])
        for v in d1.values()
        if isinstance(v, dict) and "d1_ipa_qwen_toucan_chrf" in v
    ]
    primary = round(sum(chrf_vals) / len(chrf_vals), 2) if chrf_vals else 0.0
    return {
        "primary_metric": config.get("primary_metric", "chrf"),
        "primary_value": primary,
        "smoke": smoke,
        "direction1_summary": d1,
        "direction2_summary": d2,
    }
