"""Audio Functional-MRI Carving & Ternary Compression Experiment Harness.

Extends our text Chantless / Ternary-Bonsai carving findings into speech encoders &
multimodal audio-language models (Whisper, MMS, Qwen-Audio/Omni).
"""

from __future__ import annotations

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
    store.append_trial(
        {
            "arm": plan.data["baseline_arm"],
            "status": "ready_for_gpu",
            "smoke": smoke,
            "target_host": "CUDA GPU workstation",
            "notes": "Wire calibration chapters from panels/audio-triple-v1 into layerwise MRI importance scoring.",
        }
    )
    summary = {
        "track": "carving",
        "model": plan.data["execution"]["model"],
        "status": "blueprint_ready",
    }
    report_md = (
        f"# {plan.data['name']} — Run `{store.run_id}`\n\n"
        "- Ready for GPU calibration on a CUDA host using `panels/audio-triple-v1`.\n"
    )
    return {"summary": summary, "report_md": report_md}
