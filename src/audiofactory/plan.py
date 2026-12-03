"""YAML experiment plans with upfront schema, track, and leakage validation."""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_TRACKS = frozenset(
    {
        "asr",
        "tts",
        "s2st",
        "anomaly-qe",
        "carving",
        "synthetic-eval",
    }
)

SUPPORTED_METRICS = frozenset(
    {
        "cer",
        "wer",
        "chrf",
        "auroc",
        "balanced_accuracy",
        "duration_pearson",
        "mos_proxy",
        "indistinguishability_auc",
    }
)

REQUIRED_TOP_LEVEL = (
    "schema_version",
    "name",
    "track",
    "question",
    "decision",
    "baseline_arm",
    "primary_metric",
    "data",
    "execution",
)


def _expand(value: Any) -> Any:
    if isinstance(value, str):
        return os.path.expandvars(os.path.expanduser(value))
    if isinstance(value, list):
        return [_expand(v) for v in value]
    if isinstance(value, dict):
        return {k: _expand(v) for k, v in value.items()}
    return value


@dataclass(frozen=True)
class ExperimentPlan:
    path: Path
    data: Mapping[str, Any]

    @classmethod
    def load(cls, path: str | Path) -> ExperimentPlan:
        resolved = Path(path).expanduser().resolve()
        if resolved.is_dir():
            resolved = resolved / "plan.yaml"
        payload = yaml.safe_load(resolved.read_text(encoding="utf-8"))
        if not isinstance(payload, dict):
            raise TypeError("Experiment plan must be a YAML mapping")
        plan = cls(resolved, _expand(payload))
        plan.validate()
        return plan

    def validate(self) -> None:
        missing = [k for k in REQUIRED_TOP_LEVEL if k not in self.data]
        if missing:
            raise ValueError(f"Experiment plan missing required keys: {', '.join(missing)}")
        if self.data["schema_version"] != 1:
            raise ValueError("Only schema_version 1 is supported")
        if self.data["track"] not in SUPPORTED_TRACKS:
            raise ValueError(f"track must be one of {sorted(SUPPORTED_TRACKS)}")
        if self.data["primary_metric"] not in SUPPORTED_METRICS:
            raise ValueError(f"primary_metric must be one of {sorted(SUPPORTED_METRICS)}")
        for sec in ("data", "execution"):
            if not isinstance(self.data[sec], dict):
                raise TypeError(f"{sec} must be a mapping")
        split_unit = self.data["data"].get("split_unit", "chapter")
        if split_unit not in {"chapter", "book", "speaker", "language"}:
            raise ValueError(
                "data.split_unit must be chapter, book, speaker, or language (never random verse)"
            )
        if "model" not in self.data["execution"]:
            raise ValueError("execution.model is required")

    @property
    def signature(self) -> str:
        encoded = json.dumps(self.data, sort_keys=True, ensure_ascii=False).encode("utf-8")
        return hashlib.sha256(encoded).hexdigest()

    def to_dict(self) -> dict[str, Any]:
        return dict(self.data)
