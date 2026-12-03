"""Experiment loader, scaffolding, validation, and reproducible runner."""

from __future__ import annotations

import importlib.util
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from audiofactory.config import FactoryConfig
from audiofactory.plan import SUPPORTED_TRACKS, ExperimentPlan
from audiofactory.storage import RunStore, safe_slug

TRACK_DEFAULTS: dict[str, dict[str, str]] = {
    "asr": {
        "primary_metric": "cer",
        "model": "facebook/mms-1b-all",
        "question": "Does few-shot adapter fine-tuning improve low-resource Bible ASR on unseen chapters?",
    },
    "tts": {
        "primary_metric": "mos_proxy",
        "model": "ims-toucan / local-tts",
        "question": "Can single-speaker non-drama (*1DA) Bible audio train natural low-resource scripture TTS?",
    },
    "s2st": {
        "primary_metric": "chrf",
        "model": "speech-to-speech-baseline",
        "question": "How well do verse-aligned English->target Bible audio pairs support speech-to-speech translation?",
    },
    "anomaly-qe": {
        "primary_metric": "auroc",
        "model": "duration-isomorphism-v1",
        "question": "Can reference-free duration and acoustic relational geometry detect corrupted or misaligned audio verses?",
    },
    "carving": {
        "primary_metric": "cer",
        "model": "whisper-large-v3-turbo-carved",
        "question": "How much can Functional-MRI / Chantless carving or ternary quantization compress a speech model before low-resource accuracy degrades?",
    },
    "synthetic-eval": {
        "primary_metric": "indistinguishability_auc",
        "model": "acoustic-prosody-discriminator-v1",
        "question": "Are AI-narrated audio Bibles acoustically indistinguishable from human Bible Brain narrators while staying unique?",
    },
}


@dataclass(frozen=True)
class LoadedExperiment:
    directory: Path
    plan: ExperimentPlan
    module: Any


def load_experiment(experiment_dir: str | Path) -> LoadedExperiment:
    exp_dir = Path(experiment_dir).expanduser().resolve()
    plan = ExperimentPlan.load(exp_dir / "plan.yaml")
    module_path = exp_dir / "experiment.py"
    if not module_path.is_file():
        raise FileNotFoundError(f"Missing experiment module: {module_path}")

    spec = importlib.util.spec_from_file_location(f"audiofactory_exp_{safe_slug(exp_dir.name)}", module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load experiment module: {module_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    if not hasattr(module, "run_experiment"):
        raise AttributeError(f"{module_path} must define `run_experiment(plan, config, store, smoke=None)`")
    return LoadedExperiment(directory=exp_dir, plan=plan, module=module)


def validate_experiment(experiment_dir: str | Path) -> dict[str, Any]:
    loaded = load_experiment(experiment_dir)
    return {
        "ok": True,
        "directory": str(loaded.directory),
        "name": loaded.plan.data["name"],
        "track": loaded.plan.data["track"],
        "primary_metric": loaded.plan.data["primary_metric"],
        "split_unit": loaded.plan.data["data"].get("split_unit", "chapter"),
        "signature": loaded.plan.signature,
    }


def execute_experiment(
    experiment_dir: str | Path,
    *,
    config: FactoryConfig,
    smoke: int | None = None,
) -> dict[str, Any]:
    loaded = load_experiment(experiment_dir)
    manifest = {
        "experiment_dir": str(loaded.directory),
        "plan_signature": loaded.plan.signature,
        "smoke": smoke,
        "plan": loaded.plan.to_dict(),
    }
    store = RunStore.create(
        config.runs_dir,
        str(loaded.plan.data["name"]),
        loaded.plan.signature,
        manifest,
    )
    try:
        result = loaded.module.run_experiment(loaded.plan, config, store, smoke=smoke)
        summary = dict(result.get("summary", {}))
        report_md = str(result.get("report_md", f"# {loaded.plan.data['name']}\n\nRun `{store.run_id}` completed.\n"))
        store.finalize(status="completed", summary=summary, report_md=report_md)
        return {
            "run_id": store.run_id,
            "run_dir": str(store.run_dir),
            "status": "completed",
            "summary": summary,
        }
    except Exception as exc:
        store.finalize(
            status="failed",
            summary={"error": str(exc)},
            report_md=f"# {loaded.plan.data['name']} (FAILED)\n\nError: `{exc}`\n",
        )
        raise


def scaffold_experiment(
    experiments_root: Path,
    *,
    name: str,
    track: str,
    question: str | None = None,
) -> Path:
    if track not in SUPPORTED_TRACKS:
        raise ValueError(f"Unsupported track {track!r}. Choose from {sorted(SUPPORTED_TRACKS)}")
    slug = safe_slug(name)
    target = experiments_root / slug
    if target.exists():
        raise FileExistsError(f"Experiment directory already exists: {target}")
    target.mkdir(parents=True)

    defaults = TRACK_DEFAULTS[track]
    q = question or defaults["question"]

    (target / "plan.yaml").write_text(
        f"""schema_version: 1
name: {slug}
track: {track}
question: "{q}"
decision: "Adopt treatment only if primary metric improves on held-out chapters across languages with 95% bootstrap CI excluding zero."
baseline_arm: baseline
primary_metric: {defaults["primary_metric"]}
data:
  panel: panels/audio-triple-v1/panel.json
  split_unit: chapter
  require_non_drama: true
  require_timestamps: true
  english_anchor: ENGESVN1DA
execution:
  model: {defaults["model"]}
  seed: 42
""",
        encoding="utf-8",
    )

    (target / "experiment.py").write_text(
        '''"""Experiment module scaffold. Implement `run_experiment(plan, config, store, smoke=None)`."""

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
            "status": "placeholder",
            "smoke": smoke,
            "note": "Replace with your training/evaluation loop.",
        }
    )
    summary = {
        "track": plan.data["track"],
        "primary_metric": plan.data["primary_metric"],
        "status": "scaffold_ready",
    }
    report_md = (
        f"# {plan.data['name']}\\n\\n"
        f"- **Track:** `{plan.data['track']}`\\n"
        f"- **Question:** {plan.data['question']}\\n"
        f"- **Status:** Scaffold ready — implement training/eval logic in `experiment.py`.\\n"
    )
    return {"summary": summary, "report_md": report_md}
''',
        encoding="utf-8",
    )

    (target / "research.md").write_text(
        f"""# {slug}

## Research Question
{q}

## Production Decision & Pass Rule
- Primary metric: `{defaults["primary_metric"]}`
- Unit of inference: Language (hierarchical language-clustered bootstrap)
- Leakage guard: Chapter-level train/dev/test splits; `verse_start == 0` headers excluded.

## Findings
*(Pending execution)*
""",
        encoding="utf-8",
    )
    return target
