"""Immutable run directories and SQLite experiment registry (mirroring ebiblebench)."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "experiment"


def atomic_json(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


class ResultRegistry:
    def __init__(self, root: Path) -> None:
        self.path = root / "index.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    experiment_name TEXT NOT NULL,
                    track TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model TEXT,
                    primary_metric TEXT,
                    path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    summary_json TEXT
                )
                """
            )
            conn.commit()

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path)

    def upsert(
        self,
        *,
        run_id: str,
        experiment_name: str,
        track: str,
        status: str,
        model: str,
        primary_metric: str,
        path: Path,
        created_at: str,
        summary: Mapping[str, Any] | None = None,
    ) -> None:
        now = utc_now()
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO runs (
                    run_id, experiment_name, track, status, model, primary_metric,
                    path, created_at, updated_at, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    summary_json=excluded.summary_json
                """,
                (
                    run_id,
                    experiment_name,
                    track,
                    status,
                    model,
                    primary_metric,
                    str(path),
                    created_at,
                    now,
                    json.dumps(summary, ensure_ascii=False) if summary else None,
                ),
            )
            conn.commit()

    def list(self, limit: int = 50) -> list[dict[str, Any]]:
        with self._connect() as conn:
            conn.row_factory = sqlite3.Row
            rows = conn.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        return [dict(r) for r in rows]


class RunStore:
    def __init__(self, root: Path, run_dir: Path, manifest: Mapping[str, Any]) -> None:
        self.root = root.resolve()
        self.run_dir = run_dir.resolve()
        self.manifest = dict(manifest)
        self.run_id = str(self.manifest["run_id"])
        self.trials_path = self.run_dir / "trials.jsonl"
        self._lock = threading.Lock()
        self.registry = ResultRegistry(self.root)

    @classmethod
    def create(cls, root: str | Path, name: str, signature: str, manifest: Mapping[str, Any]) -> RunStore:
        root_path = Path(root).expanduser().resolve()
        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        base_id = f"{ts}-{safe_slug(name)}-{signature[:8]}"
        run_id = base_id
        run_dir = root_path / run_id
        suffix = 1
        while run_dir.exists():
            run_id = f"{base_id}-{suffix}"
            run_dir = root_path / run_id
            suffix += 1
        run_dir.mkdir(parents=True)
        created_at = utc_now()
        full_manifest = {
            **manifest,
            "run_id": run_id,
            "created_at": created_at,
            "status": "running",
        }
        atomic_json(run_dir / "manifest.json", full_manifest)
        store = cls(root_path, run_dir, full_manifest)
        plan = full_manifest["plan"]
        store.registry.upsert(
            run_id=run_id,
            experiment_name=name,
            track=str(plan["track"]),
            status="running",
            model=str(plan["execution"]["model"]),
            primary_metric=str(plan["primary_metric"]),
            path=run_dir,
            created_at=created_at,
        )
        return store

    def append_trial(self, payload: Mapping[str, Any]) -> None:
        with self._lock, self.trials_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(payload, ensure_ascii=False) + "\n")

    def finalize(self, *, status: str, summary: Mapping[str, Any], report_md: str) -> None:
        self.manifest["status"] = status
        self.manifest["finished_at"] = utc_now()
        atomic_json(self.run_dir / "manifest.json", self.manifest)
        atomic_json(self.run_dir / "summary.json", summary)
        (self.run_dir / "report.md").write_text(report_md, encoding="utf-8")
        plan = self.manifest["plan"]
        self.registry.upsert(
            run_id=self.run_id,
            experiment_name=str(plan["name"]),
            track=str(plan["track"]),
            status=status,
            model=str(plan["execution"]["model"]),
            primary_metric=str(plan["primary_metric"]),
            path=self.run_dir,
            created_at=str(self.manifest["created_at"]),
            summary=summary,
        )
