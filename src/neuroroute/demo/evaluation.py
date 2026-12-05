"""Read-only view over existing Phase 4 evaluation artifacts.

The dashboard must not invent evaluation data. This module only discovers
already-written run directories under ``artifacts/phase4_offline_eval`` and
returns their existing ``summary.json`` payloads. It never runs an evaluation,
never writes a file, and never reaches the network.

If the artifact directory is missing, the endpoint reports ``available: false``
instead of fabricating a result.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from neuroroute.errors import ValidationError

EVALUATION_SCHEMA_VERSION = "phase7-evaluation-view-v1"
EVALUATION_ROOT_LABEL = "artifacts/phase4_offline_eval"
EVALUATION_LIMITATIONS: tuple[str, ...] = (
    "Evaluation values are read verbatim from committed-format Phase 4 artifact summaries.",
    "These are deterministic fixture results, not real-model measurements.",
    "Accuracy is computed only over graded answers; coverage is reported alongside it.",
    "Confidence intervals are unavailable for small samples; none are invented.",
)


def _repo_root() -> Path:
    # src/neuroroute/demo/evaluation.py -> repository root
    return Path(__file__).resolve().parents[3]


def default_evaluation_root() -> Path:
    """Return the conventional artifact directory.

    The path is returned even when it does not exist so the API can report an
    explicit unavailable state instead of raising at import time.
    """

    configured = _repo_root() / "artifacts" / "phase4_offline_eval"
    if configured.exists():
        return configured
    return Path.cwd() / "artifacts" / "phase4_offline_eval"


def _safe_run_name(value: str) -> bool:
    return (
        isinstance(value, str)
        and value != ""
        and value not in {".", ".."}
        and all(char.isalnum() or char in {"-", "_", "."} for char in value)
    )


@dataclass(frozen=True, slots=True)
class EvaluationArtifactStore:
    """Discover and read existing evaluation summaries.

    ``root`` is injectable so tests can use a temporary directory. Discovered
    run names are validated again before any path is constructed.
    """

    root: Path

    def __init__(self, root: Path | None = None) -> None:
        resolved = default_evaluation_root() if root is None else Path(root)
        object.__setattr__(self, "root", resolved)

    def _run_directories(self) -> list[Path]:
        if not self.root.is_dir():
            return []
        directories: list[Path] = []
        try:
            children = sorted(self.root.iterdir())
        except OSError:
            return []
        for child in children:
            if not child.is_dir() or child.is_symlink():
                continue
            if (child / "summary.json").is_file():
                directories.append(child)
        return directories

    @staticmethod
    def _read_summary(directory: Path) -> dict[str, Any] | None:
        try:
            payload = json.loads((directory / "summary.json").read_text(encoding="utf-8"))
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return None
        return payload if isinstance(payload, dict) else None

    def list_runs(self) -> list[dict[str, Any]]:
        """Return lightweight metadata for every readable run directory."""

        runs: list[dict[str, Any]] = []
        for directory in self._run_directories():
            summary = self._read_summary(directory)
            if summary is None:
                continue
            manifest = summary.get("manifest")
            if not isinstance(manifest, dict):
                manifest = {}
            dataset = manifest.get("dataset")
            if not isinstance(dataset, dict):
                dataset = {}
            strategies = summary.get("summaries")
            runs.append(
                {
                    "run_id": str(manifest.get("run_id") or directory.name),
                    "path": directory.name,
                    "started_at": manifest.get("started_at"),
                    "dataset_split": dataset.get("split"),
                    "dataset_version": dataset.get("version"),
                    "seed": manifest.get("seed"),
                    "n_strategies": len(strategies) if isinstance(strategies, list) else 0,
                }
            )
        return runs

    def payload(self, run_id: str | None = None) -> dict[str, Any]:
        """Return the evaluation view, optionally selecting one run by name."""

        runs = self.list_runs()
        readable = self._run_directories()
        by_path = {directory.name: directory for directory in readable}
        by_run_id = {
            str(run["run_id"]): by_path[run["path"]] for run in runs if run["path"] in by_path
        }

        selected: str | None = None
        selected_summary: dict[str, Any] | None = None
        if run_id is not None:
            if not _safe_run_name(run_id):
                raise ValidationError("evaluation run id contains unsupported characters")
            directory = by_path.get(run_id) or by_run_id.get(run_id)
            if directory is None:
                raise ValidationError(f"unknown evaluation run: {run_id!r}")
            summary = self._read_summary(directory)
            if summary is None:
                raise ValidationError(f"evaluation run is unreadable: {run_id!r}")
            selected = directory.name
            selected_summary = summary
        elif runs:
            # Newest directory name wins deterministically; summaries are sorted.
            directory = by_path[runs[-1]["path"]]
            selected = directory.name
            selected_summary = self._read_summary(directory)

        return {
            "schema_version": EVALUATION_SCHEMA_VERSION,
            "available": selected_summary is not None,
            "root": EVALUATION_ROOT_LABEL,
            "selected": selected,
            "runs": runs,
            "summary": selected_summary,
            "limitations": list(EVALUATION_LIMITATIONS),
        }


__all__ = [
    "EVALUATION_LIMITATIONS",
    "EVALUATION_SCHEMA_VERSION",
    "EvaluationArtifactStore",
    "default_evaluation_root",
]
