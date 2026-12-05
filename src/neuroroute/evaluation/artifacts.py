"""Reproducibility artifacts and run manifests for Phase 4."""

from __future__ import annotations

import hashlib
import json
import platform
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, Callable, Mapping

from neuroroute.domain.serialization import dumps, to_jsonable
from neuroroute.errors import ValidationError
from neuroroute.evaluation.cases import EvalDataset, canonical_json, sha256_text


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _text(value: object, name: str) -> str:
    _require(isinstance(value, str) and value.strip() != "", f"{name} must be a non-empty string")
    return value.strip()


def config_hash(config: Mapping[str, Any]) -> str:
    """Stable hash for a JSON-serializable config mapping."""

    for key in config:
        _require(isinstance(key, str), "config keys must be strings")
    return sha256_text(canonical_json(to_jsonable(dict(config))))


def default_clock() -> str:
    """UTC ISO-8601 timestamp. Injectable in tests for determinism."""

    return datetime.now(timezone.utc).isoformat()


@dataclass(frozen=True, slots=True)
class RunManifest:
    run_id: str
    started_at: str
    dataset_id: str
    dataset_version: str
    dataset_split: str
    dataset_checksum: str
    strategies: tuple[dict[str, Any], ...]
    config: dict[str, Any]
    config_checksum: str
    seed: int
    python_version: str
    platform: str
    notes: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "dataset": {
                "dataset_id": self.dataset_id,
                "version": self.dataset_version,
                "split": self.dataset_split,
                "checksum": self.dataset_checksum,
            },
            "strategies": [dict(s) for s in self.strategies],
            "config": dict(self.config),
            "config_checksum": self.config_checksum,
            "seed": self.seed,
            "python_version": self.python_version,
            "platform": self.platform,
            "notes": list(self.notes),
        }


def build_manifest(
    *,
    run_id: str,
    dataset: EvalDataset,
    strategies: list[Mapping[str, Any]],
    config: Mapping[str, Any],
    seed: int,
    clock: Callable[[], str] | None = None,
    notes: tuple[str, ...] = (),
) -> RunManifest:
    _text(run_id, "run_id")
    _require(isinstance(dataset, EvalDataset), "dataset must be an EvalDataset")
    _require(isinstance(seed, int) and not isinstance(seed, bool), "seed must be int")
    clock_fn = clock or default_clock
    started_at = _text(clock_fn(), "started_at")

    cfg = to_jsonable(dict(config))
    _require(isinstance(cfg, dict), "config must be a mapping that serializes to JSON object")
    cfg_hash = config_hash(dict(cfg))
    strategy_rows = [dict(to_jsonable(dict(s))) for s in strategies]  # type: ignore[arg-type]

    return RunManifest(
        run_id=run_id,
        started_at=started_at,
        dataset_id=dataset.dataset_id,
        dataset_version=dataset.version,
        dataset_split=dataset.split,
        dataset_checksum=dataset.checksum,
        strategies=tuple(strategy_rows),
        config=dict(cfg),
        config_checksum=cfg_hash,
        seed=seed,
        python_version=sys.version.split()[0],
        platform=platform.platform(),
        notes=notes,
    )


__all__ = [
    "RunManifest",
    "build_manifest",
    "config_hash",
    "default_clock",
]
