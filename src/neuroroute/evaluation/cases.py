"""Versioned evaluation case schemas, loading, and validation.

Datasets are static JSON artifacts. They are loaded, validated, and checksummed
before any strategy runs. Evaluation cases are development or evaluation split
data; evaluation-split cases must never be used to tune thresholds, policy
parameters, or accept rates.

The gold answer stored here is the independent grading target. It is not derived
from a MathChallenger verdict, and challenger outcomes must not replace it.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping

from neuroroute.domain.enums import TaskType
from neuroroute.errors import ValidationError

EVAL_CASE_SCHEMA_VERSION = "eval-case-v1"
SUPPORTED_SPLITS = frozenset({"dev", "eval", "fixture"})


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _text(value: object, name: str) -> str:
    _require(isinstance(value, str) and value.strip() != "", f"{name} must be a non-empty string")
    return value.strip()


def _mapping(value: object, name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be a mapping")
    for key in value:
        _require(isinstance(key, str), f"{name} keys must be strings")
    return value


def canonical_json(value: Any) -> str:
    """Stable JSON encoding for checksums and manifests."""

    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_text(value: str) -> str:
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


@dataclass(frozen=True, slots=True)
class EvalCase:
    """One deterministic evaluation case.

    ``gold_answer`` is the independent ground-truth target for grading. It is a
    normalized text value so graders can be explicit about comparison rules.
    ``fixture_self_reported_confidence`` is an optional fixture signal for the
    confidence-threshold baseline; it is an uncalibrated heuristic input, never a
    calibrated probability.
    """

    case_id: str
    task_type: TaskType
    query: str
    gold_answer: str
    fixture_self_reported_confidence: float | None = None
    metadata: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        case_id = _text(self.case_id, "case_id")
        query = _text(self.query, "query")
        gold_answer = _text(self.gold_answer, "gold_answer")
        _require(isinstance(self.task_type, TaskType), "task_type must be a TaskType")

        confidence = self.fixture_self_reported_confidence
        if confidence is not None:
            _require(
                isinstance(confidence, (int, float)) and not isinstance(confidence, bool),
                "fixture_self_reported_confidence must be numeric",
            )
            confidence_f = float(confidence)
            _require(
                confidence_f == confidence_f and confidence_f not in (float("inf"), float("-inf")),
                "fixture_self_reported_confidence must be finite",
            )
            _require(
                0.0 <= confidence_f <= 1.0,
                "fixture_self_reported_confidence must be in [0, 1]",
            )
            object.__setattr__(self, "fixture_self_reported_confidence", confidence_f)

        metadata = None
        if self.metadata is not None:
            raw = _mapping(self.metadata, "metadata")
            metadata = json.loads(canonical_json(dict(raw)))
            object.__setattr__(self, "metadata", metadata)

        object.__setattr__(self, "case_id", case_id)
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "gold_answer", gold_answer)

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "case_id": self.case_id,
            "task_type": self.task_type.value,
            "query": self.query,
            "gold_answer": self.gold_answer,
        }
        if self.fixture_self_reported_confidence is not None:
            payload["fixture_self_reported_confidence"] = self.fixture_self_reported_confidence
        if self.metadata is not None:
            payload["metadata"] = dict(self.metadata)
        return payload


@dataclass(frozen=True, slots=True)
class EvalDataset:
    """A versioned, immutable evaluation dataset."""

    dataset_id: str
    version: str
    split: str
    cases: tuple[EvalCase, ...]
    schema_version: str = EVAL_CASE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        dataset_id = _text(self.dataset_id, "dataset_id")
        version = _text(self.version, "version")
        split = _text(self.split, "split").lower()
        schema_version = _text(self.schema_version, "schema_version")
        _require(split in SUPPORTED_SPLITS, f"unsupported split: {split!r}")
        _require(isinstance(self.cases, tuple), "cases must be a tuple")
        _require(len(self.cases) > 0, "dataset must contain at least one case")
        _require(
            all(isinstance(case, EvalCase) for case in self.cases),
            "cases must contain EvalCase values",
        )
        case_ids = [case.case_id for case in self.cases]
        _require(len(case_ids) == len(set(case_ids)), "duplicate case_id in dataset")

        object.__setattr__(self, "dataset_id", dataset_id)
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "split", split)
        object.__setattr__(self, "schema_version", schema_version)

    @property
    def checksum(self) -> str:
        return dataset_checksum(self)

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "dataset_id": self.dataset_id,
            "version": self.version,
            "split": self.split,
            "cases": [case.to_dict() for case in self.cases],
        }


def dataset_checksum(dataset: EvalDataset) -> str:
    """Hash the canonical dataset payload, excluding derived checksum fields."""

    payload = dataset.to_dict()
    return sha256_text(canonical_json(payload))


def case_from_dict(raw: object) -> EvalCase:
    data = dict(_mapping(raw, "case"))
    case_id = _text(data.get("case_id"), "case_id")
    task_type_raw = _text(data.get("task_type"), "task_type")
    try:
        task_type = TaskType(task_type_raw)
    except ValueError as exc:
        raise ValidationError(f"unsupported task_type: {task_type_raw!r}") from exc
    query = _text(data.get("query"), "query")
    gold_answer = _text(data.get("gold_answer"), "gold_answer")
    confidence = data.get("fixture_self_reported_confidence")
    metadata = data.get("metadata")
    if metadata is not None:
        metadata = dict(_mapping(metadata, "metadata"))

    allowed = {
        "case_id",
        "task_type",
        "query",
        "gold_answer",
        "fixture_self_reported_confidence",
        "metadata",
    }
    unknown = sorted(set(data) - allowed)
    _require(not unknown, f"unknown case fields: {unknown!r}")

    return EvalCase(
        case_id=case_id,
        task_type=task_type,
        query=query,
        gold_answer=gold_answer,
        fixture_self_reported_confidence=confidence,
        metadata=metadata,
    )


def dataset_from_dict(raw: object) -> EvalDataset:
    data = dict(_mapping(raw, "dataset"))
    allowed = {"schema_version", "dataset_id", "version", "split", "cases"}
    unknown = sorted(set(data) - allowed)
    _require(not unknown, f"unknown dataset fields: {unknown!r}")

    schema_version = _text(data.get("schema_version", EVAL_CASE_SCHEMA_VERSION), "schema_version")
    _require(
        schema_version == EVAL_CASE_SCHEMA_VERSION,
        f"unsupported schema_version: {schema_version!r}",
    )
    dataset_id = _text(data.get("dataset_id"), "dataset_id")
    version = _text(data.get("version"), "version")
    split = _text(data.get("split"), "split")
    cases_raw = data.get("cases")
    _require(isinstance(cases_raw, list), "cases must be a list")
    cases = tuple(case_from_dict(item) for item in cases_raw)

    return EvalDataset(
        dataset_id=dataset_id,
        version=version,
        split=split,
        cases=cases,
        schema_version=schema_version,
    )


def load_dataset(path: str | Path) -> EvalDataset:
    """Load and validate a dataset JSON file."""

    path = Path(path)
    _require(path.exists(), f"dataset file does not exist: {path}")
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValidationError(f"invalid dataset JSON: {path}") from exc
    return dataset_from_dict(raw)


def assert_evaluation_not_used_for_tuning(dataset: EvalDataset) -> None:
    """Guardrail: eval split must not be used for parameter tuning."""

    _require(isinstance(dataset, EvalDataset), "dataset must be an EvalDataset")
    _require(
        dataset.split != "eval",
        "evaluation split may not be used for tuning thresholds, policy parameters, or accept rates",
    )


__all__ = [
    "EVAL_CASE_SCHEMA_VERSION",
    "EvalCase",
    "EvalDataset",
    "SUPPORTED_SPLITS",
    "assert_evaluation_not_used_for_tuning",
    "canonical_json",
    "case_from_dict",
    "dataset_checksum",
    "dataset_from_dict",
    "load_dataset",
    "sha256_text",
]
