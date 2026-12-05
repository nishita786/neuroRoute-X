from __future__ import annotations

import json
from pathlib import Path

import pytest

from neuroroute.domain.enums import TaskType
from neuroroute.errors import ValidationError
from neuroroute.evaluation.cases import (
    EVAL_CASE_SCHEMA_VERSION,
    EvalCase,
    EvalDataset,
    assert_evaluation_not_used_for_tuning,
    case_from_dict,
    dataset_checksum,
    dataset_from_dict,
    load_dataset,
)


FIXTURE_DIR = Path(__file__).resolve().parents[1] / "fixtures" / "evaluation"


def sample_case(case_id: str = "case-1", **overrides: object) -> EvalCase:
    payload: dict[str, object] = {
        "case_id": case_id,
        "task_type": TaskType.MATH,
        "query": "What is 2 + 2?",
        "gold_answer": "4",
        "fixture_self_reported_confidence": 0.9,
        "metadata": {"source": "fixture"},
    }
    payload.update(overrides)
    return EvalCase(**payload)  # type: ignore[arg-type]


def sample_dataset(split: str = "dev", **overrides: object) -> EvalDataset:
    payload: dict[str, object] = {
        "dataset_id": "math_eval_fixture",
        "version": "v1",
        "split": split,
        "cases": (sample_case("case-1"), sample_case("case-2", query="What is 6 * 7?", gold_answer="42")),
    }
    payload.update(overrides)
    return EvalDataset(**payload)  # type: ignore[arg-type]


def test_loads_versioned_fixture_datasets() -> None:
    dev = load_dataset(FIXTURE_DIR / "math_eval_v1_dev.json")
    eval_ds = load_dataset(FIXTURE_DIR / "math_eval_v1_eval.json")

    assert dev.dataset_id == "math_eval_fixture"
    assert dev.version == "v1"
    assert dev.split == "dev"
    assert eval_ds.split == "eval"
    assert len(dev.cases) == 3
    assert len(eval_ds.cases) == 3
    assert dev.checksum != eval_ds.checksum


def test_case_requires_independent_gold_and_valid_confidence() -> None:
    case = sample_case()
    assert case.gold_answer == "4"
    assert case.fixture_self_reported_confidence == 0.9

    with pytest.raises(ValidationError, match="gold_answer"):
        sample_case(gold_answer=" ")
    with pytest.raises(ValidationError, match=r"\[0, 1\]"):
        sample_case(fixture_self_reported_confidence=1.1)
    with pytest.raises(ValidationError, match="finite"):
        sample_case(fixture_self_reported_confidence=float("nan"))


def test_dataset_rejects_duplicate_case_ids() -> None:
    with pytest.raises(ValidationError, match="duplicate case_id"):
        EvalDataset(
            dataset_id="ds",
            version="v1",
            split="dev",
            cases=(sample_case("dup"), sample_case("dup", query="What is 1+1?", gold_answer="2")),
        )


def test_dataset_rejects_unknown_split_and_schema() -> None:
    with pytest.raises(ValidationError, match="unsupported split"):
        sample_dataset(split="train")

    raw = sample_dataset().to_dict()
    raw["schema_version"] = "eval-case-v999"
    with pytest.raises(ValidationError, match="schema_version"):
        dataset_from_dict(raw)


def test_case_from_dict_rejects_unknown_fields_and_task_type() -> None:
    raw = sample_case().to_dict()
    raw["surprise"] = "nope"
    with pytest.raises(ValidationError, match="unknown case fields"):
        case_from_dict(raw)

    raw = sample_case().to_dict()
    raw["task_type"] = "unknown"
    with pytest.raises(ValidationError, match="task_type"):
        case_from_dict(raw)


def test_dataset_checksum_is_stable_and_content_sensitive() -> None:
    ds1 = sample_dataset()
    ds2 = dataset_from_dict(json.loads(json.dumps(ds1.to_dict())))
    assert ds1.checksum == ds2.checksum
    assert ds2.checksum == dataset_checksum(ds2)

    changed = dataset_from_dict({**ds1.to_dict(), "version": "v2"})
    assert changed.checksum != ds1.checksum


def test_eval_split_cannot_be_used_for_tuning() -> None:
    eval_ds = sample_dataset(split="eval")
    assert_evaluation_not_used_for_tuning(sample_dataset(split="dev"))

    with pytest.raises(ValidationError, match="evaluation split may not be used"):
        assert_evaluation_not_used_for_tuning(eval_ds)


def test_load_dataset_rejects_invalid_json(tmp_path: Path) -> None:
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ValidationError, match="invalid dataset JSON"):
        load_dataset(path)


def test_dataset_round_trip_preserves_metadata_and_schema() -> None:
    ds = load_dataset(FIXTURE_DIR / "math_eval_v1_dev.json")
    raw = ds.to_dict()
    assert raw["schema_version"] == EVAL_CASE_SCHEMA_VERSION
    loaded = dataset_from_dict(raw)
    assert loaded == ds
    assert loaded.cases[0].metadata == {"source": "fixture", "difficulty": "easy"}
