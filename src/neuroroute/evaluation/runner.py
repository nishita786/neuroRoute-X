"""Run evaluation strategies over identical cases in identical order.

The runner never grades with MathChallenger/verifier verdicts. It uses
independent graders and records counterfactuals for paired metrics.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from typing import Any, Protocol

from neuroroute.domain.models import Budget, CostEstimate
from neuroroute.domain.serialization import to_jsonable
from neuroroute.errors import ValidationError
from neuroroute.evaluation.artifacts import RunManifest, build_manifest
from neuroroute.evaluation.cases import (
    EvalDataset,
    assert_evaluation_not_used_for_tuning,
    canonical_json,
)
from neuroroute.evaluation.graders import grader_for_case
from neuroroute.evaluation.metrics import CaseEvalRecord, MetricSummary, summarize_records
from neuroroute.evaluation.strategies import StrategyCaseResult, StrategySpec


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


class Strategy(Protocol):
    spec: StrategySpec

    def config_snapshot(self) -> dict[str, Any]: ...

    async def run_case(
        self,
        *,
        case: Any,
        budget: Budget,
        estimate: CostEstimate,
        episode_id: str,
    ) -> StrategyCaseResult: ...


@dataclass(frozen=True, slots=True)
class StrategyRunSummary:
    strategy_id: str
    strategy_version: str
    description: str
    metrics: MetricSummary
    n_records: int
    n_missing_records: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "strategy_id": self.strategy_id,
            "strategy_version": self.strategy_version,
            "description": self.description,
            "metrics": self.metrics.to_dict(),
            "n_records": self.n_records,
            "n_missing_records": self.n_missing_records,
        }


@dataclass(frozen=True, slots=True)
class RunResult:
    manifest: RunManifest
    case_results: tuple[StrategyCaseResult, ...]
    summaries: tuple[StrategyRunSummary, ...]
    counterfactual_strategy_id: str | None
    paired_comparisons_complete: bool
    missing_comparisons: tuple[dict[str, Any], ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "manifest": self.manifest.to_dict(),
            "counterfactual_strategy_id": self.counterfactual_strategy_id,
            "paired_comparisons_complete": self.paired_comparisons_complete,
            "missing_comparisons": [dict(m) for m in self.missing_comparisons],
            "summaries": [s.to_dict() for s in self.summaries],
            "case_results": [r.to_dict() for r in self.case_results],
        }


def _grade_case_result(result: StrategyCaseResult) -> StrategyCaseResult:
    if result.missing or result.final_answer is None:
        return replace(result, correct=None)
    # Independent grader based on case gold; case object not on result, so
    # grading happens in runner where case is available.
    return result


def _to_metric_record(result: StrategyCaseResult) -> CaseEvalRecord:
    return CaseEvalRecord(
        case_id=result.case_id,
        strategy=result.strategy_id,
        correct=result.correct,
        cost_usd=result.cost_usd,
        latency_ms=result.latency_ms,
        intervention=result.intervention,
        counterfactual_correct=result.counterfactual_correct,
        budget_adherent=result.budget_adherent,
        missing=result.missing,
        abstained=result.abstained,
        degraded_decision=result.degraded_decision,
        verification_status=result.verification_status,
        verification_authoritative=result.verification_authoritative,
    )


EVALUATION_PURPOSE = "evaluation"
TUNING_PURPOSE = "tuning"
ALLOWED_PURPOSES = frozenset({EVALUATION_PURPOSE, TUNING_PURPOSE})
_REMOVED_ALLOW_EVAL_SPLIT_TUNING = object()
_SECRET_KEY_MARKERS = (
    "api_key",
    "apikey",
    "secret",
    "password",
    "credential",
    "authorization",
    "private_key",
)


def _validate_no_secret_keys(value: Any, *, path: str) -> None:
    if isinstance(value, dict):
        for k, v in value.items():
            key = str(k)
            lowered = key.lower()
            if any(marker in lowered for marker in _SECRET_KEY_MARKERS):
                raise ValidationError(
                    f"strategy config contains disallowed secret-like key at {path}.{key}"
                )
            _validate_no_secret_keys(v, path=f"{path}.{key}")
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _validate_no_secret_keys(v, path=f"{path}[{i}]")


def _capture_strategy_snapshot(strategy: Strategy, spec: StrategySpec) -> dict[str, Any]:
    snapshot_fn = getattr(strategy, "config_snapshot", None)
    if snapshot_fn is None or not callable(snapshot_fn):
        raise ValidationError(
            f"strategy {spec.strategy_id!r} is missing required config_snapshot()"
        )
    try:
        raw = snapshot_fn()
    except ValidationError:
        raise
    except Exception as exc:  # noqa: BLE001
        raise ValidationError(
            f"strategy {spec.strategy_id!r} config_snapshot() failed: {type(exc).__name__}"
        ) from exc

    if not isinstance(raw, dict):
        raise ValidationError(f"strategy {spec.strategy_id!r} config_snapshot() must return a dict")
    for key in raw:
        if not isinstance(key, str):
            raise ValidationError(
                f"strategy {spec.strategy_id!r} config_snapshot() keys must be strings"
            )

    try:
        jsonable = to_jsonable(raw)
    except ValidationError as exc:
        raise ValidationError(
            f"strategy {spec.strategy_id!r} config_snapshot() is not JSON-safe: {exc}"
        ) from exc
    if not isinstance(jsonable, dict):
        raise ValidationError(
            f"strategy {spec.strategy_id!r} config_snapshot() must serialize to a JSON object"
        )

    # Deterministic serialization check/fail closed on encoding issues.
    try:
        canonical_json(jsonable)
    except Exception as exc:  # noqa: BLE001
        raise ValidationError(
            f"strategy {spec.strategy_id!r} config_snapshot() is not deterministically serializable: {type(exc).__name__}"
        ) from exc

    _validate_no_secret_keys(jsonable, path=spec.strategy_id)

    sid = jsonable.get("strategy_id")
    ver = jsonable.get("strategy_version")
    if sid != spec.strategy_id:
        raise ValidationError(
            f"strategy config_snapshot strategy_id mismatch: {sid!r} != {spec.strategy_id!r}"
        )
    if ver != spec.version:
        raise ValidationError(
            f"strategy config_snapshot strategy_version mismatch for {spec.strategy_id!r}: {ver!r} != {spec.version!r}"
        )
    return jsonable


async def run_evaluation_async(
    *,
    run_id: str,
    dataset: EvalDataset,
    strategies: Sequence[Strategy],
    budget: Budget,
    estimate: CostEstimate,
    seed: int = 0,
    clock: Callable[[], str] | None = None,
    config: dict[str, Any] | None = None,
    counterfactual_strategy_id: str | None = "always_cheap",
    purpose: str,
    notes: tuple[str, ...] = (),
    allow_eval_split_tuning: object = _REMOVED_ALLOW_EVAL_SPLIT_TUNING,
) -> RunResult:
    """Run all strategies on identical cases in identical order.

    ``purpose`` is required and separates legitimate evaluation from
    tuning/selection. Eval-split datasets may be used for
    ``purpose="evaluation"`` but are rejected before any strategy executes for
    ``purpose="tuning"``.
    """

    _require(isinstance(dataset, EvalDataset), "dataset must be an EvalDataset")
    _require(isinstance(budget, Budget), "budget must be a Budget")
    _require(isinstance(estimate, CostEstimate), "estimate must be a CostEstimate")
    _require(
        isinstance(strategies, Sequence) and len(strategies) > 0, "strategies must be non-empty"
    )
    _require(isinstance(seed, int) and not isinstance(seed, bool), "seed must be int")
    user_config = dict(config or {})
    reserved_config_keys = {
        "budget",
        "estimate",
        "counterfactual_strategy_id",
        "purpose",
        "strategy_configs",
    }
    conflicting = sorted(k for k in user_config if k in reserved_config_keys)
    _require(
        not conflicting,
        "config cannot override reserved runner keys: "
        + ", ".join(conflicting)
        + ". Pass these values via run_evaluation/run_evaluation_async arguments.",
    )
    if allow_eval_split_tuning is not _REMOVED_ALLOW_EVAL_SPLIT_TUNING:
        raise ValidationError(
            "allow_eval_split_tuning was removed; it created an ineffective bypass. "
            "Use purpose='evaluation' for measurement runs or purpose='tuning' for "
            "selection/optimization runs. Eval-split tuning is rejected before strategy execution."
        )
    _require(
        isinstance(purpose, str) and purpose.strip() != "", "purpose must be a non-empty string"
    )
    purpose = purpose.strip().lower()
    _require(
        purpose in ALLOWED_PURPOSES,
        "purpose must be 'evaluation' or 'tuning'; ambiguous operation purpose is rejected",
    )
    if purpose == TUNING_PURPOSE:
        assert_evaluation_not_used_for_tuning(dataset)

    specs: list[dict[str, Any]] = []
    strategy_configs: dict[str, dict[str, Any]] = {}
    seen_ids: set[str] = set()
    for strategy in strategies:
        spec = strategy.spec
        _require(isinstance(spec, StrategySpec), "strategy.spec must be StrategySpec")
        _require(spec.strategy_id not in seen_ids, f"duplicate strategy_id: {spec.strategy_id}")
        seen_ids.add(spec.strategy_id)
        snapshot = _capture_strategy_snapshot(strategy, spec)
        strategy_configs[spec.strategy_id] = snapshot
        specs.append(
            {
                "strategy_id": spec.strategy_id,
                "version": spec.version,
                "description": spec.description,
                "config_status": "captured",
                "config": snapshot,
            }
        )
    if counterfactual_strategy_id is not None:
        _require(
            counterfactual_strategy_id in seen_ids,
            f"counterfactual_strategy_id {counterfactual_strategy_id!r} not in strategies",
        )

    run_config = {
        "budget": {"max_usd": budget.max_usd, "max_ms": budget.max_ms},
        "estimate": {"usd": estimate.usd, "latency_ms": estimate.latency_ms},
        "counterfactual_strategy_id": counterfactual_strategy_id,
        "purpose": purpose,
        "strategy_configs": strategy_configs,
        **user_config,
    }
    manifest = build_manifest(
        run_id=run_id,
        dataset=dataset,
        strategies=specs,
        config=run_config,
        seed=seed,
        clock=clock,
        notes=notes,
    )

    all_results: list[StrategyCaseResult] = []
    for case in dataset.cases:
        grader = grader_for_case(case)
        case_results: dict[str, StrategyCaseResult] = {}
        for strategy in strategies:
            episode_id = f"{run_id}:{strategy.spec.strategy_id}:{case.case_id}"
            try:
                result = await strategy.run_case(
                    case=case,
                    budget=budget,
                    estimate=estimate,
                    episode_id=episode_id,
                )
            except Exception as exc:  # noqa: BLE001 - evaluation must record failures, not crash silently
                result = StrategyCaseResult(
                    case_id=case.case_id,
                    strategy_id=strategy.spec.strategy_id,
                    strategy_version=strategy.spec.version,
                    task_type=case.task_type,
                    final_answer=None,
                    correct=None,
                    cost_usd=None,
                    latency_ms=None,
                    intervention=False,
                    intervention_kind=None,
                    counterfactual_correct=None,
                    budget_adherent=False,
                    budget_violation=False,
                    open_reservation_ids=(),
                    status="runner_error",
                    confidence_source=None,
                    confidence_score_type=None,
                    confidence_calibration_status=None,
                    confidence_value=None,
                    evidence_source="unknown",
                    model_id=None,
                    provider_id=None,
                    missing=True,
                    abstained=False,
                    degraded_decision=None,
                    notes=(f"runner_error:{type(exc).__name__}",),
                    provenance={"episode_id": episode_id, "error_type": type(exc).__name__},
                    budget_reconciled=False,
                    incomplete=True,
                )
            # Independent grading: never use verifier/challenger verdict as ground truth.
            if not result.missing and result.final_answer is not None:
                grade = grader.grade(case, result.final_answer)
                result = replace(result, correct=grade.correct)
            else:
                result = replace(result, correct=None)
            case_results[strategy.spec.strategy_id] = result

        cf_result = (
            None
            if counterfactual_strategy_id is None
            else case_results.get(counterfactual_strategy_id)
        )
        cf_correct = None if cf_result is None else cf_result.correct
        for sid, result in case_results.items():
            if counterfactual_strategy_id is not None and sid != counterfactual_strategy_id:
                result = replace(result, counterfactual_correct=cf_correct)
            all_results.append(result)

    # Summaries and paired comparison completeness
    summaries: list[StrategyRunSummary] = []
    missing_comparisons: list[dict[str, Any]] = []
    paired_complete = True
    for strategy in strategies:
        sid = strategy.spec.strategy_id
        records = [r for r in all_results if r.strategy_id == sid]
        metric_records = [_to_metric_record(r) for r in records]
        summary = summarize_records(metric_records, bootstrap_seed=seed)
        missing = sum(1 for r in records if r.missing)
        summaries.append(
            StrategyRunSummary(
                strategy_id=sid,
                strategy_version=strategy.spec.version,
                description=strategy.spec.description,
                metrics=summary,
                n_records=len(records),
                n_missing_records=missing,
            )
        )
        if counterfactual_strategy_id and sid != counterfactual_strategy_id:
            for r in records:
                if r.missing or r.counterfactual_correct is None:
                    paired_complete = False
                    missing_comparisons.append(
                        {
                            "case_id": r.case_id,
                            "strategy_id": sid,
                            "reason": "missing_record" if r.missing else "missing_counterfactual",
                        }
                    )

    return RunResult(
        manifest=manifest,
        case_results=tuple(all_results),
        summaries=tuple(summaries),
        counterfactual_strategy_id=counterfactual_strategy_id,
        paired_comparisons_complete=paired_complete if counterfactual_strategy_id else True,
        missing_comparisons=tuple(missing_comparisons),
    )


def run_evaluation(**kwargs: Any) -> RunResult:
    return asyncio.run(run_evaluation_async(**kwargs))


__all__ = [
    "RunResult",
    "StrategyRunSummary",
    "run_evaluation",
    "run_evaluation_async",
]
