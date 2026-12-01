"""Domain objects for a single inference episode.

Phase 1 is stdlib-only: frozen dataclasses with explicit invariants. Every
numeric field that could be mistaken for a probability carries a
``ScoreType``/``CalibrationStatus`` pair, or is named ``*_rate`` and typed
``RateEstimate``.

All validation raises :class:`neuroroute.errors.ValidationError`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields
from types import MappingProxyType
from typing import Any, Mapping

from neuroroute.domain.enums import (
    Action,
    AnswerStage,
    CalibrationStatus,
    DecisionReason,
    EpisodeStatus,
    EvidenceStatus,
    LabelSource,
    LabelStrength,
    ModelTier,
    ScoreType,
    TaskType,
)
from neuroroute.errors import ValidationError

SCHEMA_VERSION = "1.0"

_SUCCESS_RATE_TYPES = frozenset(
    {
        ScoreType.EMPIRICAL_GROUP_RATE,
        ScoreType.UNCALIBRATED_HEURISTIC,
        ScoreType.CALIBRATED_PROBABILITY,
    }
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _finite(value: float, name: str) -> float:
    _require(isinstance(value, (int, float)) and not isinstance(value, bool), f"{name} must be numeric")
    value = float(value)
    _require(math.isfinite(value), f"{name} must be finite")
    return value


def _non_negative(value: float, name: str) -> float:
    value = _finite(value, name)
    _require(value >= 0.0, f"{name} must be >= 0")
    return value


def _unit_interval(value: float, name: str) -> float:
    value = _finite(value, name)
    _require(0.0 <= value <= 1.0, f"{name} must be in [0, 1]")
    return value


def _validate_rate_fields(
    rate_type: ScoreType,
    calibration_status: CalibrationStatus,
    sample_size: int | None,
) -> None:
    """Enforce the honesty contract between a rate and its claimed status."""

    _require(rate_type in _SUCCESS_RATE_TYPES, f"{rate_type!r} is not a success-rate type")
    if rate_type is ScoreType.CALIBRATED_PROBABILITY:
        _require(
            calibration_status is CalibrationStatus.CALIBRATED,
            "calibrated_probability requires calibration_status=CALIBRATED",
        )
        return

    _require(
        calibration_status is CalibrationStatus.NONE,
        f"{rate_type.value} is not calibrated; calibration_status must be NONE",
    )
    if rate_type is ScoreType.EMPIRICAL_GROUP_RATE:
        _require(
            isinstance(sample_size, int) and not isinstance(sample_size, bool),
            "empirical_group_rate requires an integer sample_size",
        )
        _require(sample_size >= 1, "empirical_group_rate requires sample_size >= 1")


@dataclass(frozen=True, slots=True)
class Budget:
    """Per-request hard budget."""

    max_usd: float
    max_ms: int

    def __post_init__(self) -> None:
        _non_negative(self.max_usd, "max_usd")
        _require(isinstance(self.max_ms, int) and not isinstance(self.max_ms, bool), "max_ms must be int")
        _require(self.max_ms >= 0, "max_ms must be >= 0")


@dataclass(frozen=True, slots=True)
class CostEstimate:
    usd: float
    latency_ms: int

    def __post_init__(self) -> None:
        _non_negative(self.usd, "usd")
        _require(
            isinstance(self.latency_ms, int) and not isinstance(self.latency_ms, bool),
            "latency_ms must be int",
        )
        _require(self.latency_ms >= 0, "latency_ms must be >= 0")


@dataclass(frozen=True, slots=True)
class ModelRef:
    name: str
    tier: ModelTier
    quantization: str | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.name, str) and self.name.strip() != "", "model name must be non-empty")
        _require(isinstance(self.tier, ModelTier), "tier must be a ModelTier")


@dataclass(frozen=True, slots=True)
class RequestContext:
    query: str
    task_type: TaskType
    budget: Budget

    def __post_init__(self) -> None:
        _require(
            isinstance(self.query, str) and self.query.strip() != "",
            "query must be a non-empty string",
        )
        _require(isinstance(self.task_type, TaskType), "task_type must be a TaskType")
        _require(isinstance(self.budget, Budget), "budget must be a Budget")


@dataclass(frozen=True, slots=True)
class Answer:
    text: str
    model: ModelRef
    stage: AnswerStage
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0

    def __post_init__(self) -> None:
        _require(isinstance(self.text, str), "answer text must be a string")
        _require(isinstance(self.model, ModelRef), "model must be a ModelRef")
        _require(isinstance(self.stage, AnswerStage), "stage must be an AnswerStage")
        for name in ("tokens_in", "tokens_out", "latency_ms"):
            value = getattr(self, name)
            _require(isinstance(value, int) and not isinstance(value, bool), f"{name} must be int")
            _require(value >= 0, f"{name} must be >= 0")
        _non_negative(self.cost_usd, "cost_usd")


@dataclass(frozen=True, slots=True)
class RateEstimate:
    """A success-rate estimate whose provenance is explicitly declared.

    The numeric field is a generic rate in [0, 1]. What it *means* is determined
    by ``rate_type``:

    - ``EMPIRICAL_GROUP_RATE`` — a frequency observed on a described sample;
      requires ``sample_size``. It is evidence about a group, not a calibrated
      probability for this item.
    - ``UNCALIBRATED_HEURISTIC`` — a hand-set or model-reported value with no
      calibration artifact.
    - ``CALIBRATED_PROBABILITY`` — the only form that may be described as a
      calibrated probability, and only with
      ``calibration_status = CALIBRATED``.

    The class refuses inconsistent combinations, so a group rate cannot be
    relabelled as a probability by accident.
    """

    success_rate: float
    rate_type: ScoreType
    calibration_status: CalibrationStatus
    sample_size: int | None = None
    note: str = ""

    def __post_init__(self) -> None:
        _unit_interval(self.success_rate, "success_rate")
        _validate_rate_fields(self.rate_type, self.calibration_status, self.sample_size)

    @property
    def is_calibrated(self) -> bool:
        return self.rate_type is ScoreType.CALIBRATED_PROBABILITY


@dataclass(frozen=True, slots=True)
class EvidenceItem:
    """Output of one challenger for one answer.

    ``score`` is a verifier score in [0, 1] — evidence, never a probability.

    ``detail`` is **shallowly** immutable: the top-level mapping is wrapped in a
    read-only ``MappingProxyType`` copied from the caller's mapping, but any
    nested dicts, lists or other containers inside it are still the caller's
    objects and remain mutable. Callers must not mutate them after construction.
    Deep freezing is deferred until persistence, which will need a JSON-safe
    projection with its own recursive check.

    **Trust boundary.** ``authoritative`` means "a challenger configured as
    sound may alone override the utility ranking". It must be set by trusted
    server-side checker configuration (a future challenger registry), never
    parsed from model output, request JSON, retrieved text, or any other
    untrusted source. Phase 1 has no registry yet, so this is a contract, not an
    enforcement mechanism; see ``docs/PHASE1_REPORT.md`` §9.2.

    A trusted PASS with ``score=None`` is safe because the boolean authority —
    not the score — carries the trust. When a score is present it must clear the
    policy's ``guard_min_score``; when absent, the checker simply did not emit
    one, and the PASS status is still the checker's verdict.
    """

    challenger: str
    status: EvidenceStatus
    score: float | None = None
    score_type: ScoreType = ScoreType.VERIFIER_SCORE
    authoritative: bool = False
    detail: Mapping[str, Any] = field(default_factory=dict)
    cost_usd: float = 0.0
    latency_ms: int = 0

    def __post_init__(self) -> None:
        _require(
            isinstance(self.challenger, str) and self.challenger.strip() != "",
            "challenger must be non-empty",
        )
        _require(isinstance(self.status, EvidenceStatus), "status must be an EvidenceStatus")
        _require(
            isinstance(self.authoritative, bool),
            "authoritative must be a bool set by trusted checker configuration",
        )
        _require(
            self.score_type is ScoreType.VERIFIER_SCORE,
            "evidence score_type must be VERIFIER_SCORE; use RateEstimate for success rates",
        )
        if self.score is not None:
            _unit_interval(self.score, "evidence score")
        _non_negative(self.cost_usd, "cost_usd")
        _require(isinstance(self.detail, Mapping), "detail must be a mapping")
        object.__setattr__(self, "detail", MappingProxyType(dict(self.detail)))
        _require(
            isinstance(self.latency_ms, int)
            and not isinstance(self.latency_ms, bool)
            and self.latency_ms >= 0,
            "latency_ms must be a non-negative int",
        )

    @property
    def is_authoritative_pass(self) -> bool:
        return self.authoritative and self.status is EvidenceStatus.PASS

    @property
    def is_authoritative_failure(self) -> bool:
        return self.authoritative and self.status in (EvidenceStatus.FAIL, EvidenceStatus.ERROR)


@dataclass(frozen=True, slots=True)
class CandidateEvaluation:
    """One scored action in a decision trace.

    ``success_rate`` is a generic rate whose meaning is given by ``rate_type``
    and ``calibration_status``. It is a calibrated probability only when
    ``rate_type`` says so; never infer calibration from the field name.
    """

    action: Action
    success_rate: float | None
    rate_type: ScoreType | None
    calibration_status: CalibrationStatus
    estimated_cost_usd: float
    estimated_latency_ms: int
    expected_utility: float
    feasible: bool
    infeasible_reason: str | None = None
    sample_size: int | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.action, Action), "action must be an Action")
        _non_negative(self.estimated_cost_usd, "estimated_cost_usd")
        _require(
            isinstance(self.estimated_latency_ms, int) and self.estimated_latency_ms >= 0,
            "estimated_latency_ms must be >= 0",
        )
        _finite(self.expected_utility, "expected_utility")
        _require(isinstance(self.feasible, bool), "feasible must be bool")
        _require(
            self.feasible == (self.infeasible_reason is None),
            "infeasible_reason must be set iff the candidate is infeasible",
        )

        if self.action is Action.ABSTAIN:
            _require(
                self.success_rate is None and self.rate_type is None,
                "abstain has no success rate",
            )
            _require(
                self.calibration_status is CalibrationStatus.NONE,
                "abstain has no calibration status",
            )
            _require(self.sample_size is None, "abstain has no sample size")
            return

        _require(self.success_rate is not None, f"{self.action.value} requires a success_rate")
        _require(self.rate_type is not None, f"{self.action.value} requires a rate_type")
        _unit_interval(self.success_rate, "success_rate")
        _validate_rate_fields(self.rate_type, self.calibration_status, self.sample_size)


@dataclass(frozen=True, slots=True)
class Decision:
    """The controller's auditable output for one episode."""

    chosen_action: Action
    candidates: tuple[CandidateEvaluation, ...]
    reason: DecisionReason
    guard: str | None = None
    propensity: float = 1.0
    policy_version: str = "greedy-v1"
    budget_exhausted: bool = False
    degraded: bool = False

    def __post_init__(self) -> None:
        _require(isinstance(self.chosen_action, Action), "chosen_action must be an Action")
        _require(isinstance(self.reason, DecisionReason), "reason must be a DecisionReason")
        _require(isinstance(self.candidates, tuple), "candidates must be a tuple")
        _require(
            all(isinstance(c, CandidateEvaluation) for c in self.candidates),
            "candidates must contain CandidateEvaluation values",
        )
        _require(len(self.candidates) > 0, "a decision needs at least one candidate")
        candidate_actions = [c.action for c in self.candidates]
        _require(
            len(candidate_actions) == len(set(candidate_actions)),
            "each action may appear at most once in candidates",
        )
        _require(
            any(c.action is self.chosen_action for c in self.candidates),
            "chosen_action must appear in candidates",
        )
        chosen = next(c for c in self.candidates if c.action is self.chosen_action)
        _require(chosen.feasible, "chosen_action must be feasible")
        _unit_interval(self.propensity, "propensity")
        _require(
            isinstance(self.policy_version, str) and self.policy_version.strip() != "",
            "policy_version must be non-empty",
        )
        if self.reason is DecisionReason.ACCEPT_VERIFIED_CORRECT:
            _require(self.guard is not None, "verified-correct acceptance must name its guard")

    @property
    def chosen(self) -> CandidateEvaluation:
        return next(c for c in self.candidates if c.action is self.chosen_action)


@dataclass(frozen=True, slots=True)
class Outcome:
    """Independently validated result for the final answer.

    ``None`` means "not verified". A GOLD/SILVER label must be complete; an
    UNVERIFIED label must not pretend to know the answer's correctness.
    """

    initial_correct: bool | None
    final_correct: bool | None
    label_source: LabelSource
    label_strength: LabelStrength
    grader_id: str | None = None
    grader_version: str | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.label_source, LabelSource), "label_source must be a LabelSource")
        _require(isinstance(self.label_strength, LabelStrength), "label_strength must be a LabelStrength")

        if self.label_strength is LabelStrength.UNVERIFIED:
            _require(
                self.initial_correct is None and self.final_correct is None,
                "unverified outcomes must use None, not a guessed boolean",
            )
            _require(
                self.label_source is LabelSource.NONE,
                "unverified outcomes must use label_source=NONE",
            )
            return

        _require(
            self.label_source is not LabelSource.NONE,
            "a verified outcome needs a real label_source",
        )
        _require(
            isinstance(self.initial_correct, bool) and isinstance(self.final_correct, bool),
            "a verified outcome needs both correctness booleans",
        )

    @property
    def rescued(self) -> bool | None:
        if self.initial_correct is None or self.final_correct is None:
            return None
        return (not self.initial_correct) and self.final_correct

    @property
    def damaged(self) -> bool | None:
        if self.initial_correct is None or self.final_correct is None:
            return None
        return self.initial_correct and (not self.final_correct)

    @property
    def unchanged(self) -> bool | None:
        if self.initial_correct is None or self.final_correct is None:
            return None
        return self.initial_correct == self.final_correct


@dataclass(frozen=True, slots=True)
class CostRecord:
    """Metered cost for one stage. Estimated and actual are never merged."""

    stage: str
    estimated_usd: float
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    actual_usd: float | None = None
    model: str | None = None

    def __post_init__(self) -> None:
        _require(isinstance(self.stage, str) and self.stage.strip() != "", "stage must be non-empty")
        _non_negative(self.estimated_usd, "estimated_usd")
        if self.actual_usd is not None:
            _non_negative(self.actual_usd, "actual_usd")
        for name in ("tokens_in", "tokens_out", "latency_ms"):
            value = getattr(self, name)
            _require(isinstance(value, int) and not isinstance(value, bool), f"{name} must be int")
            _require(value >= 0, f"{name} must be >= 0")


@dataclass(frozen=True, slots=True)
class Episode:
    """Root record. Schema version is stored with every episode."""

    episode_id: str
    request: RequestContext
    status: EpisodeStatus = EpisodeStatus.CREATED
    schema_version: str = SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require(
            isinstance(self.episode_id, str) and self.episode_id.strip() != "",
            "episode_id must be non-empty",
        )
        _require(isinstance(self.request, RequestContext), "request must be a RequestContext")
        _require(isinstance(self.status, EpisodeStatus), "status must be an EpisodeStatus")
        _require(self.schema_version == SCHEMA_VERSION, "schema_version mismatch")


def model_fields(obj: Any) -> tuple[str, ...]:
    """Field names in declaration order; useful for schema tests."""

    return tuple(f.name for f in fields(obj))
