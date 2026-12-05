"""Structured verification outcomes for Phase 2.3.

This module is the foundation of the independent verification engine. It defines
what a verifier may claim about one answer and how that claim maps onto the
existing :class:`~neuroroute.domain.enums.EvidenceStatus` contract.

Deliberate non-goals of this module:

- it performs no verification itself (no arithmetic evaluation, no answer
  extraction, no code execution);
- it carries **no authority**. A result cannot promote itself into evidence that
  overrides the controller's utility ranking. Authority is a registry-owned
  decision added in a later step, and it ships disabled;
- it never imports the controller, the execution layer, or a provider adapter.

``ChallengeResult.score`` is a verifier score in ``{0.0, 1.0}`` or ``None``. It
is evidence, never a probability, and it is fully determined by the verdict:
``VERIFIED`` is ``1.0``, ``CONTRADICTED`` is ``0.0``, ``INCONCLUSIVE`` is
``None``. A partial score is rejected so a downstream consumer cannot mistake
"60% sure" for a calibrated success probability.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Mapping, Protocol, runtime_checkable

from neuroroute.domain.enums import EvidenceStatus, FinishReason, TaskType
from neuroroute.domain.models import Answer
from neuroroute.errors import ValidationError

# Detail is a structured diagnostic, not a place to park arbitrary data. Keys
# are fixed so the projection into ``EvidenceItem.detail`` stays JSON-safe and
# free of prompt or answer prose. Adding a key is a reviewed change.
DETAIL_ALLOWLIST: frozenset[str] = frozenset(
    {
        "candidates_considered",
        "case_id",
        "exit_status",
        "expected",
        "failing_case",
        "observed",
        "output_truncated",
    }
)

_MAX_DETAIL_DEPTH = 4
_MAX_DETAIL_NODES = 64


class VerificationVerdict(StrEnum):
    """What the verifier was able to establish.

    ``INCONCLUSIVE`` means "no verdict", never "probably wrong". A verifier that
    did not run, timed out, or crashed is still ``INCONCLUSIVE`` with a reason
    that reports the execution failure; see :attr:`ChallengeResult.evidence_status`.
    """

    VERIFIED = "verified"
    CONTRADICTED = "contradicted"
    INCONCLUSIVE = "inconclusive"


class VerificationReason(StrEnum):
    """Stable machine-readable reason for a verdict.

    Reasons are grouped by the checker that produces them. The timeout and
    runner reasons are reserved for the deferred execution phase and already
    map to ``UNAVAILABLE`` here, so a future runner needs no enum change.
    """

    # Arithmetic checker.
    EXACT_MATCH = "exact_match"
    VALUE_MISMATCH = "value_mismatch"
    NO_ANSWER_EXTRACTED = "no_answer_extracted"
    AMBIGUOUS_ANSWER = "ambiguous_answer"
    UNSUPPORTED_QUERY = "unsupported_query"
    UNSUPPORTED_ANSWER = "unsupported_answer"
    UNDEFINED_EXPECTED = "undefined_expected"
    INVALID_EXPRESSION = "invalid_expression"
    TRUNCATED_ANSWER = "truncated_answer"

    # Code checker (no code is executed in Phase 2.3).
    TESTS_PASSED = "tests_passed"
    TESTS_FAILED = "tests_failed"
    CANDIDATE_INVALID = "candidate_invalid"
    UNKNOWN_CASE = "unknown_case"
    EXECUTION_NOT_ENABLED = "execution_not_enabled"

    # Reserved for a separately reviewed execution phase.
    TIMEOUT = "timeout"
    RUNNER_ERROR = "runner_error"
    CHECKER_ERROR = "checker_error"


_REASON_VERDICTS: Mapping[VerificationReason, VerificationVerdict] = {
    VerificationReason.EXACT_MATCH: VerificationVerdict.VERIFIED,
    VerificationReason.TESTS_PASSED: VerificationVerdict.VERIFIED,
    VerificationReason.VALUE_MISMATCH: VerificationVerdict.CONTRADICTED,
    VerificationReason.TESTS_FAILED: VerificationVerdict.CONTRADICTED,
    VerificationReason.CANDIDATE_INVALID: VerificationVerdict.CONTRADICTED,
    VerificationReason.NO_ANSWER_EXTRACTED: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.AMBIGUOUS_ANSWER: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.UNSUPPORTED_QUERY: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.UNSUPPORTED_ANSWER: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.UNDEFINED_EXPECTED: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.INVALID_EXPRESSION: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.TRUNCATED_ANSWER: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.UNKNOWN_CASE: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.EXECUTION_NOT_ENABLED: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.TIMEOUT: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.RUNNER_ERROR: VerificationVerdict.INCONCLUSIVE,
    VerificationReason.CHECKER_ERROR: VerificationVerdict.INCONCLUSIVE,
}

_UNAVAILABLE_REASONS: frozenset[VerificationReason] = frozenset(
    {
        VerificationReason.EXECUTION_NOT_ENABLED,
        VerificationReason.TIMEOUT,
        VerificationReason.RUNNER_ERROR,
        VerificationReason.CHECKER_ERROR,
    }
)

_EXPECTED_SCORES: Mapping[VerificationVerdict, float | None] = {
    VerificationVerdict.VERIFIED: 1.0,
    VerificationVerdict.CONTRADICTED: 0.0,
    VerificationVerdict.INCONCLUSIVE: None,
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _require_text(value: str, name: str) -> str:
    _require(isinstance(value, str) and value.strip() != "", f"{name} must be a non-empty string")
    return value


def _require_enum(value: object, expected_type: type, name: str) -> None:
    _require(isinstance(value, expected_type), f"{name} must be a {expected_type.__name__}")


def _to_float(value: int | float, name: str) -> float:
    """Convert a validated numeric value to float, mapping overflow to ValidationError.

    ``float(10**400)`` raises ``OverflowError`` rather than returning infinity.
    That is a validation failure, not an implementation leak, so it is converted
    to the project's error type here.
    """

    try:
        return float(value)
    except OverflowError as exc:
        raise ValidationError(f"{name} is too large to represent as a finite float") from exc


def _validate_score(score: object, verdict: VerificationVerdict) -> float | None:
    expected = _EXPECTED_SCORES[verdict]
    if expected is None:
        _require(score is None, "an INCONCLUSIVE result must not carry a score")
        return None
    _require(score is not None, f"{verdict.value} requires score {expected}")
    _require(
        isinstance(score, (int, float)) and not isinstance(score, bool),
        "score must be a number or None",
    )
    value = _to_float(score, "score")
    _require(math.isfinite(value), "score must be finite")
    _require(
        value == expected,
        f"{verdict.value} requires score {expected}, got {value!r}",
    )
    return value


def _freeze_detail_value(
    value: object,
    *,
    key: str,
    depth: int,
    nodes: list[int],
) -> object:
    """Return an immutable copy of one detail value.

    The copy is recursive: lists and tuples become tuples, and scalars are kept
    only if they are JSON-safe and finite. Mappings, sets, bytes and arbitrary
    objects are rejected instead of being coerced, so the stored detail can
    never hide a mutable container or an exotic type.
    """

    nodes[0] += 1
    _require(
        nodes[0] <= _MAX_DETAIL_NODES,
        f"detail[{key!r}] exceeds the {_MAX_DETAIL_NODES}-value limit",
    )
    _require(depth <= _MAX_DETAIL_DEPTH, f"detail[{key!r}] is nested too deeply")

    if value is None or isinstance(value, (bool, str, int)):
        return value
    if isinstance(value, float):
        _require(math.isfinite(value), f"detail[{key!r}] contains a non-finite float")
        return value
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_detail_value(item, key=key, depth=depth + 1, nodes=nodes) for item in value
        )
    raise ValidationError(
        f"detail[{key!r}] contains an unsupported value of type {type(value).__name__}"
    )


def _freeze_detail(detail: object) -> Mapping[str, Any]:
    _require(isinstance(detail, Mapping), "detail must be a mapping")
    frozen: dict[str, Any] = {}
    nodes = [0]
    for key, value in detail.items():
        _require(isinstance(key, str), "detail keys must be strings")
        _require(key in DETAIL_ALLOWLIST, f"detail key {key!r} is not allowlisted")
        frozen[key] = _freeze_detail_value(value, key=key, depth=0, nodes=nodes)
    return MappingProxyType(frozen)


@dataclass(frozen=True, slots=True)
class VerificationContext:
    """What the verifier is allowed to know about the task.

    ``finish_reason`` is carried explicitly because :class:`Answer` does not
    record truncation; a checker must be able to refuse a ``LENGTH`` answer
    instead of verifying a partial value.

    A ``CODE`` context must name a registered benchmark case; a ``MATH`` context
    must not, because arithmetic problems are identified by their query alone.
    """

    query: str
    task_type: TaskType
    case_id: str | None = None
    finish_reason: FinishReason | None = None

    def __post_init__(self) -> None:
        _require_text(self.query, "query")
        _require_enum(self.task_type, TaskType, "task_type")
        if self.task_type is TaskType.CODE:
            _require(
                isinstance(self.case_id, str) and self.case_id.strip() != "",
                "CODE context requires a non-empty case_id",
            )
        else:
            _require(self.case_id is None, "MATH context must not carry a case_id")
        _require(
            self.finish_reason is None or isinstance(self.finish_reason, FinishReason),
            "finish_reason must be a FinishReason or None",
        )


@dataclass(frozen=True, slots=True)
class ChallengeResult:
    """One verifier's outcome for one answer.

    The object is frozen and its ``detail`` mapping is defensively copied into
    an immutable structure on construction. There is intentionally **no**
    ``authoritative`` field and no way to pass one in: evidence authority is a
    registry-owned projection decision, not a property a checker can claim.
    """

    challenger: str
    challenger_version: str
    verdict: VerificationVerdict
    reason: VerificationReason
    score: float | None
    detail: Mapping[str, Any] = field(default_factory=dict)
    latency_ms: int = 0
    cost_usd: float = 0.0

    def __post_init__(self) -> None:
        _require_text(self.challenger, "challenger")
        _require_text(self.challenger_version, "challenger_version")
        _require_enum(self.verdict, VerificationVerdict, "verdict")
        _require_enum(self.reason, VerificationReason, "reason")
        _require(
            _REASON_VERDICTS[self.reason] is self.verdict,
            f"reason {self.reason.value!r} is not valid for verdict {self.verdict.value!r}",
        )
        object.__setattr__(self, "score", _validate_score(self.score, self.verdict))

        _require(
            isinstance(self.latency_ms, int)
            and not isinstance(self.latency_ms, bool)
            and self.latency_ms >= 0,
            "latency_ms must be a non-negative int",
        )
        _require(
            isinstance(self.cost_usd, (int, float)) and not isinstance(self.cost_usd, bool),
            "cost_usd must be a number",
        )
        cost = _to_float(self.cost_usd, "cost_usd")
        _require(math.isfinite(cost), "cost_usd must be finite")
        _require(cost >= 0.0, "cost_usd must be >= 0")
        object.__setattr__(self, "cost_usd", cost)

        object.__setattr__(self, "detail", _freeze_detail(self.detail))

    @property
    def evidence_status(self) -> EvidenceStatus:
        """Project the verdict onto the existing evidence contract.

        ``INCONCLUSIVE`` stays ``INCONCLUSIVE`` when the verifier reached no
        verdict, and becomes ``UNAVAILABLE`` when the checker or runner did not
        run or failed. ``UNAVAILABLE`` is "no signal produced", never a passing
        signal, and neither status can veto a trusted pass in the controller.
        """

        if self.verdict is VerificationVerdict.VERIFIED:
            return EvidenceStatus.PASS
        if self.verdict is VerificationVerdict.CONTRADICTED:
            return EvidenceStatus.FAIL
        if self.reason in _UNAVAILABLE_REASONS:
            return EvidenceStatus.UNAVAILABLE
        return EvidenceStatus.INCONCLUSIVE

    @property
    def is_execution_unavailable(self) -> bool:
        """True when no verdict exists because execution did not produce one."""

        return self.evidence_status is EvidenceStatus.UNAVAILABLE


@runtime_checkable
class Challenger(Protocol):
    """Contract every verification component implements.

    Implementations are pure with respect to the outside world in Phase 2.3:
    no network, no model calls, and no code execution. ``verify`` is async so a
    future, separately approved execution checker can reuse the signature
    without changing callers.
    """

    name: str
    version: str

    def applies_to(self, task_type: TaskType) -> bool:
        """Return whether this challenger handles ``task_type``."""
        ...

    async def verify(self, answer: Answer, context: VerificationContext) -> ChallengeResult:
        """Produce one structured result for ``answer`` under ``context``."""
        ...
