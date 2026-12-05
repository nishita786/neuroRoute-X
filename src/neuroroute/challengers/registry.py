"""Static challenger registry and registry-owned evidence projection (Phase 3.2).

This module is the missing Phase 2.3 layer described in ``AGENTS.md``: a
source-owned registry of verification components plus the only place that may
decide whether a :class:`~neuroroute.challengers.base.ChallengeResult` becomes
*authoritative* evidence.

Design boundaries:

- the registry is static source data: no discovery, no plugins, no network, no
  filesystem lookup, no dynamic import;
- it imports the domain and the ``challengers`` package only. It deliberately
  does **not** import the controller, the execution layer, or a provider adapter,
  so importing ``neuroroute.challengers`` cannot drag in the decision path. The
  controller's ``ChallengeOption`` is built by the execution layer from the
  offers exposed here;
- ``TRUSTED_CHECKERS`` (the default projector set) ships empty, so the demo
  path projects every :class:`EvidenceItem` as non-authoritative. Phase 10 adds
  an explicit opt-in trusted-exact profile (:data:`TRUSTED_EXACT_CHECKERS`) for
  exact arithmetic checkers; only a projector configured with that set may mark
  evidence authoritative, and only for PASS/FAIL verdicts inside the checker's
  supported domain;
- planning costs are *configured* values, not measurements. The provisional
  latency numbers exist so the controller's penalty is explicit instead of a
  silent zero. They must be reviewed before any claim about performance.

Phase 3.2 admits only challengers whose marginal USD cost is known by
construction (the shipped local verifiers). A challenger with unknown USD cost
is rejected at construction rather than approximated as zero, because
``CostEstimate`` has no "unknown" representation and the ledger performs
all-or-nothing reconciliation.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from neuroroute.challengers.base import Challenger, ChallengeResult
from neuroroute.challengers.code import CodeChallenger
from neuroroute.challengers.math import MathChallenger
from neuroroute.domain.enums import (
    CalibrationStatus,
    EvidenceStatus,
    ScoreType,
    TaskType,
)
from neuroroute.domain.models import CostEstimate, EvidenceItem, RateEstimate
from neuroroute.errors import ValidationError

#: The default projector set ships empty, preserving the Phase 3.2/Phase 9 demo
#: semantics: default-projected evidence is audit-only and non-authoritative.
TRUSTED_CHECKERS: frozenset[str] = frozenset()

#: Phase 10 trusted-exact profile. These checkers are deterministic, offline,
#: and exact (Fraction arithmetic against an independent expected value), so a
#: projector explicitly configured with this set may mark PASS/FAIL evidence
#: authoritative *within the supported arithmetic domain*. Unsupported,
#: ambiguous, truncated, or otherwise inconclusive outcomes are never promoted:
#: authority is only meaningful on a PASS/FAIL verdict.
TRUSTED_EXACT_CHECKERS: frozenset[str] = frozenset({"math_benchmark", "exact_expected_benchmark"})

#: Checker identity used by the evaluation fixed-verification strategy, which
#: compares an extracted candidate against the benchmark case's independent
#: expected answer rather than the demo registry lookup.
EXACT_EXPECTED_CHECKER = "exact_expected_benchmark"
EXACT_EXPECTED_CHECKER_VERSION = "phase10-v1"

#: Every planning number below belongs to this provisional version.
PLANNING_ESTIMATE_VERSION = "phase3.2-provisional-v1"

#: USD is known to be zero because the challenger is local and makes no paid
#: API call. This is a structural fact, not a measured benchmark result.
COST_BASIS_LOCAL_NO_MARGINAL_API_COST = "local_no_marginal_api_cost"

#: Latency was chosen by configuration for planning only. It is neither a
#: measurement nor a benchmark result.
LATENCY_BASIS_CONFIGURED_PROVISIONAL = "configured_provisional_estimate"

#: No planning latency was approved; the controller charges zero. This
#: understates cost and must stay explicitly labelled.
LATENCY_BASIS_UNSPECIFIED_ZERO = "unspecified_zero"

#: Only cost bases whose USD value is known by construction may be admitted.
ADMITTED_COST_BASES: frozenset[str] = frozenset({COST_BASIS_LOCAL_NO_MARGINAL_API_COST})

# Provisional planning latencies. These are configured design values, not
# measurements of the shipped verifiers.
MATH_PLANNING_LATENCY_MS = 5
CODE_PLANNING_LATENCY_MS = 25

# Provisional outcome priors for the controller's value-of-information model.
# They are hand-set design parameters with no calibration artifact.
HEURISTIC_PASS_GIVEN_CORRECT = 0.9
HEURISTIC_FAIL_GIVEN_WRONG = 0.9

_PASS_PRIOR_NOTE = "provisional uncalibrated design prior; not a measured challenger property"
_FAIL_PRIOR_NOTE = "provisional uncalibrated design prior; not a measured challenger property"


class ChallengeAvailability(StrEnum):
    """Whether the controller may select this challenger.

    ``UNAVAILABLE`` means the verifier is registered and visible for audit but
    cannot produce a verdict in this phase, so it must not be offered to the
    adaptive controller.
    """

    AVAILABLE = "available"
    UNAVAILABLE = "unavailable"


class CheckerTrustLevel(StrEnum):
    """Explicit trust level recorded for a checker offer / evidence item.

    ``UNTRUSTED`` evidence is audit-only. ``TRUSTED_EXACT`` means the checker is
    a deterministic exact verifier whose PASS/FAIL may be authoritative when
    (and only when) the registry projector is configured with the trusted set.
    Agreement between two LLMs is never a trusted exact checker.
    """

    UNTRUSTED = "untrusted"
    TRUSTED_EXACT = "trusted_exact"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _text(value: str, name: str) -> str:
    _require(isinstance(value, str) and value.strip() != "", f"{name} must be a non-empty string")
    return value


def _heuristic(value: float, note: str) -> RateEstimate:
    return RateEstimate(
        success_rate=value,
        rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
        calibration_status=CalibrationStatus.NONE,
        sample_size=None,
        note=note,
    )


def _validate_rate(rate: RateEstimate, name: str) -> None:
    _require(isinstance(rate, RateEstimate), f"{name} must be a RateEstimate")
    if rate.rate_type is ScoreType.UNCALIBRATED_HEURISTIC:
        _require(
            rate.sample_size is None,
            f"{name}: an uncalibrated heuristic must not carry a sample_size",
        )


def trust_level_for(
    challenger: str,
    trusted_checkers: frozenset[str] = TRUSTED_CHECKERS,
) -> CheckerTrustLevel:
    """Return the trust level a projector with ``trusted_checkers`` would assign."""

    _require(
        isinstance(challenger, str) and challenger.strip() != "", "challenger must be non-empty"
    )
    _require(isinstance(trusted_checkers, frozenset), "trusted_checkers must be a frozenset")
    return (
        CheckerTrustLevel.TRUSTED_EXACT
        if challenger in trusted_checkers
        else CheckerTrustLevel.UNTRUSTED
    )


@dataclass(frozen=True, slots=True)
class ChallengeOffer:
    """One registered challenger's static offer to the decision layer.

    ``planning_cost`` is the configured estimate used for feasibility and for
    the controller's cost/latency penalty. It is never overwritten by measured
    execution data; those live on the challenge execution result.
    """

    challenger: str
    challenger_version: str
    task_type: TaskType
    availability: ChallengeAvailability
    availability_reason: str | None
    planning_cost: CostEstimate
    planning_estimate_version: str
    cost_basis: str
    latency_basis: str
    p_pass_given_correct: RateEstimate
    p_fail_given_wrong: RateEstimate
    trust_level: CheckerTrustLevel = CheckerTrustLevel.UNTRUSTED

    def __post_init__(self) -> None:
        _text(self.challenger, "challenger")
        _text(self.challenger_version, "challenger_version")
        _require(isinstance(self.task_type, TaskType), "task_type must be a TaskType")
        _require(
            isinstance(self.availability, ChallengeAvailability),
            "availability must be a ChallengeAvailability",
        )
        _require(
            isinstance(self.planning_cost, CostEstimate),
            "planning_cost must be a CostEstimate",
        )
        _text(self.planning_estimate_version, "planning_estimate_version")
        _text(self.cost_basis, "cost_basis")
        _text(self.latency_basis, "latency_basis")
        _validate_rate(self.p_pass_given_correct, "p_pass_given_correct")
        _validate_rate(self.p_fail_given_wrong, "p_fail_given_wrong")
        _require(
            isinstance(self.trust_level, CheckerTrustLevel),
            "trust_level must be a CheckerTrustLevel",
        )

        if self.availability is ChallengeAvailability.AVAILABLE:
            _require(
                self.availability_reason is None,
                "an available challenger must not carry an availability_reason",
            )
        else:
            _text(self.availability_reason or "", "availability_reason")

        _require(
            self.cost_basis in ADMITTED_COST_BASES,
            "unknown-cost challengers are not admitted in Phase 3.2 "
            f"(cost_basis {self.cost_basis!r}); declared USD cost must be known",
        )
        _require(
            self.latency_basis
            in {LATENCY_BASIS_CONFIGURED_PROVISIONAL, LATENCY_BASIS_UNSPECIFIED_ZERO},
            f"unknown latency basis {self.latency_basis!r}",
        )

    @property
    def identity(self) -> tuple[str, str]:
        return (self.challenger, self.challenger_version)

    @property
    def is_available(self) -> bool:
        return self.availability is ChallengeAvailability.AVAILABLE


@dataclass(frozen=True, slots=True)
class ChallengeOfferStatus:
    """Audit view of one offer, including why it is not selectable."""

    challenger: str
    challenger_version: str
    task_type: TaskType
    availability: ChallengeAvailability
    availability_reason: str | None
    planning_cost: CostEstimate
    planning_estimate_version: str
    cost_basis: str
    latency_basis: str
    trust_level: CheckerTrustLevel = CheckerTrustLevel.UNTRUSTED


@dataclass(frozen=True, slots=True)
class RegisteredChallenger:
    """A validated pairing of one static offer and one runnable verifier."""

    offer: ChallengeOffer
    challenger: Challenger

    def __post_init__(self) -> None:
        _require(isinstance(self.offer, ChallengeOffer), "offer must be a ChallengeOffer")
        _require(isinstance(self.challenger, Challenger), "challenger must be a Challenger")
        _require(
            self.challenger.name == self.offer.challenger,
            "registered challenger name does not match its offer",
        )
        _require(
            self.challenger.version == self.offer.challenger_version,
            "registered challenger version does not match its offer",
        )
        _require(
            self.challenger.applies_to(self.offer.task_type) is True,
            "registered challenger does not apply to the offer's task type",
        )

    @property
    def identity(self) -> tuple[str, str]:
        return self.offer.identity


class ChallengerRegistry:
    """Immutable, source-owned lookup for registered challengers.

    The registry never constructs a challenger per call and never lets a
    caller override a verifier: entries are fixed at construction.
    """

    def __init__(self, entries: tuple[RegisteredChallenger, ...]) -> None:
        _require(isinstance(entries, tuple), "entries must be a tuple")
        _require(len(entries) > 0, "a registry needs at least one entry")
        _require(
            all(isinstance(entry, RegisteredChallenger) for entry in entries),
            "entries must contain RegisteredChallenger values",
        )
        identities = [entry.identity for entry in entries]
        _require(
            len(identities) == len(set(identities)),
            "duplicate (challenger, version) entries are not allowed",
        )
        self._entries = tuple(sorted(entries, key=lambda entry: entry.identity))

    @property
    def entries(self) -> tuple[RegisteredChallenger, ...]:
        return self._entries

    def resolve(self, name: str, version: str) -> RegisteredChallenger:
        """Return the registered entry, or fail loudly for an unknown identity."""

        _text(name, "challenger")
        _text(version, "challenger_version")
        for entry in self._entries:
            if entry.identity == (name, version):
                return entry
        raise ValidationError(f"unknown challenger {name!r} version {version!r}")

    def offers_for(self, task_type: TaskType) -> tuple[ChallengeOffer, ...]:
        """Every offer for ``task_type``, including unavailable ones."""

        _require(isinstance(task_type, TaskType), "task_type must be a TaskType")
        return tuple(entry.offer for entry in self._entries if entry.offer.task_type is task_type)

    def available_offers(self, task_type: TaskType) -> tuple[ChallengeOffer, ...]:
        """Only offers the controller may select for ``task_type``."""

        return tuple(offer for offer in self.offers_for(task_type) if offer.is_available)

    def status_for(self, task_type: TaskType) -> tuple[ChallengeOfferStatus, ...]:
        """Audit view of every offer for ``task_type``."""

        return tuple(
            ChallengeOfferStatus(
                challenger=offer.challenger,
                challenger_version=offer.challenger_version,
                task_type=offer.task_type,
                availability=offer.availability,
                availability_reason=offer.availability_reason,
                planning_cost=offer.planning_cost,
                planning_estimate_version=offer.planning_estimate_version,
                cost_basis=offer.cost_basis,
                latency_basis=offer.latency_basis,
                trust_level=offer.trust_level,
            )
            for offer in self.offers_for(task_type)
        )


def _offer(
    *,
    challenger: str,
    challenger_version: str,
    task_type: TaskType,
    availability: ChallengeAvailability,
    availability_reason: str | None,
    planning_latency_ms: int,
    trust_level: CheckerTrustLevel = CheckerTrustLevel.UNTRUSTED,
) -> ChallengeOffer:
    return ChallengeOffer(
        challenger=challenger,
        challenger_version=challenger_version,
        task_type=task_type,
        availability=availability,
        availability_reason=availability_reason,
        planning_cost=CostEstimate(usd=0.0, latency_ms=planning_latency_ms),
        planning_estimate_version=PLANNING_ESTIMATE_VERSION,
        cost_basis=COST_BASIS_LOCAL_NO_MARGINAL_API_COST,
        latency_basis=LATENCY_BASIS_CONFIGURED_PROVISIONAL,
        p_pass_given_correct=_heuristic(HEURISTIC_PASS_GIVEN_CORRECT, _PASS_PRIOR_NOTE),
        p_fail_given_wrong=_heuristic(HEURISTIC_FAIL_GIVEN_WRONG, _FAIL_PRIOR_NOTE),
        trust_level=trust_level,
    )


def default_registry(*, trusted_exact_math: bool = False) -> ChallengerRegistry:
    """Build the registry: math available, code explicitly unavailable.

    ``trusted_exact_math`` records the math offer at the ``TRUSTED_EXACT`` trust
    level. It does not by itself make evidence authoritative: authority is
    decided by the :class:`EvidenceProjector` configured on the challenge
    executor (see :func:`trusted_evidence_projector`). The default remains
    ``False`` so the demo path is unchanged.

    The code challenger is registered and visible for audit, but it cannot be
    selected: its only shipped runner is ``UnavailableRunner``, so it can never
    produce a PASS/FAIL verdict. Reporting it as ``UNAVAILABLE`` here keeps the
    restriction in one place instead of relying on the controller to discover a
    non-verdict at execution time.
    """

    _require(isinstance(trusted_exact_math, bool), "trusted_exact_math must be a bool")
    math_challenger = MathChallenger()
    code_challenger = CodeChallenger()
    entries = (
        RegisteredChallenger(
            offer=_offer(
                challenger=math_challenger.name,
                challenger_version=math_challenger.version,
                task_type=TaskType.MATH,
                availability=ChallengeAvailability.AVAILABLE,
                availability_reason=None,
                planning_latency_ms=MATH_PLANNING_LATENCY_MS,
                trust_level=(
                    CheckerTrustLevel.TRUSTED_EXACT
                    if trusted_exact_math
                    else CheckerTrustLevel.UNTRUSTED
                ),
            ),
            challenger=math_challenger,
        ),
        RegisteredChallenger(
            offer=_offer(
                challenger=code_challenger.name,
                challenger_version=code_challenger.version,
                task_type=TaskType.CODE,
                availability=ChallengeAvailability.UNAVAILABLE,
                availability_reason="code_execution_not_enabled",
                planning_latency_ms=CODE_PLANNING_LATENCY_MS,
            ),
            challenger=code_challenger,
        ),
    )
    return ChallengerRegistry(entries)


@dataclass(frozen=True, slots=True)
class EvidenceProjector:
    """Registry-owned projection from a verifier result to evidence.

    Authority is decided here and nowhere else. With the default empty
    ``trusted_checkers`` every item is ``authoritative=False``. A projector
    configured with :data:`TRUSTED_EXACT_CHECKERS` marks evidence from those
    exact checkers authoritative; the projected detail records the trust level
    and whether this specific verdict is authoritative (PASS/FAIL only). A
    verdict is never converted into proof or a calibrated correctness claim.
    """

    trusted_checkers: frozenset[str] = TRUSTED_CHECKERS

    def __post_init__(self) -> None:
        _require(
            isinstance(self.trusted_checkers, frozenset),
            "trusted_checkers must be a frozenset",
        )
        _require(
            all(isinstance(name, str) and name.strip() != "" for name in self.trusted_checkers),
            "trusted_checkers must contain non-empty names",
        )

    def project(self, result: ChallengeResult) -> EvidenceItem:
        """Project one verifier result into an :class:`EvidenceItem`.

        The score is a verifier score (``1.0``/``0.0``/``None``). It is never
        converted into a success rate or a probability.
        """

        _require(isinstance(result, ChallengeResult), "result must be a ChallengeResult")

        status = result.evidence_status
        _require(
            status is not EvidenceStatus.ERROR,
            "challenge projection never emits EvidenceStatus.ERROR",
        )

        detail: dict[str, Any] = dict(result.detail)
        detail["challenger_version"] = result.challenger_version
        authoritative = result.challenger in self.trusted_checkers
        detail["checker_trust_level"] = trust_level_for(
            result.challenger, self.trusted_checkers
        ).value
        detail["verification_authoritative"] = bool(
            authoritative and status in {EvidenceStatus.PASS, EvidenceStatus.FAIL}
        )

        return EvidenceItem(
            challenger=result.challenger,
            status=status,
            score=result.score,
            authoritative=authoritative,
            detail=detail,
            cost_usd=result.cost_usd,
            latency_ms=result.latency_ms,
        )


def project_evidence(
    result: ChallengeResult,
    *,
    trusted_checkers: frozenset[str] = TRUSTED_CHECKERS,
) -> EvidenceItem:
    """Functional wrapper around :class:`EvidenceProjector`."""

    return EvidenceProjector(trusted_checkers=trusted_checkers).project(result)


def trusted_evidence_projector() -> EvidenceProjector:
    """Return a projector configured with the Phase 10 trusted-exact set."""

    return EvidenceProjector(trusted_checkers=TRUSTED_EXACT_CHECKERS)


def project_trusted_evidence(result: ChallengeResult) -> EvidenceItem:
    """Project one result with the trusted-exact set (see :data:`TRUSTED_EXACT_CHECKERS`)."""

    return trusted_evidence_projector().project(result)


__all__ = [
    "ADMITTED_COST_BASES",
    "CODE_PLANNING_LATENCY_MS",
    "COST_BASIS_LOCAL_NO_MARGINAL_API_COST",
    "ChallengeAvailability",
    "CheckerTrustLevel",
    "ChallengeOffer",
    "ChallengeOfferStatus",
    "ChallengerRegistry",
    "EXACT_EXPECTED_CHECKER",
    "EXACT_EXPECTED_CHECKER_VERSION",
    "EvidenceProjector",
    "HEURISTIC_FAIL_GIVEN_WRONG",
    "HEURISTIC_PASS_GIVEN_CORRECT",
    "LATENCY_BASIS_CONFIGURED_PROVISIONAL",
    "LATENCY_BASIS_UNSPECIFIED_ZERO",
    "MATH_PLANNING_LATENCY_MS",
    "PLANNING_ESTIMATE_VERSION",
    "RegisteredChallenger",
    "TRUSTED_CHECKERS",
    "TRUSTED_EXACT_CHECKERS",
    "default_registry",
    "project_evidence",
    "project_trusted_evidence",
    "trust_level_for",
    "trusted_evidence_projector",
]
