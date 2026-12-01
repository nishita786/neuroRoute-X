"""Stable enumerations shared across the domain, controller and records.

Values are persisted verbatim in JSONL episode logs. Renaming a value is a
schema change and must bump ``SCHEMA_VERSION`` in ``models.py``.
"""

from __future__ import annotations

from enum import StrEnum


class TaskType(StrEnum):
    MATH = "math"
    CODE = "code"


class Action(StrEnum):
    """Actions the controller may choose.

    ``REJECT`` is a safety decision taken by a pre-gate *before* utility
    ranking. It is never scored against accuracy or cost and never appears in
    ``Decision.candidates``.
    """

    ACCEPT = "accept"
    REPAIR = "repair"
    ESCALATE = "escalate"
    ABSTAIN = "abstain"
    REJECT = "reject"


class ModelTier(StrEnum):
    BASE = "base"
    STRONG = "strong"


class AnswerStage(StrEnum):
    INITIAL = "initial"
    REPAIR = "repair"
    ESCALATION = "escalation"


class FinishReason(StrEnum):
    """Why a provider stopped generating.

    ``ERROR`` means the call did not produce a usable answer, even if partial
    text was returned. ``LENGTH`` means the answer was truncated by a token
    limit and must not be treated as complete by downstream consumers.
    """

    STOP = "stop"
    LENGTH = "length"
    ERROR = "error"


class ProviderFailureKind(StrEnum):
    """Stable classification of a provider call failure.

    These values are logged with execution results. They describe *why* a call
    failed, not whether the underlying task answer was right or wrong.
    """

    TIMEOUT = "timeout"
    UNAVAILABLE = "unavailable"
    INVALID_OUTPUT = "invalid_output"
    RATE_LIMIT = "rate_limit"
    AUTH = "auth"
    INTERNAL = "internal"


class EvidenceStatus(StrEnum):
    PASS = "pass"
    FAIL = "fail"
    INCONCLUSIVE = "inconclusive"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


class ScoreType(StrEnum):
    """What a numeric score actually is.

    The distinction is load-bearing: a verifier score and an empirical group
    rate are evidence, while only a calibrated probability may be called a
    probability. See ``RateEstimate`` for the enforced pairing.
    """

    VERIFIER_SCORE = "verifier_score"
    EMPIRICAL_GROUP_RATE = "empirical_group_rate"
    UNCALIBRATED_HEURISTIC = "uncalibrated_heuristic"
    CALIBRATED_PROBABILITY = "calibrated_probability"
    BANDIT_STATISTIC = "bandit_statistic"


class CalibrationStatus(StrEnum):
    NONE = "none"
    CALIBRATED = "calibrated"


class LabelSource(StrEnum):
    GOLD_ANSWER = "gold_answer"
    UNIT_TESTS = "unit_tests"
    HUMAN = "human"
    EXTERNAL = "external"
    NONE = "none"


class LabelStrength(StrEnum):
    GOLD = "gold"
    SILVER = "silver"
    UNVERIFIED = "unverified"


class EpisodeStatus(StrEnum):
    CREATED = "created"
    GENERATED = "generated"
    CHALLENGED = "challenged"
    DECIDED = "decided"
    COMPLETED = "completed"
    FAILED = "failed"


class DecisionReason(StrEnum):
    """Auditable reason for the chosen action."""

    ACCEPT_VERIFIED_CORRECT = "accept_verified_correct"
    ACCEPT_NO_INTERVENTION_NEEDED = "accept_no_intervention_needed"
    ACCEPT_NO_FEASIBLE_INTERVENTION = "accept_no_feasible_intervention"
    ACCEPT_BELOW_GAIN_THRESHOLD = "accept_below_gain_threshold"
    REPAIR_EXPECTED_GAIN = "repair_expected_gain"
    ESCALATE_EXPECTED_GAIN = "escalate_expected_gain"
    ABSTAIN_LOW_SUCCESS_PROBABILITY = "abstain_low_success_probability"
