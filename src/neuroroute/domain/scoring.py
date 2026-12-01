"""Pure utility and feasibility math.

No I/O, no model access, no framework imports. Every function is deterministic
and validated so that a malformed estimate fails loudly instead of producing a
plausible-looking number.
"""

from __future__ import annotations

import math

from neuroroute.errors import ValidationError

EPS = 1e-9


def _finite(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValidationError(f"{name} must be numeric")
    value = float(value)
    if not math.isfinite(value):
        raise ValidationError(f"{name} must be finite")
    return value


def _non_negative(value: float, name: str) -> float:
    value = _finite(value, name)
    if value < 0.0:
        raise ValidationError(f"{name} must be >= 0")
    return value


def _probability(value: float, name: str) -> float:
    value = _finite(value, name)
    if not 0.0 <= value <= 1.0:
        raise ValidationError(f"{name} must be in [0, 1]")
    return value


def expected_utility(
    *,
    success_rate: float,
    value_correct: float,
    penalty_wrong: float,
    cost_usd: float,
    latency_ms: int,
    lambda_usd: float,
    lambda_ms: float,
) -> float:
    """Expected utility of an action.

    ``U = r * V - (1 - r) * W - lambda_usd * cost - lambda_ms * latency``

    ``success_rate`` is a generic rate in [0, 1]. This function performs no
    calibration and does not know where the number came from; callers are
    responsible for passing a ``RateEstimate`` whose ``rate_type`` accurately
    says whether it is an empirical group rate, an uncalibrated heuristic, or a
    calibrated probability. The formula is deliberately provenance-agnostic.
    """

    r = _probability(success_rate, "success_rate")
    v = _non_negative(value_correct, "value_correct")
    w = _non_negative(penalty_wrong, "penalty_wrong")
    cost = _non_negative(cost_usd, "cost_usd")
    lat = _non_negative(latency_ms, "latency_ms")
    lam_usd = _non_negative(lambda_usd, "lambda_usd")
    lam_ms = _non_negative(lambda_ms, "lambda_ms")

    if v + w <= 0.0:
        raise ValidationError("value_correct + penalty_wrong must be > 0")

    return (r * v) - ((1.0 - r) * w) - (lam_usd * cost) - (lam_ms * lat)


def abstain_utility(*, penalty: float) -> float:
    """Utility of returning no answer. Always finite and non-positive."""

    return -_non_negative(penalty, "abstain_penalty")


def feasibility_violations(
    *,
    cost_usd: float,
    latency_ms: int,
    remaining_usd: float,
    remaining_ms: int,
) -> tuple[str, ...]:
    """Return the budget dimensions an action would violate, if any."""

    cost = _non_negative(cost_usd, "cost_usd")
    lat = _non_negative(latency_ms, "latency_ms")
    rem_usd = _non_negative(remaining_usd, "remaining_usd")
    rem_ms = _non_negative(remaining_ms, "remaining_ms")

    violations: list[str] = []
    if cost > rem_usd + EPS:
        violations.append("usd")
    if lat > rem_ms + EPS:
        violations.append("ms")
    return tuple(violations)


def is_feasible(
    *,
    cost_usd: float,
    latency_ms: int,
    remaining_usd: float,
    remaining_ms: int,
) -> bool:
    """True when the action fits the remaining budget exactly or comfortably."""

    return not feasibility_violations(
        cost_usd=cost_usd,
        latency_ms=latency_ms,
        remaining_usd=remaining_usd,
        remaining_ms=remaining_ms,
    )
