"""Exception hierarchy for NeuroRoute-X.

Phase 1 core errors come first. Provider errors were added in Phase 2.1 when
the execution layer began; challenger and storage errors follow in their own
phases.
"""

from __future__ import annotations

import math
import re

from neuroroute.domain.enums import ProviderFailureKind

_STATUS_NAME_RE = re.compile(r"^[A-Z][A-Z0-9_]{0,63}$")


def validate_http_status(value: int | None) -> int | None:
    """Return a validated HTTP status code, or ``None`` when absent.

    Diagnostics are optional and additive. A malformed or truncated status is a
    bug in the adapter, so it fails loudly instead of being printed as if it
    were a real provider response.
    """

    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValidationError("http_status must be an int or None")
    if not 100 <= value <= 599:
        raise ValidationError("http_status must be in [100, 599]")
    return value


def validate_status_name(value: str | None) -> str | None:
    """Return a validated provider status name, or ``None`` when absent.

    Only short upper-case tokens such as ``UNAVAILABLE`` or
    ``RESOURCE_EXHAUSTED`` are accepted. This keeps arbitrary SDK text out of
    structured diagnostics and out of printed output.
    """

    if value is None:
        return None
    if not isinstance(value, str):
        raise ValidationError("status_name must be a string or None")
    name = value.strip()
    if _STATUS_NAME_RE.fullmatch(name) is None:
        raise ValidationError("status_name must be a short upper-case provider status")
    return name


class NeuroRouteError(Exception):
    """Base class for all project-specific errors."""


class ValidationError(NeuroRouteError, ValueError):
    """A domain object or configuration value violates an invariant."""


class ReservationNotFound(NeuroRouteError):
    """Reconciliation referenced a reservation that this ledger does not hold.

    Raised for unknown, already-settled, or fabricated reservation IDs so a
    caller can never "release" budget that was never reserved.
    """

    def __init__(self, reservation_id: str) -> None:
        super().__init__(f"no open reservation with id {reservation_id!r}")
        self.reservation_id = reservation_id


class BudgetExceeded(NeuroRouteError):
    """An action or settlement would exceed the per-request budget.

    The error carries the measured spend as well as the overage. Callers must
    log it; an actual overspend is never clamped or hidden.
    """

    def __init__(
        self,
        message: str,
        *,
        usd_over: float = 0.0,
        ms_over: int = 0,
        reservation_id: str | None = None,
        actual_usd: float | None = None,
        actual_ms: int | None = None,
    ) -> None:
        super().__init__(message)
        self.usd_over = usd_over
        self.ms_over = ms_over
        self.reservation_id = reservation_id
        self.actual_usd = actual_usd
        self.actual_ms = actual_ms


class ProviderError(NeuroRouteError):
    """A model-provider call failed in a way the caller must surface.

    ``provider`` is the adapter name (for example ``deterministic-mock``) and
    ``model`` is the configured model ID. Credentials must never appear in
    either field or in the message.

    ``elapsed_ms`` is measured wall-clock time when known. ``cost_usd`` is
    measured spend when known; ``None`` means **unmeasured**, not zero. Callers
    must not silently treat an unmeasured failure as a free call.

    ``http_status`` and ``status_name`` are optional, sanitized transport
    diagnostics: a numeric HTTP status and the provider's short status token
    (for example ``UNAVAILABLE``). They are never raw SDK text, headers, request
    bodies, or response bodies.
    """

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        model: str,
        kind: ProviderFailureKind = ProviderFailureKind.UNAVAILABLE,
        elapsed_ms: int | None = None,
        cost_usd: float | None = None,
        http_status: int | None = None,
        status_name: str | None = None,
    ) -> None:
        if not isinstance(message, str) or message.strip() == "":
            raise ValidationError("provider error message must be non-empty")
        if not isinstance(provider, str) or provider.strip() == "":
            raise ValidationError("provider name must be a non-empty string")
        if not isinstance(model, str) or model.strip() == "":
            raise ValidationError("model ID must be a non-empty string")
        if not isinstance(kind, ProviderFailureKind):
            raise ValidationError("kind must be a ProviderFailureKind")
        if elapsed_ms is not None:
            if isinstance(elapsed_ms, bool) or not isinstance(elapsed_ms, int):
                raise ValidationError("elapsed_ms must be an int or None")
            if elapsed_ms < 0:
                raise ValidationError("elapsed_ms must be >= 0")
        if cost_usd is not None:
            if isinstance(cost_usd, bool) or not isinstance(cost_usd, (int, float)):
                raise ValidationError("cost_usd must be numeric or None")
            if not math.isfinite(float(cost_usd)) or float(cost_usd) < 0.0:
                raise ValidationError("cost_usd must be finite and >= 0")
            if elapsed_ms is None:
                raise ValidationError("a measured cost_usd requires elapsed_ms")

        http_status_value = validate_http_status(http_status)
        status_name_value = validate_status_name(status_name)

        super().__init__(message)
        self.provider = provider
        self.model = model
        self.kind = kind
        self.elapsed_ms = elapsed_ms
        self.cost_usd = None if cost_usd is None else float(cost_usd)
        self.http_status = http_status_value
        self.status_name = status_name_value
