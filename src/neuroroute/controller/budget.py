"""Budget ledger with hard per-request enforcement.

Lifecycle for every paid action:

1. ``reserve(estimate)`` returns ``(new_state, reservation_id)`` and commits the
   estimate against the budget.
2. The caller performs the action.
3. ``reconcile(reservation_id, actual)`` replaces that reservation with measured
   cost.

The ledger is immutable: every operation returns a new ``BudgetState``. A
reservation can be settled exactly once. Unknown, fabricated, or already-settled
IDs raise ``ReservationNotFound``, so reconciliation can never release budget
that was never reserved.

If measured cost exceeds the budget, ``reconcile`` raises ``BudgetExceeded``
carrying the actual spend and the overage. It does not clamp the number and does
not return a settled state: the external spend happened, and the caller is
required to surface it.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

from neuroroute.domain.models import Budget, CostEstimate
from neuroroute.domain.scoring import EPS, feasibility_violations
from neuroroute.errors import BudgetExceeded, ReservationNotFound, ValidationError


@dataclass(frozen=True, slots=True)
class Reservation:
    """A committed estimate that has not yet been settled."""

    reservation_id: str
    estimate: CostEstimate

    def __post_init__(self) -> None:
        if not isinstance(self.reservation_id, str) or self.reservation_id.strip() == "":
            raise ValidationError("reservation_id must be a non-empty string")
        if not isinstance(self.estimate, CostEstimate):
            raise ValidationError("reservation estimate must be a CostEstimate")


@dataclass(frozen=True, slots=True)
class BudgetState:
    """Immutable budget ledger.

    ``spent_usd`` / ``spent_ms`` are *committed* amounts: settled actual spend
    plus open reservations. ``remaining_*`` therefore already excludes money
    reserved for in-flight work.
    """

    budget: Budget
    spent_usd: float = 0.0
    spent_ms: int = 0
    reservations: tuple[Reservation, ...] = ()
    next_reservation_seq: int = 1

    def __post_init__(self) -> None:
        if isinstance(self.spent_usd, bool) or not isinstance(self.spent_usd, (int, float)):
            raise ValidationError("spent_usd must be numeric")
        if not math.isfinite(float(self.spent_usd)):
            raise ValidationError("spent_usd must be finite")
        if self.spent_usd < 0.0:
            raise ValidationError("spent_usd must be >= 0")
        if isinstance(self.spent_ms, bool) or not isinstance(self.spent_ms, int):
            raise ValidationError("spent_ms must be int")
        if self.spent_ms < 0:
            raise ValidationError("spent_ms must be >= 0")
        if self.spent_usd > self.budget.max_usd + EPS:
            raise ValidationError("spent_usd exceeds the declared budget")
        if self.spent_ms > self.budget.max_ms:
            raise ValidationError("spent_ms exceeds the declared budget")

        if not isinstance(self.reservations, tuple) or not all(
            isinstance(r, Reservation) for r in self.reservations
        ):
            raise ValidationError("reservations must be a tuple of Reservation values")
        ids = [r.reservation_id for r in self.reservations]
        if len(ids) != len(set(ids)):
            raise ValidationError("reservation IDs must be unique")

        reserved_usd = sum(r.estimate.usd for r in self.reservations)
        reserved_ms = sum(r.estimate.latency_ms for r in self.reservations)
        if reserved_usd > float(self.spent_usd) + EPS:
            raise ValidationError("open reservations exceed committed spend (usd)")
        if reserved_ms > self.spent_ms:
            raise ValidationError("open reservations exceed committed spend (ms)")

        if isinstance(self.next_reservation_seq, bool) or not isinstance(
            self.next_reservation_seq, int
        ):
            raise ValidationError("next_reservation_seq must be int")
        if self.next_reservation_seq < 1:
            raise ValidationError("next_reservation_seq must be >= 1")

    @property
    def remaining_usd(self) -> float:
        return max(0.0, self.budget.max_usd - float(self.spent_usd))

    @property
    def remaining_ms(self) -> int:
        return max(0, self.budget.max_ms - self.spent_ms)

    @property
    def reserved_usd(self) -> float:
        return sum(r.estimate.usd for r in self.reservations)

    @property
    def reserved_ms(self) -> int:
        return sum(r.estimate.latency_ms for r in self.reservations)

    @property
    def open_reservation_ids(self) -> tuple[str, ...]:
        return tuple(r.reservation_id for r in self.reservations)

    def feasibility(self, estimate: CostEstimate) -> tuple[bool, str | None]:
        """Return ``(feasible, reason)`` for one estimated action."""

        violations = feasibility_violations(
            cost_usd=estimate.usd,
            latency_ms=estimate.latency_ms,
            remaining_usd=self.remaining_usd,
            remaining_ms=self.remaining_ms,
        )
        if not violations:
            return True, None
        return False, "+".join(violations)

    def can_afford(self, estimate: CostEstimate) -> bool:
        return self.feasibility(estimate)[0]

    def reserve(self, estimate: CostEstimate) -> tuple[BudgetState, str]:
        """Commit an estimate and return ``(new_state, reservation_id)``.

        IDs are deterministic per-ledger counters (``res-1``, ``res-2``, …), not
        globally unique identifiers. They are safe for replay and tests, and
        safe along a linear chain of states where each child is derived from
        exactly one parent.

        They are **not** safe if two states are forked from the same parent and
        their reservation histories are later merged: both children allocate
        ``res-N`` for *different* bookings. Do not merge histories across
        independently forked states. The constructor rejects duplicate IDs, so
        an attempted merge fails loudly rather than silently conflating two
        costs, but the correct usage is not to merge forks at all.
        """

        if not isinstance(estimate, CostEstimate):
            raise ValidationError("estimate must be a CostEstimate")

        feasible, _ = self.feasibility(estimate)
        if not feasible:
            usd_over = max(0.0, estimate.usd - self.remaining_usd)
            ms_over = max(0, estimate.latency_ms - self.remaining_ms)
            raise BudgetExceeded(
                "reservation exceeds remaining budget",
                usd_over=usd_over,
                ms_over=ms_over,
            )

        reservation_id = f"res-{self.next_reservation_seq}"
        reservation = Reservation(reservation_id=reservation_id, estimate=estimate)
        new_state = BudgetState(
            budget=self.budget,
            spent_usd=float(self.spent_usd) + estimate.usd,
            spent_ms=self.spent_ms + estimate.latency_ms,
            reservations=(*self.reservations, reservation),
            next_reservation_seq=self.next_reservation_seq + 1,
        )
        return new_state, reservation_id

    def reconcile(self, reservation_id: str, actual: CostEstimate) -> BudgetState:
        """Settle one open reservation with measured cost.

        Unknown or already-settled IDs raise ``ReservationNotFound``. A measured
        cost above the budget raises ``BudgetExceeded`` with the actual spend
        attached; the ledger does not accept a state that hides the overage.
        """

        if not isinstance(reservation_id, str) or reservation_id.strip() == "":
            raise ValidationError("reservation_id must be a non-empty string")
        if not isinstance(actual, CostEstimate):
            raise ValidationError("actual must be a CostEstimate")

        index = next(
            (i for i, r in enumerate(self.reservations) if r.reservation_id == reservation_id),
            None,
        )
        if index is None:
            raise ReservationNotFound(reservation_id)

        reservation = self.reservations[index]
        new_usd = float(self.spent_usd) - reservation.estimate.usd + actual.usd
        new_ms = self.spent_ms - reservation.estimate.latency_ms + actual.latency_ms

        # Both are structurally impossible: reservations are part of spent and
        # actual costs are non-negative. Kept as a guard against future edits.
        if new_usd < -EPS:
            raise ValidationError("reconciliation produced negative spend")
        if new_ms < 0:
            raise ValidationError("reconciliation produced negative latency spend")

        if new_usd > self.budget.max_usd + EPS or new_ms > self.budget.max_ms:
            raise BudgetExceeded(
                "actual cost exceeds the declared budget; external spend must be logged",
                usd_over=max(0.0, new_usd - self.budget.max_usd),
                ms_over=max(0, new_ms - self.budget.max_ms),
                reservation_id=reservation_id,
                actual_usd=actual.usd,
                actual_ms=actual.latency_ms,
            )

        remaining_reservations = (
            *self.reservations[:index],
            *self.reservations[index + 1 :],
        )
        return BudgetState(
            budget=self.budget,
            spent_usd=max(0.0, new_usd),
            spent_ms=new_ms,
            reservations=remaining_reservations,
            next_reservation_seq=self.next_reservation_seq,
        )
