"""Unit tests for the immutable budget ledger.

Reservations are identified, settle exactly once, and a measured overspend is
surfaced with the actual cost rather than clamped or hidden.
"""

from __future__ import annotations

import pytest

from neuroroute.controller.budget import BudgetState, Reservation
from neuroroute.domain.models import Budget, CostEstimate
from neuroroute.errors import BudgetExceeded, ReservationNotFound, ValidationError


def state(*, usd: float = 1.0, ms: int = 1000, spent_usd: float = 0.0, spent_ms: int = 0) -> BudgetState:
    return BudgetState(
        budget=Budget(max_usd=usd, max_ms=ms),
        spent_usd=spent_usd,
        spent_ms=spent_ms,
    )


def test_remaining_budget() -> None:
    s = state(spent_usd=0.4, spent_ms=250)
    assert s.remaining_usd == pytest.approx(0.6)
    assert s.remaining_ms == 750


def test_reserve_commits_estimate_and_returns_id() -> None:
    s = state()
    reserved, reservation_id = s.reserve(CostEstimate(usd=0.25, latency_ms=200))

    assert reservation_id == "res-1"
    assert reserved.remaining_usd == pytest.approx(0.75)
    assert reserved.remaining_ms == 800
    assert reserved.reserved_usd == pytest.approx(0.25)
    assert reserved.reserved_ms == 200
    assert reserved.open_reservation_ids == ("res-1",)

    # The ledger is immutable.
    assert s.remaining_usd == pytest.approx(1.0)
    assert s.open_reservation_ids == ()


def test_reservation_ids_are_deterministic() -> None:
    first, first_id = state().reserve(CostEstimate(usd=0.1, latency_ms=10))
    _, second_id = first.reserve(CostEstimate(usd=0.1, latency_ms=10))

    other, other_id = state().reserve(CostEstimate(usd=0.1, latency_ms=10))
    _, other_second_id = other.reserve(CostEstimate(usd=0.1, latency_ms=10))

    assert (first_id, second_id) == ("res-1", "res-2")
    assert (other_id, other_second_id) == ("res-1", "res-2")


def test_reserve_rejects_overspend() -> None:
    s = state(usd=0.1)
    with pytest.raises(BudgetExceeded) as excinfo:
        s.reserve(CostEstimate(usd=0.2, latency_ms=0))
    assert excinfo.value.usd_over == pytest.approx(0.1)
    assert excinfo.value.reservation_id is None


def test_reserve_rejects_latency_overrun() -> None:
    s = state(ms=100)
    with pytest.raises(BudgetExceeded):
        s.reserve(CostEstimate(usd=0.0, latency_ms=101))


def test_zero_budget_allows_only_zero_cost() -> None:
    s = state(usd=0.0, ms=0)
    assert s.can_afford(CostEstimate(usd=0.0, latency_ms=0))
    assert not s.can_afford(CostEstimate(usd=0.0001, latency_ms=0))
    assert not s.can_afford(CostEstimate(usd=0.0, latency_ms=1))


def test_exact_budget_is_affordable() -> None:
    s = state(usd=0.5, ms=500)
    assert s.can_afford(CostEstimate(usd=0.5, latency_ms=500))
    assert s.feasibility(CostEstimate(usd=0.5, latency_ms=500)) == (True, None)


def test_valid_reconciliation_replaces_estimate_with_actual() -> None:
    s = state()
    reserved, reservation_id = s.reserve(CostEstimate(usd=0.3, latency_ms=300))
    settled = reserved.reconcile(reservation_id, CostEstimate(usd=0.1, latency_ms=120))

    assert settled.remaining_usd == pytest.approx(0.9)
    assert settled.remaining_ms == 880
    assert settled.open_reservation_ids == ()
    assert settled.next_reservation_seq == reserved.next_reservation_seq


def test_reconciliation_cannot_release_an_unreserved_estimate() -> None:
    s = state()
    with pytest.raises(ReservationNotFound) as excinfo:
        s.reconcile("res-1", CostEstimate(usd=0.0, latency_ms=0))
    assert excinfo.value.reservation_id == "res-1"

    # A settled reservation cannot be settled again, even with an identical estimate.
    reserved, reservation_id = s.reserve(CostEstimate(usd=0.2, latency_ms=10))
    settled = reserved.reconcile(reservation_id, CostEstimate(usd=0.2, latency_ms=10))
    with pytest.raises(ReservationNotFound):
        settled.reconcile(reservation_id, CostEstimate(usd=0.2, latency_ms=10))


def test_duplicate_reconciliation_is_rejected() -> None:
    reserved, reservation_id = state().reserve(CostEstimate(usd=0.1, latency_ms=0))
    settled = reserved.reconcile(reservation_id, CostEstimate(usd=0.05, latency_ms=0))

    with pytest.raises(ReservationNotFound):
        settled.reconcile(reservation_id, CostEstimate(usd=0.05, latency_ms=0))


def test_fabricated_reservation_ids_are_rejected() -> None:
    reserved, _ = state().reserve(CostEstimate(usd=0.1, latency_ms=0))
    with pytest.raises(ReservationNotFound):
        reserved.reconcile("res-999", CostEstimate(usd=0.0, latency_ms=0))


def test_actual_overspend_is_surfaced_not_hidden() -> None:
    s = state(usd=0.2)
    reserved, reservation_id = s.reserve(CostEstimate(usd=0.1, latency_ms=0))

    actual = CostEstimate(usd=0.25, latency_ms=0)
    with pytest.raises(BudgetExceeded) as excinfo:
        reserved.reconcile(reservation_id, actual)

    error = excinfo.value
    assert error.actual_usd == pytest.approx(0.25)
    assert error.actual_ms == 0
    assert error.usd_over == pytest.approx(0.05)
    assert error.reservation_id == reservation_id
    assert "logged" in str(error)

    # The failed settlement did not pretend to succeed, and the reservation is
    # still open on the immutable pre-call state.
    assert reserved.open_reservation_ids == (reservation_id,)
    assert reserved.spent_usd == pytest.approx(0.1)
    assert reserved.remaining_usd == pytest.approx(0.1)


def test_reconciliation_can_release_unused_reservation_budget() -> None:
    reserved, reservation_id = state(usd=0.5).reserve(CostEstimate(usd=0.4, latency_ms=100))
    assert reserved.remaining_usd == pytest.approx(0.1)

    settled = reserved.reconcile(reservation_id, CostEstimate(usd=0.05, latency_ms=40))
    assert settled.remaining_usd == pytest.approx(0.45)
    assert settled.remaining_ms == 960


def test_multiple_reservations_settle_independently() -> None:
    first, first_id = state().reserve(CostEstimate(usd=0.2, latency_ms=100))
    second, second_id = first.reserve(CostEstimate(usd=0.3, latency_ms=200))

    settled_first = second.reconcile(first_id, CostEstimate(usd=0.1, latency_ms=50))
    assert settled_first.open_reservation_ids == (second_id,)
    assert settled_first.reserved_usd == pytest.approx(0.3)
    assert settled_first.remaining_usd == pytest.approx(0.6)

    settled_both = settled_first.reconcile(second_id, CostEstimate(usd=0.3, latency_ms=200))
    assert settled_both.open_reservation_ids == ()
    assert settled_both.remaining_usd == pytest.approx(0.6)


def test_constructor_rejects_invalid_spend() -> None:
    with pytest.raises(ValidationError):
        state(spent_usd=-0.1)
    with pytest.raises(ValidationError):
        state(spent_usd=1.1)
    with pytest.raises(ValidationError):
        state(spent_ms=-1)
    with pytest.raises(ValidationError):
        state(spent_ms=1001)


def test_constructor_rejects_inconsistent_reservations() -> None:
    with pytest.raises(ValidationError):
        BudgetState(
            budget=Budget(max_usd=1.0, max_ms=100),
            spent_usd=0.1,
            spent_ms=10,
            reservations=(Reservation("res-1", CostEstimate(usd=0.5, latency_ms=0)),),
        )

    with pytest.raises(ValidationError):
        BudgetState(
            budget=Budget(max_usd=1.0, max_ms=100),
            spent_usd=0.2,
            spent_ms=20,
            reservations=(
                Reservation("res-1", CostEstimate(usd=0.1, latency_ms=10)),
                Reservation("res-1", CostEstimate(usd=0.1, latency_ms=10)),
            ),
        )


def test_reconcile_validates_inputs() -> None:
    reserved, _ = state().reserve(CostEstimate(usd=0.1, latency_ms=0))
    with pytest.raises(ValidationError):
        reserved.reconcile("", CostEstimate(usd=0.0, latency_ms=0))
    with pytest.raises(ValidationError):
        reserved.reconcile("res-1", "not-a-cost")  # type: ignore[arg-type]


def test_forked_states_reuse_ids_so_histories_must_not_be_merged() -> None:
    """Deterministic IDs are per-ledger; merging two forks is unsupported.

    The constructor refuses the duplicate IDs, so an accidental merge fails
    loudly instead of conflating two distinct bookings.
    """

    parent = state()
    left, left_id = parent.reserve(CostEstimate(usd=0.1, latency_ms=10))
    right, right_id = parent.reserve(CostEstimate(usd=0.2, latency_ms=20))

    assert (left_id, right_id) == ("res-1", "res-1")
    assert left.open_reservation_ids == (left_id,)
    assert right.open_reservation_ids == (right_id,)

    with pytest.raises(ValidationError):
        BudgetState(
            budget=parent.budget,
            spent_usd=0.3,
            spent_ms=30,
            reservations=(
                Reservation(left_id, CostEstimate(usd=0.1, latency_ms=10)),
                Reservation(right_id, CostEstimate(usd=0.2, latency_ms=20)),
            ),
        )
