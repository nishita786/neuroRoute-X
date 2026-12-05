"""Actual LangGraph nodes for one adaptive episode.

Each node is a thin adapter over a stage on
:class:`neuroroute.execution.episode.AdaptiveEpisodeCoordinator`. The node owns
only orchestration and trace emission; the coordinator owns the decision,
challenge, budget and post-challenge semantics.

There are exactly four nodes and no loops:

``initial -> (decision | finalize)``
``decision -> (challenge | finalize)``
``challenge -> finalize``
``finalize -> END``
"""

from __future__ import annotations

import time
from typing import Any

from neuroroute.controller.adaptive import AdaptiveAction
from neuroroute.domain.enums import EvidenceStatus
from neuroroute.execution.challenge import ChallengeBudgetStatus
from neuroroute.execution.episode import AdaptiveEpisodeCoordinator
from neuroroute.execution.results import ExecutionStatus
from neuroroute.workflow.state import EpisodeGraphState
from neuroroute.workflow.trace import TraceEvent, TraceStatus


def _elapsed_ms(started: float) -> float:
    return round((time.perf_counter() - started) * 1000.0, 3)


def _append_trace(
    state: EpisodeGraphState,
    event: TraceEvent,
) -> tuple[TraceEvent, ...]:
    return (*state.get("trace", ()), event)


def _challenge_status(challenge: Any) -> TraceStatus:
    if challenge.failure is not None:
        return TraceStatus.DEGRADED
    if challenge.budget_status is not ChallengeBudgetStatus.SETTLED:
        return TraceStatus.DEGRADED
    return TraceStatus.OK


def _challenge_verification_status(challenge: Any) -> str | None:
    if challenge.evidence is not None:
        return challenge.evidence.status.value
    if challenge.failure is not None:
        return challenge.failure.verification_status.value
    return EvidenceStatus.UNAVAILABLE.value


class EpisodeGraphNodes:
    """Node callables bound to one injected coordinator."""

    def __init__(self, coordinator: AdaptiveEpisodeCoordinator) -> None:
        self._coordinator = coordinator

    async def initial(self, state: EpisodeGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        initial = await self._coordinator.initial_stage(
            request=state["request"],
            state=state["state"],
            estimate=state["estimate"],
        )
        succeeded = initial.status is ExecutionStatus.SUCCESS
        route = "decision" if succeeded else "finalize"
        event = TraceEvent(
            node="initial",
            status=TraceStatus.OK if succeeded else TraceStatus.DEGRADED,
            route=route,
            duration_ms=_elapsed_ms(started),
            summary=(
                "initial inference succeeded"
                if succeeded
                else "initial inference did not succeed; decision skipped"
            ),
            detail={
                "status": initial.status.value,
                "failure_code": (
                    None if initial.failure is None else initial.failure.code.value
                ),
                "spent_usd": initial.budget.spent_usd,
                "spent_ms": initial.budget.spent_ms,
            },
        )
        return {
            "initial": initial,
            "route": route,
            "trace": _append_trace(state, event),
        }

    async def decision(self, state: EpisodeGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        initial = state["initial"]
        answer, verification_context = self._coordinator.successful_initial(
            context=state["context"],
            initial=initial,
        )
        decision = self._coordinator.decision_stage(
            initial=initial,
            accept_rate=state["accept_rate"],
            task_type=state["context"].task_type,
        )
        route = (
            "challenge"
            if decision.chosen_action is AdaptiveAction.CHALLENGE
            else "finalize"
        )
        event = TraceEvent(
            node="decision",
            status=TraceStatus.OK,
            route=route,
            duration_ms=_elapsed_ms(started),
            summary=f"adaptive controller chose {decision.chosen_action.value}",
            detail={
                "chosen_action": decision.chosen_action.value,
                "terminal_reason": decision.terminal_reason.value,
                "degraded": decision.degraded,
                "challenger": decision.challenger,
                "challenger_version": decision.challenger_version,
                "policy_version": decision.policy_version,
            },
        )
        return {
            "answer": answer,
            "verification_context": verification_context,
            "decision": decision,
            "route": route,
            "trace": _append_trace(state, event),
        }

    async def challenge(self, state: EpisodeGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        challenge = await self._coordinator.challenge_stage(
            decision=state["decision"],
            answer=state["answer"],
            verification_context=state["verification_context"],
            initial=state["initial"],
        )
        event = TraceEvent(
            node="challenge",
            status=_challenge_status(challenge),
            route="finalize",
            duration_ms=_elapsed_ms(started),
            summary=f"{challenge.challenger} finished with {challenge.budget_status.value}",
            detail={
                "challenger": challenge.challenger,
                "challenger_version": challenge.challenger_version,
                "verification_status": _challenge_verification_status(challenge),
                "budget_status": challenge.budget_status.value,
                "failure_code": (
                    None if challenge.failure is None else challenge.failure.code.value
                ),
                "overspend_usd": challenge.overspend_usd,
                "overspend_ms": challenge.overspend_ms,
                "reservation_is_open": challenge.reservation_is_open,
            },
        )
        return {
            "challenge": challenge,
            "route": "finalize",
            "trace": _append_trace(state, event),
        }

    async def finalize(self, state: EpisodeGraphState) -> dict[str, Any]:
        started = time.perf_counter()
        initial = state["initial"]

        if initial.status is not ExecutionStatus.SUCCESS:
            result = self._coordinator.initial_failure_result(
                episode_id=state["episode_id"],
                context=state["context"],
                initial=initial,
            )
            source = "initial_failure"
        elif "challenge" in state:
            result = self._coordinator.challenge_result(
                episode_id=state["episode_id"],
                context=state["context"],
                initial=initial,
                decision=state["decision"],
                challenge=state["challenge"],
                accept_rate=state["accept_rate"],
            )
            source = "post_challenge"
        else:
            result = self._coordinator.no_challenge_result(
                episode_id=state["episode_id"],
                context=state["context"],
                initial=initial,
                decision=state["decision"],
                accept_rate=state["accept_rate"],
            )
            source = "no_challenge"

        event = TraceEvent(
            node="finalize",
            status=TraceStatus.OK,
            route="end",
            duration_ms=_elapsed_ms(started),
            summary=f"final action {result.action.value}: {result.reason.value}",
            detail={
                "source": source,
                "action": result.action.value,
                "reason": result.reason.value,
                "challenges_used": result.challenges_used,
                "degraded": result.degraded,
                "degraded_reason": result.degraded_reason,
                "budget_violation": result.budget_violation,
                "controller_degraded": result.controller_degraded,
            },
        )
        return {
            "result": result,
            "route": "end",
            "trace": _append_trace(state, event),
        }


def route_after_initial(state: EpisodeGraphState) -> str:
    """Conditional edge: only a successful initial call may reach decision."""

    return state["route"]


def route_after_decision(state: EpisodeGraphState) -> str:
    """Conditional edge: only an explicit CHALLENGE may reach the challenger."""

    return state["route"]


__all__ = [
    "EpisodeGraphNodes",
    "route_after_decision",
    "route_after_initial",
]
