"""Compiled LangGraph workflow for one adaptive episode.

This module is the only place that imports LangGraph. The decision core,
execution stages, challengers and providers remain framework-agnostic and keep
working if the optional ``graph`` extra is not installed.

The graph is executed with ``ainvoke``. There is no checkpointer, no retry
policy, no loop and no persistence: a single invocation runs one episode from
``initial`` to ``finalize`` and returns the same
:class:`~neuroroute.execution.episode.AdaptiveEpisodeResult` the coordinator
would have returned.
"""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from neuroroute.challengers.base import VerificationContext
from neuroroute.controller.budget import BudgetState
from neuroroute.domain.models import CostEstimate, RateEstimate
from neuroroute.errors import ValidationError
from neuroroute.execution.episode import AdaptiveEpisodeCoordinator, AdaptiveEpisodeResult
from neuroroute.providers.base import InitialAnswerRequest
from neuroroute.workflow.nodes import (
    EpisodeGraphNodes,
    route_after_decision,
    route_after_initial,
)
from neuroroute.workflow.state import EpisodeGraphState, WorkflowResult


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


class EpisodeGraph:
    """A compiled four-node LangGraph over one injected coordinator."""

    def __init__(self, coordinator: AdaptiveEpisodeCoordinator) -> None:
        _require(
            isinstance(coordinator, AdaptiveEpisodeCoordinator),
            "coordinator must be an AdaptiveEpisodeCoordinator",
        )
        self._coordinator = coordinator
        self._nodes = EpisodeGraphNodes(coordinator)
        self._compiled = self._build()

    @property
    def coordinator(self) -> AdaptiveEpisodeCoordinator:
        return self._coordinator

    @property
    def compiled(self):
        """The compiled LangGraph object, for inspection and tests."""

        return self._compiled

    def _build(self):
        builder = StateGraph(EpisodeGraphState)
        builder.add_node("initial", self._nodes.initial)
        builder.add_node("decision", self._nodes.decision)
        builder.add_node("challenge", self._nodes.challenge)
        builder.add_node("finalize", self._nodes.finalize)

        builder.add_edge(START, "initial")
        builder.add_conditional_edges(
            "initial",
            route_after_initial,
            {"decision": "decision", "finalize": "finalize"},
        )
        builder.add_conditional_edges(
            "decision",
            route_after_decision,
            {"challenge": "challenge", "finalize": "finalize"},
        )
        # A challenge always goes straight to finalize: there is no second
        # decision, no retry and no loop back to the challenger.
        builder.add_edge("challenge", "finalize")
        builder.add_edge("finalize", END)
        return builder.compile()

    async def run(
        self,
        *,
        episode_id: str,
        request: InitialAnswerRequest,
        state: BudgetState,
        estimate: CostEstimate,
        accept_rate: RateEstimate,
        context: VerificationContext,
    ) -> WorkflowResult:
        """Execute one episode through the compiled graph."""

        self._coordinator.validate_inputs(
            episode_id=episode_id,
            request=request,
            state=state,
            estimate=estimate,
            accept_rate=accept_rate,
            context=context,
        )

        initial_state: EpisodeGraphState = {
            "episode_id": episode_id,
            "request": request,
            "state": state,
            "estimate": estimate,
            "accept_rate": accept_rate,
            "context": context,
            "trace": (),
        }
        final_state: dict[str, Any] = await self._compiled.ainvoke(initial_state)
        result = final_state.get("result")
        trace = final_state.get("trace", ())
        if not isinstance(result, AdaptiveEpisodeResult):
            raise ValidationError(
                "the graph completed without a final AdaptiveEpisodeResult"
            )
        return WorkflowResult(result=result, trace=tuple(trace))


async def run_episode_graph(
    *,
    coordinator: AdaptiveEpisodeCoordinator,
    episode_id: str,
    request: InitialAnswerRequest,
    state: BudgetState,
    estimate: CostEstimate,
    accept_rate: RateEstimate,
    context: VerificationContext,
) -> WorkflowResult:
    """Convenience wrapper that builds and runs one graph invocation."""

    return await EpisodeGraph(coordinator).run(
        episode_id=episode_id,
        request=request,
        state=state,
        estimate=estimate,
        accept_rate=accept_rate,
        context=context,
    )


#: Backwards-compatible name for the convenience wrapper.
run_workflow_episode = run_episode_graph


__all__ = ["EpisodeGraph", "run_episode_graph", "run_workflow_episode"]
