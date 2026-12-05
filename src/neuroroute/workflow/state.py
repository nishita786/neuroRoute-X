"""Shared state schema for the LangGraph episode.

The graph state carries the same inputs and intermediate values the existing
``AdaptiveEpisodeCoordinator`` uses. No provider, registry or policy is created
by the graph; the coordinator stays the injected execution engine.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TypedDict

from neuroroute.challengers.base import VerificationContext
from neuroroute.controller.adaptive import AdaptiveDecision
from neuroroute.controller.budget import BudgetState
from neuroroute.domain.models import Answer, CostEstimate, RateEstimate
from neuroroute.domain.serialization import to_jsonable
from neuroroute.errors import ValidationError
from neuroroute.execution.challenge import ChallengeExecutionResult
from neuroroute.execution.episode import AdaptiveEpisodeResult
from neuroroute.execution.results import ExecutionResult
from neuroroute.providers.base import InitialAnswerRequest
from neuroroute.workflow.trace import TraceEvent


class EpisodeGraphState(TypedDict, total=False):
    """State passed between graph nodes.

    ``total=False`` lets each node return only the keys it produced. Required
    inputs are validated by the runner before the graph starts.
    """

    episode_id: str
    request: InitialAnswerRequest
    state: BudgetState
    estimate: CostEstimate
    accept_rate: RateEstimate
    context: VerificationContext

    initial: ExecutionResult
    answer: Answer
    verification_context: VerificationContext
    decision: AdaptiveDecision
    challenge: ChallengeExecutionResult
    result: AdaptiveEpisodeResult

    trace: tuple[TraceEvent, ...]
    route: str


@dataclass(frozen=True, slots=True)
class WorkflowResult:
    """The coordinator's result plus the trace of the graph that produced it."""

    result: AdaptiveEpisodeResult
    trace: tuple[TraceEvent, ...]

    def __post_init__(self) -> None:
        if not isinstance(self.result, AdaptiveEpisodeResult):
            raise ValidationError("result must be an AdaptiveEpisodeResult")
        if not isinstance(self.trace, tuple) or not all(
            isinstance(event, TraceEvent) for event in self.trace
        ):
            raise ValidationError("trace must be a tuple of TraceEvent values")

    @property
    def node_sequence(self) -> tuple[str, ...]:
        """Node names in execution order, derived from the actual trace."""

        return tuple(event.node for event in self.trace)

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-safe projection for inspection and API payloads."""

        return {
            "result": to_jsonable(self.result),
            "trace": [event.to_dict() for event in self.trace],
            "node_sequence": list(self.node_sequence),
        }


__all__ = ["EpisodeGraphState", "WorkflowResult"]
