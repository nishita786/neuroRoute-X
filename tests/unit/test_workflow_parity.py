"""Unit tests for the real LangGraph episode workflow (Phase 6).

These tests are offline. They use the deterministic demo providers and explicit
test doubles only. No live provider, network request, candidate-code execution
or billing path is reachable.

The central guarantee is parity: for every scenario the graph must return the
same ``AdaptiveEpisodeResult`` as the existing coordinator, and the trace must
come from the nodes that actually ran.
"""

from __future__ import annotations

import asyncio
import json
from dataclasses import replace

import pytest

from neuroroute.challengers.base import (
    ChallengeResult,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.registry import (
    ChallengeAvailability,
    ChallengerRegistry,
    RegisteredChallenger,
    default_registry,
)
from neuroroute.controller.adaptive import AdaptivePolicy
from neuroroute.controller.budget import BudgetState
from neuroroute.demo.service import (
    DEMO_ACCEPT_RATE,
    DEMO_BUDGET,
    DEMO_ESTIMATE,
    DEMO_SCENARIOS,
    build_default_coordinator,
)
from neuroroute.domain.enums import (
    AnswerStage,
    CalibrationStatus,
    FinishReason,
    ProviderFailureKind,
    ScoreType,
    TaskType,
)
from neuroroute.domain.models import Budget, CostEstimate, RateEstimate
from neuroroute.domain.serialization import to_jsonable
from neuroroute.errors import ProviderError
from neuroroute.execution.challenge import ChallengeExecutor
from neuroroute.execution.episode import AdaptiveEpisodeCoordinator
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.providers.base import Completion, InitialAnswerRequest
from neuroroute.providers.fake import (
    DEFAULT_BASE_MODEL,
    MockEscalationProvider,
    MockRepairProvider,
)
try:
    from neuroroute.workflow import EpisodeGraph, TraceStatus, WorkflowResult
except ModuleNotFoundError:  # pragma: no cover - optional extra not installed
    pytest.skip(
        "LangGraph optional extra is not installed; install .[graph]",
        allow_module_level=True,
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def heuristic(rate: float = 0.9) -> RateEstimate:
    return RateEstimate(
        success_rate=rate,
        rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
        calibration_status=CalibrationStatus.NONE,
        sample_size=None,
        note="test fixture rate; no calibration artifact exists",
    )


class FixedInitial:
    """Deterministic initial provider with configurable accounting."""

    def __init__(
        self,
        text: str = "Answer: 4",
        *,
        cost_usd: float = 0.0,
        latency_ms: int = 5,
        failure: ProviderFailureKind | None = None,
    ) -> None:
        self.text = text
        self.cost_usd = cost_usd
        self.latency_ms = latency_ms
        self.failure = failure
        self.calls = 0

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        self.calls += 1
        if self.failure is not None:
            raise ProviderError(
                "fixed initial provider configured to fail",
                provider="fake",
                model=DEFAULT_BASE_MODEL.name,
                kind=self.failure,
                elapsed_ms=self.latency_ms,
            )
        return Completion(
            text=self.text,
            model=DEFAULT_BASE_MODEL,
            stage=AnswerStage.INITIAL,
            tokens_in=3,
            tokens_out=5,
            latency_ms=self.latency_ms,
            cost_usd=self.cost_usd,
            finish_reason=FinishReason.STOP,
        )


class SlowPassChallenger:
    """Fake verifier that settles measured latency above the episode budget."""

    name = "slow_pass_challenger"
    version = "v1"

    def applies_to(self, task_type: TaskType) -> bool:
        return task_type is TaskType.MATH

    async def verify(self, answer, context: VerificationContext) -> ChallengeResult:
        return ChallengeResult(
            challenger=self.name,
            challenger_version=self.version,
            verdict=VerificationVerdict.VERIFIED,
            reason=VerificationReason.EXACT_MATCH,
            score=1.0,
            detail={},
            latency_ms=500,
            cost_usd=0.0,
        )


def slow_pass_registry() -> ChallengerRegistry:
    base = default_registry().offers_for(TaskType.MATH)[0]
    offer = replace(
        base,
        challenger=SlowPassChallenger.name,
        challenger_version=SlowPassChallenger.version,
        availability=ChallengeAvailability.AVAILABLE,
        availability_reason=None,
        planning_cost=CostEstimate(usd=0.0, latency_ms=5),
    )
    return ChallengerRegistry(
        (RegisteredChallenger(offer=offer, challenger=SlowPassChallenger()),)
    )


def make_coordinator(
    *,
    initial: object | None = None,
    registry: ChallengerRegistry | None = None,
    executor: ChallengeExecutor | None = None,
) -> AdaptiveEpisodeCoordinator:
    orchestrator = ExecutionOrchestrator(
        initial=FixedInitial() if initial is None else initial,
        repair=MockRepairProvider(),
        escalation=MockEscalationProvider(),
    )
    return AdaptiveEpisodeCoordinator(
        orchestrator=orchestrator,
        executor=ChallengeExecutor() if executor is None else executor,
        registry=registry,
        policy=AdaptivePolicy(),
    )


def scenario_inputs(scenario) -> dict[str, object]:
    return {
        "episode_id": f"workflow:{scenario.scenario_id}",
        "request": InitialAnswerRequest(
            query=scenario.query,
            task_type=scenario.task_type,
        ),
        "state": BudgetState(budget=DEMO_BUDGET),
        "estimate": DEMO_ESTIMATE,
        "accept_rate": DEMO_ACCEPT_RATE,
        "context": VerificationContext(
            query=scenario.query,
            task_type=scenario.task_type,
            case_id="demo-code-unavailable" if scenario.task_type is TaskType.CODE else None,
        ),
    }


def run_coordinator(coordinator: AdaptiveEpisodeCoordinator, **kwargs) -> object:
    return asyncio.run(coordinator.run(**kwargs))


def run_graph(coordinator: AdaptiveEpisodeCoordinator, **kwargs) -> WorkflowResult:
    return asyncio.run(EpisodeGraph(coordinator).run(**kwargs))


def assert_parity(coordinator_a, coordinator_b, **kwargs) -> WorkflowResult:
    expected = run_coordinator(coordinator_a, **kwargs)
    workflow = run_graph(coordinator_b, **kwargs)
    assert to_jsonable(workflow.result) == to_jsonable(expected)
    return workflow


# ---------------------------------------------------------------------------
# Parity: the four shipped demo scenarios
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("scenario", DEMO_SCENARIOS, ids=lambda s: s.scenario_id)
def test_graph_result_equals_coordinator_result_for_every_demo_scenario(scenario) -> None:
    inputs = scenario_inputs(scenario)

    assert_parity(build_default_coordinator(), build_default_coordinator(), **inputs)


# ---------------------------------------------------------------------------
# Parity: initial failure and overspend
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "failure",
    [ProviderFailureKind.UNAVAILABLE, ProviderFailureKind.TIMEOUT],
)
def test_graph_matches_coordinator_on_initial_provider_failure(failure) -> None:
    inputs = {
        "episode_id": "workflow:initial-failure",
        "request": InitialAnswerRequest(query="What is 2 + 2?", task_type=TaskType.MATH),
        "state": BudgetState(budget=Budget(max_usd=0.01, max_ms=1_000)),
        "estimate": CostEstimate(usd=0.0, latency_ms=10),
        "accept_rate": heuristic(),
        "context": VerificationContext(query="What is 2 + 2?", task_type=TaskType.MATH),
    }

    workflow = assert_parity(
        make_coordinator(initial=FixedInitial(failure=failure)),
        make_coordinator(initial=FixedInitial(failure=failure)),
        **inputs,
    )

    assert workflow.node_sequence == ("initial", "finalize")
    assert workflow.result.decision is None
    assert workflow.result.challenge is None


def test_graph_matches_coordinator_on_initial_overspend() -> None:
    inputs = {
        "episode_id": "workflow:initial-overspend",
        "request": InitialAnswerRequest(query="What is 2 + 2?", task_type=TaskType.MATH),
        "state": BudgetState(budget=Budget(max_usd=0.1, max_ms=1_000)),
        "estimate": CostEstimate(usd=0.05, latency_ms=10),
        "accept_rate": heuristic(),
        "context": VerificationContext(query="What is 2 + 2?", task_type=TaskType.MATH),
    }

    workflow = assert_parity(
        make_coordinator(initial=FixedInitial(cost_usd=0.5)),
        make_coordinator(initial=FixedInitial(cost_usd=0.5)),
        **inputs,
    )

    assert workflow.node_sequence == ("initial", "finalize")
    assert workflow.result.budget_violation is True
    assert workflow.result.decision is None


def test_graph_matches_coordinator_on_challenge_overspend() -> None:
    inputs = {
        "episode_id": "workflow:challenge-overspend",
        "request": InitialAnswerRequest(query="What is 2 + 2?", task_type=TaskType.MATH),
        "state": BudgetState(budget=Budget(max_usd=0.01, max_ms=100)),
        "estimate": CostEstimate(usd=0.0, latency_ms=10),
        "accept_rate": heuristic(0.9),
        "context": VerificationContext(query="What is 2 + 2?", task_type=TaskType.MATH),
    }

    workflow = assert_parity(
        make_coordinator(registry=slow_pass_registry()),
        make_coordinator(registry=slow_pass_registry()),
        **inputs,
    )

    assert workflow.node_sequence == ("initial", "decision", "challenge", "finalize")
    assert workflow.result.budget_violation is True
    assert workflow.result.budget_violation_ms == 405
    assert workflow.result.post_challenge is not None


# ---------------------------------------------------------------------------
# Conditional routing actually differs
# ---------------------------------------------------------------------------


def test_challenge_path_and_no_challenge_path_differ() -> None:
    math = next(s for s in DEMO_SCENARIOS if s.scenario_id == "math_correct")
    code = next(s for s in DEMO_SCENARIOS if s.scenario_id == "code_unavailable")

    math_workflow = run_graph(build_default_coordinator(), **scenario_inputs(math))
    code_workflow = run_graph(build_default_coordinator(), **scenario_inputs(code))

    assert math_workflow.node_sequence == (
        "initial",
        "decision",
        "challenge",
        "finalize",
    )
    assert code_workflow.node_sequence == ("initial", "decision", "finalize")
    assert math_workflow.result.challenges_used == 1
    assert code_workflow.result.challenges_used == 0


def test_trace_routes_follow_the_branch_that_actually_ran() -> None:
    math = next(s for s in DEMO_SCENARIOS if s.scenario_id == "math_correct")
    code = next(s for s in DEMO_SCENARIOS if s.scenario_id == "code_unavailable")

    math_trace = run_graph(build_default_coordinator(), **scenario_inputs(math)).trace
    code_trace = run_graph(build_default_coordinator(), **scenario_inputs(code)).trace

    assert [event.route for event in math_trace] == [
        "decision",
        "challenge",
        "finalize",
        "end",
    ]
    assert [event.route for event in code_trace] == ["decision", "finalize", "end"]


def test_trace_events_come_from_nodes_with_status_and_duration() -> None:
    math = next(s for s in DEMO_SCENARIOS if s.scenario_id == "math_correct")
    workflow = run_graph(build_default_coordinator(), **scenario_inputs(math))

    assert [event.node for event in workflow.trace] == list(workflow.node_sequence)
    for event in workflow.trace:
        assert event.status in {TraceStatus.OK, TraceStatus.DEGRADED}
        assert isinstance(event.duration_ms, float)
        assert event.duration_ms >= 0.0
        assert event.summary
        assert isinstance(event.detail, dict) or hasattr(event.detail, "items")

    payload = workflow.to_dict()
    assert payload["node_sequence"] == ["initial", "decision", "challenge", "finalize"]
    assert len(payload["trace"]) == 4
    json.dumps(payload, allow_nan=False)


def test_graph_can_run_multiple_episodes_without_state_leakage() -> None:
    coordinator = build_default_coordinator()
    graph = EpisodeGraph(coordinator)

    math = next(s for s in DEMO_SCENARIOS if s.scenario_id == "math_correct")
    code = next(s for s in DEMO_SCENARIOS if s.scenario_id == "code_unavailable")

    first = asyncio.run(graph.run(**scenario_inputs(math)))
    second = asyncio.run(graph.run(**scenario_inputs(code)))

    assert first.node_sequence == ("initial", "decision", "challenge", "finalize")
    assert second.node_sequence == ("initial", "decision", "finalize")
    assert first.result.challenges_used == 1
    assert second.result.challenges_used == 0


# ---------------------------------------------------------------------------
# One decision, at most one challenge, no loop
# ---------------------------------------------------------------------------


def test_graph_calls_the_adaptive_controller_exactly_once(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import neuroroute.execution.episode as episode_module

    calls: list[object] = []
    real = episode_module.decide_adaptive

    def counting(request):
        calls.append(request)
        return real(request)

    monkeypatch.setattr(episode_module, "decide_adaptive", counting)

    math = next(s for s in DEMO_SCENARIOS if s.scenario_id == "math_correct")
    workflow = run_graph(build_default_coordinator(), **scenario_inputs(math))

    assert len(calls) == 1
    assert workflow.result.challenges_used == 1


def test_graph_executes_at_most_one_challenge(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[str] = []
    real_run = ChallengeExecutor.run

    async def counting(self, *, registered, answer, context, state):
        calls.append(registered.identity)
        return await real_run(
            self,
            registered=registered,
            answer=answer,
            context=context,
            state=state,
        )

    monkeypatch.setattr(ChallengeExecutor, "run", counting)

    math = next(s for s in DEMO_SCENARIOS if s.scenario_id == "math_correct")
    code = next(s for s in DEMO_SCENARIOS if s.scenario_id == "code_unavailable")

    math_workflow = run_graph(build_default_coordinator(), **scenario_inputs(math))
    code_workflow = run_graph(build_default_coordinator(), **scenario_inputs(code))

    assert len(calls) == 1
    assert math_workflow.result.challenges_used == 1
    assert code_workflow.result.challenges_used == 0


def test_compiled_graph_has_no_loop_and_one_challenge_entry() -> None:
    graph = EpisodeGraph(build_default_coordinator()).compiled
    edges = {(edge.source, edge.target) for edge in graph.get_graph().edges}

    assert ("initial", "decision") in edges
    assert ("initial", "finalize") in edges
    assert ("decision", "challenge") in edges
    assert ("decision", "finalize") in edges
    assert ("challenge", "finalize") in edges
    assert ("finalize", "__end__") in edges

    assert [edge for edge in edges if edge[1] == "challenge"] == [
        ("decision", "challenge")
    ]
    assert ("challenge", "decision") not in edges
    assert ("challenge", "challenge") not in edges
    assert ("decision", "decision") not in edges
    assert ("initial", "challenge") not in edges
    assert ("finalize", "decision") not in edges
    assert ("finalize", "challenge") not in edges
