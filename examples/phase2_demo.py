"""Run a deterministic Phase 2.1 execution demo.

This uses only the project's mock providers and execution orchestrator. It
makes no model calls, network calls, or paid API calls.

Important: every token count, latency and cost below is a configured mock
fixture. None of these numbers is a measurement of a real model.
"""

from __future__ import annotations

import asyncio

from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import ProviderFailureKind, TaskType
from neuroroute.domain.models import Answer, Budget, CostEstimate
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.execution.results import ExecutionResult
from neuroroute.providers.base import (
    EscalationRequest,
    InitialAnswerRequest,
    RepairRequest,
)
from neuroroute.providers.fake import (
    DEFAULT_BASE_MODEL,
    DEFAULT_STRONG_MODEL,
    MOCK_PROVIDER_NAME,
    MockBehavior,
    MockEscalationProvider,
    MockInitialProvider,
    MockRepairProvider,
    mock_model,
)

QUERY = "A train travels 120 km in 2 hours. What is its average speed?"
TASK_TYPE = TaskType.MATH


def new_budget_state() -> BudgetState:
    return BudgetState(budget=Budget(max_usd=0.01, max_ms=5_000))


def print_budget(label: str, state: BudgetState) -> None:
    print(
        f"  {label:<18} spent=${state.spent_usd:.6f} "
        f"remaining=${state.remaining_usd:.6f} | "
        f"spent={state.spent_ms}ms remaining={state.remaining_ms}ms | "
        f"open reservations={state.open_reservation_ids or '()'}"
    )


def provider_and_model(result: ExecutionResult) -> str:
    if result.completion is not None:
        model = result.completion.model
        return f"{MOCK_PROVIDER_NAME} / {model.name} ({model.tier.value})"
    if result.failure is not None:
        provider = result.failure.provider or MOCK_PROVIDER_NAME
        model = result.failure.model or "unknown"
        return f"{provider} / {model}"
    return f"{MOCK_PROVIDER_NAME} / unknown"


def print_execution(title: str, before: BudgetState, result: ExecutionResult) -> None:
    print(f"\n{title}")
    print(f"  action/stage       : {result.stage.value}")
    print(f"  status             : {result.status.value}")
    print(f"  provider/model     : {provider_and_model(result)}")

    if result.completion is not None:
        print(f"  latency            : {result.completion.latency_ms} ms")
    elif result.actual is not None:
        print(f"  latency            : {result.actual.latency_ms} ms")
    else:
        print("  latency            : unavailable (unmeasured)")

    if result.completion is not None:
        print(f"  answer             : {result.completion.text}")
        print(f"  finish reason      : {result.completion.finish_reason.value}")
        print(
            f"  tokens in/out      : "
            f"{result.completion.tokens_in}/{result.completion.tokens_out}"
        )
    else:
        print("  answer             : <none>")

    print(f"  estimated cost     : ${result.estimate.usd:.6f} / {result.estimate.latency_ms} ms")
    if result.actual is not None:
        print(f"  actual cost        : ${result.actual.usd:.6f} / {result.actual.latency_ms} ms")
    else:
        print("  actual cost        : unavailable (unmeasured; reservation left open)")

    print(f"  reservation        : {result.reservation_id} open={result.reservation_is_open}")

    if result.failure is not None:
        failure = result.failure
        kind = (
            failure.provider_failure_kind.value
            if failure.provider_failure_kind is not None
            else "n/a"
        )
        print(f"  failure code       : {failure.code.value}")
        print(f"  failure kind       : {kind}")
        print(f"  retryable          : {failure.retryable}")
        print(f"  failure message    : {failure.message}")

    print_budget("budget before", before)
    print_budget("budget after", result.budget)


def answer_from(result: ExecutionResult) -> Answer:
    if result.completion is None:
        raise RuntimeError(f"expected a completion, got status {result.status.value}")
    return result.completion.as_answer()


async def main() -> None:
    print("NeuroRoute-X Phase 2.1 demo")
    print("Deterministic mocks only: no model, network, API key, or paid service.")
    print("All latency and cost values are configured fixtures, not measurements.")

    initial_provider = MockInitialProvider(
        MockBehavior(
            model=DEFAULT_BASE_MODEL,
            tokens_in=12,
            tokens_out=20,
            latency_ms=35,
            cost_usd=0.0004,
        )
    )
    repair_provider = MockRepairProvider(
        MockBehavior(
            model=mock_model("mock-base-repair-1"),
            tokens_in=14,
            tokens_out=24,
            latency_ms=20,
            cost_usd=0.0002,
        )
    )
    escalation_provider = MockEscalationProvider(
        MockBehavior(
            model=DEFAULT_STRONG_MODEL,
            tokens_in=18,
            tokens_out=30,
            latency_ms=60,
            cost_usd=0.0012,
        )
    )

    orchestrator = ExecutionOrchestrator(
        initial=initial_provider,
        repair=repair_provider,
        escalation=escalation_provider,
        timeout_s=2.0,
    )

    state = new_budget_state()
    print("\nInitial budget")
    print_budget("budget", state)

    initial_result = await orchestrator.generate_initial(
        InitialAnswerRequest(query=QUERY, task_type=TASK_TYPE),
        state=state,
        estimate=CostEstimate(usd=0.0005, latency_ms=50),
    )
    print_execution("1. Initial answer execution", state, initial_result)
    state = initial_result.budget
    prior = answer_from(initial_result)

    repair_result = await orchestrator.repair(
        RepairRequest(
            query=QUERY,
            task_type=TASK_TYPE,
            prior=prior,
            critique="Check the division: the average speed is 60 km/h.",
        ),
        state=state,
        estimate=CostEstimate(usd=0.0003, latency_ms=30),
    )
    print_execution("2. Repair execution", state, repair_result)
    state = repair_result.budget
    prior = answer_from(repair_result)

    escalation_result = await orchestrator.escalate(
        EscalationRequest(
            query=QUERY,
            task_type=TASK_TYPE,
            prior=prior,
            reason="Initial and repair answers are not verified as correct.",
        ),
        state=state,
        estimate=CostEstimate(usd=0.0015, latency_ms=80),
    )
    print_execution("3. Escalation execution", state, escalation_result)
    state = escalation_result.budget

    failing_orchestrator = ExecutionOrchestrator(
        initial=MockInitialProvider(
            MockBehavior(
                model=DEFAULT_BASE_MODEL,
                latency_ms=15,
                failure=ProviderFailureKind.UNAVAILABLE,
                failure_cost_usd=None,
            )
        ),
        repair=MockRepairProvider(),
        escalation=MockEscalationProvider(),
    )
    failure_result = await failing_orchestrator.generate_initial(
        InitialAnswerRequest(query=QUERY, task_type=TASK_TYPE),
        state=state,
        estimate=CostEstimate(usd=0.0005, latency_ms=50),
    )
    print_execution("4. Controlled provider failure (unavailable)", state, failure_result)

    print("\nDemo complete.")


if __name__ == "__main__":
    asyncio.run(main())
