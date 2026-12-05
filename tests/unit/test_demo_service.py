"""Unit tests for the Phase 5 demo service.

The demo runs the real adaptive episode coordinator, so these tests assert the
end-to-end observable outcome of each deterministic scenario. All providers are
scripted mocks: no network, Gemini, billing, or candidate-code execution is
reachable here.
"""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from neuroroute.demo.service import (
    DEMO_SCHEMA_VERSION,
    SCRIPTED_ANSWERS,
    DemoError,
    DemoService,
    ScriptedInitialProvider,
    demo_scenarios,
)
from neuroroute.domain.enums import TaskType
from neuroroute.providers.base import InitialAnswerRequest


def _run(**kwargs: object) -> dict[str, object]:
    return DemoService().run(**kwargs)  # type: ignore[arg-type]


def test_scenario_catalog_is_deterministic_and_covers_required_outcomes() -> None:
    scenarios = demo_scenarios()
    ids = [scenario.scenario_id for scenario in scenarios]
    assert ids == [
        "math_correct",
        "math_incorrect",
        "math_inconclusive",
        "code_unavailable",
    ]
    assert len(set(ids)) == len(ids)
    assert {scenario.task_type for scenario in scenarios} == {
        TaskType.MATH,
        TaskType.CODE,
    }


def test_math_correct_scenario_passes_but_stays_non_authoritative() -> None:
    result = _run(scenario_id="math_correct")

    assert result["schema_version"] == DEMO_SCHEMA_VERSION
    assert result["mock_inference"] is True
    assert result["real_model_inference"] is False
    assert result["gemini_called"] is False
    assert result["candidate_code_executed"] is False
    assert result["billing_enabled"] is False

    challenge = result["challenge"]
    assert challenge is not None
    assert challenge["verification_status"] == "pass"
    assert challenge["evidence"]["status"] == "pass"
    assert challenge["evidence"]["authoritative"] is False

    post = result["post_challenge"]
    assert post is not None
    assert post["action"] == "accept"
    assert post["proof"] is False
    assert post["verification_authoritative"] is False

    final = result["final"]
    assert final["action"] == "accept"
    assert final["reason"] == "accept_non_authoritative_checker_pass"
    assert final["answer_text"] == "Answer: 4"
    assert final["proof"] is False
    assert final["verification_authoritative"] is False
    assert final["controller_degraded"] is True
    assert final["challenges_used"] == 1


def test_math_incorrect_scenario_abstains_and_withholds_the_answer() -> None:
    result = _run(scenario_id="math_incorrect")

    challenge = result["challenge"]
    assert challenge is not None
    assert challenge["verification_status"] == "fail"
    assert challenge["evidence"]["status"] == "fail"

    final = result["final"]
    assert final["action"] == "abstain"
    assert final["reason"] == "abstain_contradicted_by_challenge"
    assert final["answer_text"] is None
    assert final["answer"] is None
    assert final["challenges_used"] == 1


def test_math_inconclusive_scenario_falls_back_honestly() -> None:
    result = _run(scenario_id="math_inconclusive")

    challenge = result["challenge"]
    assert challenge is not None
    assert challenge["verification_status"] == "inconclusive"
    assert challenge["evidence"]["status"] == "inconclusive"

    final = result["final"]
    assert final["action"] == "abstain"
    assert final["reason"] == "abstain_baseline_fallback"
    assert final["answer_text"] is None


def test_code_scenario_reports_unavailable_checker_and_never_executes_code() -> None:
    result = _run(scenario_id="code_unavailable")

    checkers = result["checkers"]
    assert len(checkers) == 1
    assert checkers[0]["challenger"] == "code_benchmark"
    assert checkers[0]["availability"] == "unavailable"
    assert checkers[0]["availability_reason"] == "code_execution_not_enabled"

    assert result["challenge"] is None
    assert result["post_challenge"] is None
    assert result["final"]["challenges_used"] == 0
    assert result["candidate_code_executed"] is False


def test_custom_query_uses_only_the_scripted_query_lookup() -> None:
    result = _run(query="What is 2 + 2?", task_type="math")
    assert result["scenario"] is None
    assert result["initial"]["answer_text"] == "Answer: 4"
    assert result["final"]["action"] == "accept"

    unknown = _run(query="An unscripted question", task_type="math")
    assert unknown["initial"]["answer_text"].startswith("Answer: [mock fallback]")
    assert "An unscripted question" not in SCRIPTED_ANSWERS


def test_result_payload_is_json_safe() -> None:
    for scenario in demo_scenarios():
        result = _run(scenario_id=scenario.scenario_id)
        encoded = json.dumps(result, allow_nan=False)
        assert json.loads(encoded)["schema_version"] == DEMO_SCHEMA_VERSION


def test_missing_and_invalid_queries_are_rejected_safely() -> None:
    with pytest.raises(DemoError) as missing:
        _run(task_type="math")
    assert missing.value.status_code == 400
    assert missing.value.code == "missing_query"

    for bad_query in ["", "   ", 42, None]:
        with pytest.raises(DemoError) as invalid:
            _run(query=bad_query, task_type="math")
        assert invalid.value.status_code == 400
        assert invalid.value.code in {"missing_query", "invalid_query"}

    with pytest.raises(DemoError) as too_long:
        _run(query="x" * 2_001, task_type="math")
    assert too_long.value.code == "query_too_large"


def test_unsupported_task_type_is_rejected() -> None:
    with pytest.raises(DemoError) as excinfo:
        _run(query="What is 2 + 2?", task_type="chemistry")
    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "unsupported_task_type"


def test_unknown_scenario_is_rejected() -> None:
    with pytest.raises(DemoError) as excinfo:
        _run(scenario_id="not_a_scenario")
    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "unknown_scenario"


def test_episode_timeout_maps_to_504() -> None:
    class SlowCoordinator:
        async def run(self, **_kwargs: object) -> object:
            await asyncio.sleep(0.2)
            raise AssertionError("must be cancelled before returning")

    service = DemoService(coordinator=SlowCoordinator(), timeout_s=0.01)  # type: ignore[arg-type]
    with pytest.raises(DemoError) as excinfo:
        service.run(query="What is 2 + 2?", task_type="math")
    assert excinfo.value.status_code == 504
    assert excinfo.value.code == "episode_timeout"


def test_unexpected_execution_failure_maps_to_safe_500() -> None:
    class BrokenCoordinator:
        async def run(self, **_kwargs: object) -> object:
            raise RuntimeError("secret internal detail")

    service = DemoService(coordinator=BrokenCoordinator())  # type: ignore[arg-type]
    with pytest.raises(DemoError) as excinfo:
        service.run(query="What is 2 + 2?", task_type="math")
    assert excinfo.value.status_code == 500
    assert excinfo.value.code == "internal_error"
    assert "secret internal detail" not in str(excinfo.value)


def test_initial_provider_failure_returns_no_answer_and_no_decision() -> None:
    from neuroroute.domain.enums import ProviderFailureKind
    from neuroroute.errors import ProviderError
    from neuroroute.execution.challenge import ChallengeExecutor
    from neuroroute.execution.episode import AdaptiveEpisodeCoordinator
    from neuroroute.execution.orchestrator import ExecutionOrchestrator
    from neuroroute.providers.fake import (
        MockEscalationProvider,
        MockRepairProvider,
    )

    class FailingInitial:
        async def generate(self, _request: InitialAnswerRequest) -> object:
            raise ProviderError(
                "scripted provider outage",
                provider="deterministic-scripted-mock",
                model="mock-demo-base-1",
                kind=ProviderFailureKind.UNAVAILABLE,
            )

    coordinator = AdaptiveEpisodeCoordinator(
        orchestrator=ExecutionOrchestrator(
            initial=FailingInitial(),  # type: ignore[arg-type]
            repair=MockRepairProvider(),
            escalation=MockEscalationProvider(),
            timeout_s=1.0,
        ),
        executor=ChallengeExecutor(timeout_s=1.0),
    )
    result = DemoService(coordinator=coordinator).run(
        query="What is 2 + 2?",
        task_type="math",
    )
    assert result["decision"] is None
    assert result["challenge"] is None
    assert result["final"]["answer_text"] is None
    assert result["final"]["action"] == "abstain"
    assert result["final"]["degraded"] is True


def test_scripted_provider_reads_only_the_request_query() -> None:
    provider = ScriptedInitialProvider()
    completion = asyncio.run(
        provider.generate(
            InitialAnswerRequest(query="What is 2 + 2?", task_type=TaskType.MATH)
        )
    )
    assert completion.text == "Answer: 4"
    assert completion.tokens_in == 8
    assert completion.tokens_out == 16
    assert completion.cost_usd == 0.0004

    # A gold-answer attribute cannot exist on the request/query lookup surface.
    assert not hasattr(provider, "gold")
    assert not hasattr(provider, "dataset")


def test_demo_service_has_no_execution_or_network_paths() -> None:
    source = (
        Path(__file__).resolve().parents[2]
        / "src"
        / "neuroroute"
        / "demo"
        / "service.py"
    ).read_text(encoding="utf-8")
    for forbidden in (
        "subprocess",
        "os.system",
        "eval(",
        "exec(",
        "google.genai",
        "google_genai",
        "GEMINI_API_KEY",
        "requests.",
        "urllib",
        "socket.",
    ):
        assert forbidden not in source
