"""Payload-shape tests for every route the playground execution graph renders.

The frontend graph derives node states from these exact API fields
(decision.chosen_action, final.challenges_used, verification statuses,
final.verification_authoritative). These tests pin those fields for the
accept / challenge / abstain / inconclusive / unavailable / provider-failure
routes using the existing DemoService fixtures and a fake Gemini client.
No live provider call is made.
"""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

from neuroroute.demo.service import DemoService

MISSING_DOTENV = Path("/nonexistent/.env")


class FakeSdkError(Exception):
    def __init__(self, message: str, *, code: int | None = None, status: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class FakeModels:
    def __init__(self, *, text: str = "Answer: 4", error: BaseException | None = None) -> None:
        self.text = text
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def generate_content(
        self, *, model: str, contents: str, config: dict[str, object]
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        return SimpleNamespace(
            text=self.text,
            candidates=[SimpleNamespace(finish_reason="STOP")],
            usage_metadata=SimpleNamespace(
                prompt_token_count=11,
                candidates_token_count=7,
                thoughts_token_count=None,
            ),
            prompt_feedback=None,
        )


class FakeClient:
    def __init__(self, *, text: str = "Answer: 4", error: BaseException | None = None) -> None:
        self.models = FakeModels(text=text, error=error)
        self.aio = SimpleNamespace(models=self.models)


def mock_service(profile: str = "untrusted") -> DemoService:
    return DemoService(
        orchestration="coordinator",
        verification_profile=profile,
        env={},
    )


def test_challenge_route_pass_accepts_with_authoritative_verification() -> None:
    payload = mock_service("trusted_exact").run(query="What is 2 + 2?", task_type="math")

    assert payload["decision"]["chosen_action"] == "challenge"
    assert payload["final"]["challenges_used"] == 1
    assert payload["challenge"]["evidence"]["status"] == "pass"
    assert payload["final"]["verification_authoritative"] is True
    assert payload["final"]["action"] == "accept"
    assert payload["final"]["proof"] is False
    assert payload["final"]["correctness_claim"] is None


def test_challenge_route_fail_abstains_never_final_challenge_label() -> None:
    payload = mock_service().run(scenario_id="math_incorrect")

    assert payload["decision"]["chosen_action"] == "challenge"
    assert payload["final"]["challenges_used"] == 1
    assert payload["challenge"]["evidence"]["status"] == "fail"
    assert payload["final"]["action"] == "abstain"
    assert payload["final"]["answer_text"] is None


def test_inconclusive_route_is_not_authoritative() -> None:
    payload = mock_service("trusted_exact").run(scenario_id="math_inconclusive")

    assert payload["final"]["challenges_used"] == 1
    assert payload["challenge"]["evidence"]["status"] == "inconclusive"
    assert payload["post_challenge"]["verification_authoritative"] is False
    assert payload["final"]["verification_authoritative"] is False


def test_unavailable_code_route_executes_no_challenge() -> None:
    payload = mock_service("trusted_exact").run(
        query="Write Python that prints hello ZXQMARKER", task_type="code"
    )

    assert payload["final"]["challenges_used"] == 0
    assert payload["candidate_code_executed"] is False
    assert payload["final"]["reason"] == "abstain_no_challenge"
    assert payload["final"]["verification_authoritative"] is False


def test_direct_abstain_route_has_no_post_challenge() -> None:
    payload = mock_service().run(scenario_id="code_unavailable")

    assert payload["final"]["challenges_used"] == 0
    assert payload["post_challenge"] is None
    assert payload["final"]["action"] == "abstain"


def test_initial_provider_failure_route_has_no_decision() -> None:
    client = FakeClient(error=FakeSdkError("raw", code=429, status="RESOURCE_EXHAUSTED"))
    service = DemoService(
        provider="gemini",
        gemini_client=client,
        verification_profile="trusted_exact",
        env={},
        dotenv_path=MISSING_DOTENV,
        orchestration="coordinator",
    )
    payload = service.run(query="What is 2 + 2?", task_type="math")

    assert payload["decision"] is None
    assert payload["initial"]["failure"] is not None
    assert payload["initial"]["answer_text"] is None
    assert payload["final"]["challenges_used"] == 0
    assert payload["final"]["action"] == "abstain"
    assert payload["gemini_called"] is True
    assert payload["real_model_inference"] is False


def test_metrics_fields_distinguish_measured_from_estimate() -> None:
    payload = mock_service().run(scenario_id="math_correct")

    assert payload["cost"]["total_actual_usd"] is not None
    assert payload["cost"]["initial_estimate_usd"] == 0.0005
    assert payload["latency"]["total_ms"] is not None
    assert payload["latency"]["initial_estimate_ms"] == 50
    assert payload["initial"]["tokens_in"] is not None
    assert payload["initial"]["tokens_out"] is not None
    assert payload["cost"]["provenance"]
    assert payload["latency"]["provenance"]
