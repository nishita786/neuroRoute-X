"""Custom user-entered questions through the existing DemoService pipeline.

These tests prove the entered text reaches the provider unchanged (fake Gemini
client / scripted mock), is never replaced by a predefined scenario, keeps
verification honest for unsupported input, and leaves the four deterministic
scenarios intact. No live Gemini call is made.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from neuroroute.demo.app import DemoApplication
from neuroroute.demo.service import DEMO_MAX_QUERY_CHARS, DemoError, DemoService, demo_scenarios

STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "neuroroute" / "demo" / "static"
MISSING_DOTENV = Path("/nonexistent/.env")
CUSTOM_QUERY = "What is 12 * 9 + 5? ZXQMARKER"


class FakeSdkError(Exception):
    def __init__(self, message: str, *, code: int | None = None, status: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class FakeModels:
    def __init__(self, *, text: str = "Answer: 113", error: BaseException | None = None) -> None:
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
                prompt_token_count=17,
                candidates_token_count=3,
                thoughts_token_count=None,
            ),
            prompt_feedback=None,
        )


class FakeClient:
    def __init__(self, *, text: str = "Answer: 113", error: BaseException | None = None) -> None:
        self.models = FakeModels(text=text, error=error)
        self.aio = SimpleNamespace(models=self.models)


def gemini_service(client: FakeClient, *, profile: str = "trusted_exact") -> DemoService:
    return DemoService(
        provider="gemini",
        gemini_client=client,
        verification_profile=profile,
        env={},
        dotenv_path=MISSING_DOTENV,
        orchestration="coordinator",
    )


# ---------------------------------------------------------------------------
# Exact-text passthrough (never substituted by a scenario)
# ---------------------------------------------------------------------------


def test_custom_arithmetic_reaches_gemini_provider_unchanged() -> None:
    client = FakeClient(text="Answer: 113")
    payload = gemini_service(client).run(query=CUSTOM_QUERY, task_type="math")

    assert len(client.models.calls) == 1
    assert CUSTOM_QUERY in str(client.models.calls[0]["contents"])
    assert payload["scenario"] is None
    assert payload["request"]["query"] == CUSTOM_QUERY
    assert payload["initial"]["answer_text"] == "Answer: 113"
    assert payload["mock_inference"] is False
    assert payload["real_model_inference"] is True


def test_custom_question_is_not_replaced_by_a_scenario_in_mock_mode() -> None:
    payload = DemoService(orchestration="coordinator", env={}).run(
        query="What is 6 * 7?", task_type="math"
    )

    assert payload["scenario"] is None
    assert payload["request"]["query"] == "What is 6 * 7?"
    # The mock provider is keyed by exact query text, so the entered query
    # reaches it unchanged; its scripted reply for this text is the wrong
    # "Answer: 41", which the checker then contradicts (ordinary FAIL path).
    assert payload["initial"]["answer_text"] == "Answer: 41"
    assert payload["final"]["action"] == "abstain"
    assert payload["final"]["reason"] == "abstain_contradicted_by_challenge"


# ---------------------------------------------------------------------------
# Verification honesty for custom input
# ---------------------------------------------------------------------------


def test_supported_custom_arithmetic_uses_trusted_exact_checker() -> None:
    payload = DemoService(
        orchestration="coordinator",
        verification_profile="trusted_exact",
        env={},
    ).run(query="What is 2 + 2?", task_type="math")

    assert payload["scenario"] is None
    assert payload["verification_profile"] == "trusted_exact"
    assert payload["challenge"]["evidence"]["status"] == "pass"
    assert payload["challenge"]["evidence"]["authoritative"] is True
    assert payload["final"]["reason"] == "accept_authoritative_checker_pass"
    assert payload["final"]["verification_authoritative"] is True
    assert payload["final"]["proof"] is False
    assert payload["final"]["correctness_claim"] is None


def test_unsupported_custom_question_is_never_authoritative() -> None:
    client = FakeClient(text="Answer: 4")
    payload = gemini_service(client).run(query="What is sqrt(16)?", task_type="math")

    assert payload["request"]["query"] == "What is sqrt(16)?"
    assert payload["challenge"]["evidence"]["status"] == "inconclusive"
    # The checker identity is trusted, but an inconclusive verdict is never an
    # authoritative verification (detail + outcome booleans stay false).
    assert payload["challenge"]["evidence"]["detail"]["verification_authoritative"] is False
    assert payload["post_challenge"]["verification_authoritative"] is False
    assert payload["final"]["verification_authoritative"] is False


def test_arbitrary_custom_question_gets_no_fabricated_verification() -> None:
    client = FakeClient(text="Paris is the capital of France.")
    payload = gemini_service(client).run(
        query="What is the capital of France? ZXQMARKER", task_type="math"
    )

    assert payload["initial"]["answer_text"] == "Paris is the capital of France."
    # No suitable checker exists for this question: inconclusive, not PASS.
    if payload["challenge"] is not None and payload["challenge"]["evidence"] is not None:
        assert payload["challenge"]["evidence"]["status"] == "inconclusive"
    assert payload["final"]["verification_authoritative"] is False


def test_custom_code_question_never_executes_code() -> None:
    payload = DemoService(
        orchestration="coordinator",
        verification_profile="trusted_exact",
        env={},
    ).run(query="Write Python that prints hello ZXQMARKER", task_type="code")

    assert payload["request"]["query"] == "Write Python that prints hello ZXQMARKER"
    assert payload["candidate_code_executed"] is False
    assert payload["final"]["reason"] == "abstain_no_challenge"
    assert payload["final"]["verification_authoritative"] is False


def test_provider_error_on_custom_question_has_no_mock_fallback() -> None:
    client = FakeClient(error=FakeSdkError("raw secret", code=429, status="RESOURCE_EXHAUSTED"))
    payload = gemini_service(client).run(query=CUSTOM_QUERY, task_type="math")

    assert payload["initial"]["status"] == "provider_failure"
    assert payload["initial"]["answer_text"] is None
    assert payload["final"]["action"] == "abstain"
    assert payload["gemini_called"] is True
    assert payload["real_model_inference"] is False
    assert "raw secret" not in json.dumps(payload)


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def test_empty_custom_question_is_rejected() -> None:
    service = DemoService(orchestration="coordinator", env={})
    with pytest.raises(DemoError) as caught:
        service.run(query="   ", task_type="math")
    assert caught.value.status_code == 400
    assert caught.value.code == "invalid_query"


def test_overlong_custom_question_is_rejected() -> None:
    service = DemoService(orchestration="coordinator", env={})
    with pytest.raises(DemoError) as caught:
        service.run(query="x" * (DEMO_MAX_QUERY_CHARS + 1), task_type="math")
    assert caught.value.status_code == 400
    assert caught.value.code == "query_too_large"


def test_http_run_accepts_custom_question_and_rejects_empty() -> None:
    app = DemoApplication(
        service=DemoService(
            orchestration="coordinator",
            verification_profile="trusted_exact",
            env={},
        ),
        static_dir=STATIC_DIR,
    )

    ok = app.handle(
        "POST",
        "/api/run",
        json.dumps({"query": "What is 2 + 2?", "task_type": "math"}).encode(),
    )
    assert ok.status == 200
    payload = json.loads(ok.body)
    assert payload["scenario"] is None
    assert payload["request"]["query"] == "What is 2 + 2?"
    assert payload["final"]["reason"] == "accept_authoritative_checker_pass"

    empty = app.handle(
        "POST",
        "/api/run",
        json.dumps({"query": "   ", "task_type": "math"}).encode(),
    )
    assert empty.status == 400
    assert json.loads(empty.body)["error"]["code"] == "invalid_query"


# ---------------------------------------------------------------------------
# Both orchestration paths + scenario regression
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("orchestration", ["coordinator", "langgraph"])
def test_custom_question_works_in_both_orchestration_modes(orchestration: str) -> None:
    service = DemoService(
        orchestration=orchestration,
        verification_profile="trusted_exact",
        env={},
    )
    if orchestration == "langgraph" and not service.graph_available:
        pytest.skip("LangGraph optional extra is not installed")

    payload = service.run(query="What is 2 + 2?", task_type="math")

    assert payload["orchestration"] == orchestration
    assert payload["request"]["query"] == "What is 2 + 2?"
    assert payload["final"]["reason"] == "accept_authoritative_checker_pass"
    if orchestration == "langgraph":
        assert payload["graph_executed"] is True
        assert payload["node_sequence"] == ["initial", "decision", "challenge", "finalize"]
    else:
        assert payload["graph_executed"] is False
        assert payload["trace"] == []


def test_existing_four_scenarios_are_unchanged() -> None:
    assert [s.scenario_id for s in demo_scenarios()] == [
        "math_correct",
        "math_incorrect",
        "math_inconclusive",
        "code_unavailable",
    ]
    service = DemoService(orchestration="coordinator", env={})
    expected_actions = {
        "math_correct": "accept",
        "math_incorrect": "abstain",
        "math_inconclusive": "abstain",
        "code_unavailable": "abstain",
    }
    for scenario_id, action in expected_actions.items():
        payload = service.run(scenario_id=scenario_id)
        assert payload["scenario"]["scenario_id"] == scenario_id
        assert payload["final"]["action"] == action
        assert payload["verification_profile"] == "untrusted"
