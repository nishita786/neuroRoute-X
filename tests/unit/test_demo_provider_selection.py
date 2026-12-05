"""Unit tests for Phase 9 per-request provider selection in the demo.

Mock stays the default. Gemini is exercised only through an injected fake
client; no live provider call, billing, or candidate-code execution occurs.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from neuroroute.demo.app import DemoApplication
from neuroroute.demo.providers import GEMINI_MODEL_ID
from neuroroute.demo.service import (
    DEMO_MODE,
    DemoError,
    DemoService,
    demo_scenarios,
)

SENTINEL_KEY = "sentinel-key-never-print"
RAW_ERROR_TEXT = "raw-sdk-text-never-print"
STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "neuroroute" / "demo" / "static"

_EXPECTED_NODES = {
    "math_correct": ["initial", "decision", "challenge", "finalize"],
    "math_incorrect": ["initial", "decision", "challenge", "finalize"],
    "math_inconclusive": ["initial", "decision", "challenge", "finalize"],
    "code_unavailable": ["initial", "decision", "finalize"],
}


class FakeSdkError(Exception):
    def __init__(self, message: str, *, code: int | None = None, status: str | None = None) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class FakeModels:
    def __init__(self, *, response: object = None, error: BaseException | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, Any]] = []

    async def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: dict[str, object],
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, *, response: object = None, error: BaseException | None = None) -> None:
        self.models = FakeModels(response=response, error=error)
        self.aio = SimpleNamespace(models=self.models)


def make_response(text: str = "Answer: 4") -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason="STOP")],
        usage_metadata=SimpleNamespace(
            prompt_token_count=13,
            candidates_token_count=5,
            thoughts_token_count=None,
        ),
        prompt_feedback=None,
    )


def gemini_service(client: FakeClient, *, orchestration: str = "coordinator") -> DemoService:
    return DemoService(
        provider="gemini",
        gemini_client=client,
        env={},
        dotenv_path=Path("/nonexistent/.env"),
        orchestration=orchestration,
    )


def _require_graph(service: DemoService) -> None:
    if not service.graph_available:
        pytest.skip("LangGraph optional extra is not installed")


# ---------------------------------------------------------------------------
# Mock remains the default and is unchanged
# ---------------------------------------------------------------------------


def test_mock_is_the_default_provider() -> None:
    service = DemoService(orchestration="coordinator")
    assert service.default_provider == "mock"
    assert service.default_mode == DEMO_MODE

    payload = service.run(scenario_id="math_correct")
    assert payload["mode"] == DEMO_MODE
    assert payload["mock_inference"] is True
    assert payload["real_model_inference"] is False
    assert payload["gemini_called"] is False
    assert payload["declared_provider_identity"] == "deterministic-scripted-mock"
    assert payload["declared_model_identity"] == "mock-demo-base-1"
    assert payload["initial"]["provider"] == "deterministic-scripted-mock"
    assert payload["provider"]["requested"] == "mock"
    assert payload["provider"]["effective"] == "mock"
    assert payload["provider"]["call_attempted"] is False
    assert payload["provider"]["real_inference"] is False
    assert payload["provider"]["scenario_expectations"] == "scripted_mock"
    assert payload["budget"]["max_usd"] == 0.01
    assert payload["budget"]["max_ms"] == 10_000


@pytest.mark.parametrize(
    "scenario_id",
    [scenario.scenario_id for scenario in demo_scenarios()],
)
def test_mock_scenarios_keep_their_scripted_outcomes(scenario_id: str) -> None:
    service = DemoService(orchestration="coordinator")
    payload = service.run(scenario_id=scenario_id)
    scenario = next(s for s in demo_scenarios() if s.scenario_id == scenario_id)

    assert payload["scenario"]["scenario_id"] == scenario_id
    assert payload["scenario"]["expected_outcome"] == scenario.expected_outcome
    assert payload["mock_inference"] is True
    assert payload["real_model_inference"] is False
    assert payload["gemini_called"] is False
    assert payload["budget"]["max_usd"] == 0.01


def test_provider_env_sets_the_default_only(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("NEUROROUTE_PROVIDER", "gemini")
    service = DemoService(orchestration="coordinator")
    assert service.default_provider == "gemini"

    payload = service.run(scenario_id="math_correct", provider="mock")
    assert payload["provider"]["requested"] == "mock"
    assert payload["mock_inference"] is True
    monkeypatch.delenv("NEUROROUTE_PROVIDER", raising=False)


# ---------------------------------------------------------------------------
# Gemini path with a fake client
# ---------------------------------------------------------------------------


def test_gemini_run_uses_one_initial_call_and_measures_usage() -> None:
    client = FakeClient(response=make_response())
    service = gemini_service(client)

    payload = service.run(scenario_id="math_correct")

    assert payload["ok"] is True
    assert payload["mode"] == "gemini_live"
    assert payload["mock_inference"] is False
    assert payload["real_model_inference"] is True
    assert payload["gemini_called"] is True
    assert payload["billing_enabled"] is False
    assert payload["candidate_code_executed"] is False

    provider = payload["provider"]
    assert provider["requested"] == "gemini"
    assert provider["effective"] == "gemini"
    assert provider["name"] == "gemini"
    assert provider["model"] == GEMINI_MODEL_ID
    assert provider["tier"] == "base"
    assert provider["free_tier"] is True
    assert provider["call_attempted"] is True
    assert provider["real_inference"] is True
    assert provider["scenario_expectations"] == "mock_only"

    initial = payload["initial"]
    assert initial["status"] == "success"
    assert initial["provider"] == "gemini"
    assert initial["tokens_in"] == 13
    assert initial["tokens_out"] == 5
    assert initial["cost_usd"] == 0.0
    assert initial["answer_text"] == "Answer: 4"

    assert payload["budget"]["max_usd"] == 0.0
    assert payload["budget"]["max_ms"] == 30_000
    assert payload["budget"]["spent_usd"] == 0.0
    assert payload["initial"]["estimate"]["usd"] == 0.0
    assert payload["initial"]["estimate"]["latency_ms"] == 10_000

    assert len(client.models.calls) == 1
    assert client.models.calls[0]["model"] == GEMINI_MODEL_ID


def test_gemini_run_does_not_grade_against_scripted_expectations() -> None:
    # A deliberately "wrong" Gemini answer must be shown as produced, not forced
    # to match the scripted mock expectation for math_incorrect.
    client = FakeClient(response=make_response("Answer: 5"))
    payload = gemini_service(client).run(scenario_id="math_incorrect")

    assert payload["initial"]["answer_text"] == "Answer: 5"
    assert payload["provider"]["scenario_expectations"] == "mock_only"
    assert any("mock" in line.lower() for line in payload["limitations"])


@pytest.mark.parametrize(
    "scenario_id",
    [scenario.scenario_id for scenario in demo_scenarios()],
)
def test_gemini_mode_matches_between_orchestrations(scenario_id: str) -> None:
    coordinator_service = gemini_service(FakeClient(response=make_response()))
    graph_service = gemini_service(FakeClient(response=make_response()), orchestration="langgraph")
    _require_graph(graph_service)

    coordinator_payload = coordinator_service.run(scenario_id=scenario_id)
    graph_payload = graph_service.run(scenario_id=scenario_id)

    for key in (
        "mode",
        "mock_inference",
        "real_model_inference",
        "gemini_called",
        "provider",
        "initial",
        "final",
        "budget",
    ):
        graph_value = graph_payload[key]
        coordinator_value = coordinator_payload[key]
        if key == "initial":
            # Measured fake-client wall clock can differ by a millisecond
            # between the two runs; it is not episode semantics.
            graph_value = {**graph_value, "latency_ms": None}
            coordinator_value = {**coordinator_value, "latency_ms": None}
            if graph_value.get("actual") is not None:
                graph_value = {
                    **graph_value,
                    "actual": {**graph_value["actual"], "latency_ms": None},
                }
            if coordinator_value.get("actual") is not None:
                coordinator_value = {
                    **coordinator_value,
                    "actual": {**coordinator_value["actual"], "latency_ms": None},
                }
        if key == "budget":
            graph_value = {**graph_value, "spent_ms": None}
            coordinator_value = {**coordinator_value, "spent_ms": None}
        assert graph_value == coordinator_value, key

    assert graph_payload["node_sequence"] == _EXPECTED_NODES[scenario_id]


# ---------------------------------------------------------------------------
# Gemini failures never fall back to mock
# ---------------------------------------------------------------------------


def test_gemini_rate_limit_failure_does_not_fall_back_to_mock() -> None:
    client = FakeClient(error=FakeSdkError(RAW_ERROR_TEXT, code=429, status="RESOURCE_EXHAUSTED"))
    payload = gemini_service(client).run(scenario_id="math_correct")

    assert payload["ok"] is True
    assert payload["mock_inference"] is False
    assert payload["real_model_inference"] is False
    assert payload["gemini_called"] is True
    assert payload["provider"]["call_attempted"] is True
    assert payload["provider"]["real_inference"] is False
    assert payload["initial"]["status"] == "provider_failure"
    assert payload["initial"]["answer_text"] is None
    assert payload["initial"]["failure"]["code"] == "provider_rate_limit"
    assert payload["initial"]["failure"]["provider_failure_kind"] == "rate_limit"
    assert payload["final"]["action"] == "abstain"
    assert payload["final"]["answer_text"] is None
    assert RAW_ERROR_TEXT not in json.dumps(payload)


def test_gemini_timeout_failure_is_reported() -> None:
    client = FakeClient(error=FakeSdkError(RAW_ERROR_TEXT, status="DEADLINE_EXCEEDED"))
    payload = gemini_service(client).run(scenario_id="math_correct")

    assert payload["initial"]["status"] == "timeout"
    assert payload["initial"]["failure"]["code"] == "provider_timeout"
    assert payload["initial"]["failure"]["provider_failure_kind"] == "timeout"
    assert payload["final"]["action"] == "abstain"
    assert payload["real_model_inference"] is False
    assert RAW_ERROR_TEXT not in json.dumps(payload)


def test_gemini_not_found_failure_is_unavailable() -> None:
    client = FakeClient(error=FakeSdkError(RAW_ERROR_TEXT, code=404, status="NOT_FOUND"))
    payload = gemini_service(client).run(scenario_id="math_correct")

    assert payload["initial"]["failure"]["provider_failure_kind"] == "unavailable"
    assert payload["final"]["action"] == "abstain"


def test_gemini_without_sdk_fails_closed_with_503(monkeypatch: pytest.MonkeyPatch) -> None:
    import neuroroute.demo.providers as demo_providers

    monkeypatch.setattr(demo_providers, "sdk_installed", lambda: False)
    service = DemoService(
        provider="gemini",
        env={"GEMINI_API_KEY": SENTINEL_KEY},
        dotenv_path=Path("/nonexistent/.env"),
        orchestration="coordinator",
    )
    with pytest.raises(DemoError) as caught:
        service.run(scenario_id="math_correct")

    assert caught.value.status_code == 503
    assert caught.value.code == "provider_sdk_missing"
    assert SENTINEL_KEY not in str(caught.value)


def test_gemini_without_key_fails_closed_with_503() -> None:
    service = DemoService(
        provider="gemini",
        env={},
        dotenv_path=Path("/nonexistent/.env"),
        orchestration="coordinator",
    )
    with pytest.raises(DemoError) as caught:
        service.run(scenario_id="math_correct")

    assert caught.value.status_code == 503
    assert caught.value.code == "provider_not_configured"
    assert "GEMINI_API_KEY" in str(caught.value)
    assert SENTINEL_KEY not in str(caught.value)


# ---------------------------------------------------------------------------
# HTTP layer: provider block, availability, and error mapping
# ---------------------------------------------------------------------------


def test_health_and_catalog_report_provider_availability() -> None:
    service = DemoService(
        orchestration="coordinator",
        env={"GEMINI_API_KEY": SENTINEL_KEY},
        dotenv_path=Path("/nonexistent/.env"),
    )
    app = DemoApplication(service=service, static_dir=STATIC_DIR)

    health = json.loads(app.handle("GET", "/api/health").body)
    assert health["provider"]["default"] == "mock"
    modes = {entry["mode"]: entry for entry in health["provider"]["providers"]}
    assert modes["mock"]["available"] is True
    assert modes["gemini"]["available"] is True
    assert modes["gemini"]["api_key_present"] is True
    assert modes["gemini"]["billing_enabled"] is False
    assert SENTINEL_KEY not in json.dumps(health)

    catalog = json.loads(app.handle("GET", "/api/scenarios").body)
    assert catalog["provider"]["default"] == "mock"
    assert catalog["mock_inference"] is True
    assert len(catalog["scenarios"]) == 4
    assert SENTINEL_KEY not in json.dumps(catalog)


def test_health_reports_gemini_unavailable_without_key() -> None:
    service = DemoService(
        orchestration="coordinator",
        env={},
        dotenv_path=Path("/nonexistent/.env"),
    )
    app = DemoApplication(service=service, static_dir=STATIC_DIR)
    health = json.loads(app.handle("GET", "/api/health").body)
    gemini = next(entry for entry in health["provider"]["providers"] if entry["mode"] == "gemini")
    assert gemini["available"] is False
    assert gemini["reason"] == "gemini_api_key_missing"


def test_run_endpoint_rejects_unknown_provider_with_400() -> None:
    app = DemoApplication(service=DemoService(orchestration="coordinator"), static_dir=STATIC_DIR)
    response = app.handle(
        "POST",
        "/api/run",
        json.dumps({"scenario_id": "math_correct", "provider": "openai"}).encode(),
    )
    assert response.status == 400
    payload = json.loads(response.body)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "validation_error"


def test_run_endpoint_maps_missing_key_to_503() -> None:
    service = DemoService(
        orchestration="coordinator",
        env={},
        dotenv_path=Path("/nonexistent/.env"),
    )
    app = DemoApplication(service=service, static_dir=STATIC_DIR)
    response = app.handle(
        "POST",
        "/api/run",
        json.dumps({"scenario_id": "math_correct", "provider": "gemini"}).encode(),
    )
    assert response.status == 503
    payload = json.loads(response.body)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "provider_not_configured"
    assert payload["mode"] == "gemini_live"
    assert payload["mock_inference"] is False
    assert any("mock path only" in line for line in payload["limitations"])
    assert SENTINEL_KEY not in json.dumps(payload)


def test_run_endpoint_accepts_gemini_with_fake_client() -> None:
    service = gemini_service(FakeClient(response=make_response()))
    app = DemoApplication(service=service, static_dir=STATIC_DIR)
    response = app.handle(
        "POST",
        "/api/run",
        json.dumps({"scenario_id": "math_correct", "provider": "gemini"}).encode(),
    )
    assert response.status == 200
    payload = json.loads(response.body)
    assert payload["provider"]["effective"] == "gemini"
    assert payload["real_model_inference"] is True
