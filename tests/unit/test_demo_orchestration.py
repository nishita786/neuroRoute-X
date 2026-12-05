"""Unit tests for Phase 6.1 demo orchestration integration.

The tests cover both orchestration modes, parity of the serialized result,
actual graph traces, per-request overrides, and the coordinator fallback when
the optional LangGraph extra is unavailable. All inference is deterministic
mock inference; no network, Gemini, billing, or code execution is involved.
"""

from __future__ import annotations

import copy
import json

import pytest

import neuroroute.demo.service as service_module
from neuroroute.demo.app import DemoApplication
from neuroroute.demo.service import DemoError, DemoService, demo_scenarios

_ORCHESTRATION_KEYS = frozenset(
    {
        "orchestration",
        "orchestration_requested",
        "orchestration_effective",
        "orchestration_fallback",
        "orchestration_fallback_reason",
        "orchestration_graph_available",
        "orchestration_status",
        "graph_executed",
        "trace",
        "node_sequence",
    }
)

_EXPECTED_NODES = {
    "math_correct": ["initial", "decision", "challenge", "finalize"],
    "math_incorrect": ["initial", "decision", "challenge", "finalize"],
    "math_inconclusive": ["initial", "decision", "challenge", "finalize"],
    "code_unavailable": ["initial", "decision", "finalize"],
}


def _comparable(payload: dict[str, object]) -> dict[str, object]:
    comparable = {key: value for key, value in payload.items() if key not in _ORCHESTRATION_KEYS}
    # Measured challenge wall-clock fields legitimately differ between two
    # runs by a millisecond; they are not episode semantics. Drop only those
    # paths (configured/estimated latencies and all USD values still compare).
    comparable = copy.deepcopy(comparable)
    challenge = comparable.get("challenge")
    if isinstance(challenge, dict):
        for key in ("executor_elapsed_ms", "verification_latency_ms"):
            challenge.pop(key, None)
        actual_cost = challenge.get("actual_cost")
        if isinstance(actual_cost, dict):
            actual_cost.pop("latency_ms", None)
        evidence = challenge.get("evidence")
        if isinstance(evidence, dict):
            evidence.pop("latency_ms", None)
    budget = comparable.get("budget")
    if isinstance(budget, dict):
        budget.pop("spent_ms", None)
    latency = comparable.get("latency")
    if isinstance(latency, dict):
        latency.pop("challenge_ms", None)
        latency.pop("total_ms", None)
    return comparable


def _require_graph(service: DemoService) -> None:
    if not service.graph_available:
        pytest.skip("LangGraph optional extra is not installed")


@pytest.mark.parametrize(
    "scenario_id",
    [scenario.scenario_id for scenario in demo_scenarios()],
)
def test_both_modes_preserve_identical_episode_semantics(scenario_id: str) -> None:
    coordinator_payload = DemoService(orchestration="coordinator").run(scenario_id=scenario_id)
    graph_payload = DemoService(orchestration="langgraph").run(scenario_id=scenario_id)

    assert _comparable(graph_payload) == _comparable(coordinator_payload)


@pytest.mark.parametrize(
    "scenario_id",
    [scenario.scenario_id for scenario in demo_scenarios()],
)
def test_langgraph_mode_returns_only_nodes_that_actually_ran(scenario_id: str) -> None:
    service = DemoService(orchestration="langgraph")
    _require_graph(service)

    payload = service.run(scenario_id=scenario_id)
    expected = _EXPECTED_NODES[scenario_id]

    assert payload["orchestration"] == "langgraph"
    assert payload["graph_executed"] is True
    assert payload["node_sequence"] == expected
    assert [event["node"] for event in payload["trace"]] == expected

    for event in payload["trace"]:
        assert set(event) >= {
            "node",
            "status",
            "route",
            "duration_ms",
            "summary",
            "detail",
        }
        assert event["status"] in {"ok", "degraded", "error"}
        assert isinstance(event["duration_ms"], (int, float))
        assert event["duration_ms"] >= 0.0


def test_coordinator_mode_does_not_fabricate_a_trace() -> None:
    payload = DemoService(orchestration="coordinator").run(scenario_id="math_correct")

    assert payload["orchestration"] == "coordinator"
    assert payload["orchestration_requested"] == "coordinator"
    assert payload["graph_executed"] is False
    assert payload["trace"] == []
    assert payload["node_sequence"] == []


def test_request_level_override_selects_the_requested_mode() -> None:
    service = DemoService(orchestration="coordinator")
    _require_graph(service)

    graph_payload = service.run(
        scenario_id="math_correct",
        orchestration="langgraph",
    )
    coordinator_payload = service.run(
        scenario_id="math_correct",
        orchestration="coordinator",
    )

    assert graph_payload["orchestration"] == "langgraph"
    assert graph_payload["graph_executed"] is True
    assert graph_payload["node_sequence"] == [
        "initial",
        "decision",
        "challenge",
        "finalize",
    ]
    assert coordinator_payload["orchestration"] == "coordinator"
    assert coordinator_payload["graph_executed"] is False
    assert coordinator_payload["trace"] == []


def test_coordinator_fallback_when_langgraph_is_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def unavailable() -> object:
        raise ModuleNotFoundError("No module named 'langgraph'")

    monkeypatch.setattr(service_module, "_load_episode_graph", unavailable)

    service = DemoService(orchestration="langgraph")
    assert service.graph_available is False
    assert service.orchestration.effective == "coordinator"
    assert service.orchestration.fallback is True
    assert service.orchestration.fallback_reason == "langgraph_unavailable"

    payload = service.run(scenario_id="math_correct")
    assert payload["orchestration"] == "coordinator"
    assert payload["orchestration_requested"] == "langgraph"
    assert payload["orchestration_fallback"] is True
    assert payload["orchestration_fallback_reason"] == "langgraph_unavailable"
    assert payload["graph_executed"] is False
    assert payload["trace"] == []
    assert payload["final"]["action"] == "accept"
    assert payload["final"]["challenges_used"] == 1


def test_non_graph_coordinator_falls_back_without_building_a_graph() -> None:
    class FakeCoordinator:
        async def run(self, **_kwargs: object) -> object:
            raise AssertionError("not executed in this test")

    service = DemoService(
        coordinator=FakeCoordinator(),  # type: ignore[arg-type]
        orchestration="langgraph",
    )

    assert service.graph_available is False
    assert service.orchestration.effective == "coordinator"
    assert service.orchestration.fallback is True
    assert service.orchestration.fallback_reason == "coordinator_not_graph_compatible"


def test_invalid_orchestration_is_rejected_safely() -> None:
    with pytest.raises(DemoError) as excinfo:
        DemoService().run(
            scenario_id="math_correct",
            orchestration="simulated",
        )

    assert excinfo.value.status_code == 400
    assert excinfo.value.code == "validation_error"


def test_environment_selects_the_default_orchestration(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(service_module.ORCHESTRATION_ENV, raising=False)
    monkeypatch.delenv(service_module.ORCHESTRATION_ENV_ALIAS, raising=False)
    assert DemoService().orchestration.requested == "langgraph"

    monkeypatch.setenv(service_module.ORCHESTRATION_ENV, "coordinator")
    service = DemoService()
    assert service.orchestration.requested == "coordinator"
    assert service.orchestration.effective == "coordinator"

    explicit = DemoService(orchestration="langgraph")
    assert explicit.orchestration.requested == "langgraph"


def test_langgraph_mode_invokes_the_compiled_graph_runner(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if not DemoService(orchestration="coordinator").graph_available:
        pytest.skip("LangGraph optional extra is not installed")

    calls: list[dict[str, object]] = []
    real_load = service_module._load_episode_graph
    real_graph_type = real_load()

    class CountingGraph:
        def __init__(self, coordinator: object) -> None:
            self._inner = real_graph_type(coordinator)

        async def run(self, **kwargs: object) -> object:
            calls.append(kwargs)
            return await self._inner.run(**kwargs)

    monkeypatch.setattr(service_module, "_load_episode_graph", lambda: CountingGraph)

    service = DemoService(orchestration="langgraph")
    payload = service.run(scenario_id="math_correct")

    assert len(calls) == 1
    assert payload["graph_executed"] is True
    assert payload["node_sequence"] == [
        "initial",
        "decision",
        "challenge",
        "finalize",
    ]


def test_http_run_accepts_orchestration_and_returns_the_real_trace() -> None:
    service = DemoService(orchestration="coordinator")
    _require_graph(service)
    app = DemoApplication(service=service)

    response = app.handle(
        "POST",
        "/api/run",
        json.dumps({"scenario_id": "math_correct", "orchestration": "langgraph"}).encode("utf-8"),
    )

    assert response.status == 200
    payload = json.loads(response.body)
    assert payload["orchestration"] == "langgraph"
    assert payload["graph_executed"] is True
    assert [event["node"] for event in payload["trace"]] == [
        "initial",
        "decision",
        "challenge",
        "finalize",
    ]


def test_http_catalog_and_health_expose_orchestration_without_breaking_contracts() -> None:
    service = DemoService(orchestration="coordinator")
    app = DemoApplication(service=service)

    health = json.loads(app.handle("GET", "/api/health").body)
    catalog = json.loads(app.handle("GET", "/api/scenarios").body)

    assert health["mock_inference"] is True
    assert health["orchestration"]["effective"] == "coordinator"
    assert catalog["mock_inference"] is True
    assert catalog["orchestration"]["requested"] == "coordinator"
    assert len(catalog["scenarios"]) == 4
    assert catalog["checkers"]["code"][0]["availability"] == "unavailable"


def test_http_invalid_orchestration_maps_to_400() -> None:
    app = DemoApplication(service=DemoService(orchestration="coordinator"))

    response = app.handle(
        "POST",
        "/api/run",
        json.dumps({"scenario_id": "math_correct", "orchestration": "simulated"}).encode("utf-8"),
    )

    assert response.status == 400
    payload = json.loads(response.body)
    assert payload["ok"] is False
    assert payload["error"]["code"] == "validation_error"
