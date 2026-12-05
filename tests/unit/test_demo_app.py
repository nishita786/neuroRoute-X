"""Unit tests for the Phase 5 demo HTTP layer and static assets.

These tests exercise the stdlib routing adapter directly plus one real
loopback request through ``ThreadingHTTPServer``. No external network is used.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.request
from pathlib import Path

import pytest

from neuroroute.demo.app import (
    DEFAULT_HOST,
    MAX_REQUEST_BYTES,
    DemoApplication,
    build_server,
)
from neuroroute.demo.service import DEMO_SCHEMA_VERSION, DemoService

STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "neuroroute" / "demo" / "static"


@pytest.fixture()
def app() -> DemoApplication:
    return DemoApplication(service=DemoService(), static_dir=STATIC_DIR)


def test_index_is_served_with_honest_labels(app: DemoApplication) -> None:
    response = app.handle("GET", "/")
    assert response.status == 200
    assert ("Content-Type", "text/html; charset=utf-8") in response.headers
    body = response.body.decode("utf-8")
    assert "DETERMINISTIC MOCK" in body
    assert "NOT REAL GEMINI" in body
    assert "Code execution is unavailable" in body
    assert "never executed" in body
    assert "https://" not in body


def test_static_assets_are_served(app: DemoApplication) -> None:
    expected = {
        "/static/styles.css": "text/css; charset=utf-8",
        "/static/app.js": "application/javascript; charset=utf-8",
    }
    for path, content_type in expected.items():
        response = app.handle("GET", path)
        assert response.status == 200, path
        assert ("Content-Type", content_type) in response.headers
        assert response.body


def test_static_path_traversal_is_rejected(app: DemoApplication) -> None:
    for path in [
        "/static/../app.py",
        "/static/%2e%2e/app.py",
        "/static/",
        "//etc/passwd",
    ]:
        response = app.handle("GET", path)
        assert response.status == 404, path


def test_unknown_route_and_method_are_safe(app: DemoApplication) -> None:
    missing = app.handle("GET", "/api/nope")
    assert missing.status == 404
    assert json.loads(missing.body)["error"]["code"] == "not_found"

    wrong_method = app.handle("DELETE", "/api/run")
    assert wrong_method.status == 405
    assert json.loads(wrong_method.body)["error"]["code"] == "method_not_allowed"


def test_health_and_scenarios_are_clearly_marked_mock(app: DemoApplication) -> None:
    health = app.handle("GET", "/api/health")
    assert health.status == 200
    payload = json.loads(health.body)
    assert payload["schema_version"] == DEMO_SCHEMA_VERSION
    assert payload["mock_inference"] is True

    scenarios = json.loads(app.handle("GET", "/api/scenarios").body)
    assert scenarios["mock_inference"] is True
    assert scenarios["gemini_called"] is False
    assert scenarios["candidate_code_executed"] is False
    assert scenarios["billing_enabled"] is False
    assert len(scenarios["scenarios"]) == 4
    assert scenarios["checkers"]["math"]
    assert scenarios["checkers"]["code"][0]["availability"] == "unavailable"


def test_run_endpoint_returns_an_episode_payload(app: DemoApplication) -> None:
    response = app.handle(
        "POST",
        "/api/run",
        json.dumps({"scenario_id": "math_correct"}).encode("utf-8"),
    )
    assert response.status == 200
    payload = json.loads(response.body)
    assert payload["ok"] is True
    assert payload["mock_inference"] is True
    assert payload["final"]["action"] == "accept"
    assert payload["initial"]["provider"] == "deterministic-scripted-mock"


def test_run_endpoint_maps_validation_failures_to_4xx(app: DemoApplication) -> None:
    cases = [
        (b"not json", "invalid_json", 400),
        (b"[]", "invalid_json", 400),
        (b"{}", "missing_query", 400),
        (
            json.dumps({"query": "What is 2 + 2?", "task_type": "history"}).encode(),
            "unsupported_task_type",
            400,
        ),
        (
            json.dumps({"scenario_id": "missing"}).encode(),
            "unknown_scenario",
            400,
        ),
    ]
    for body, code, status in cases:
        response = app.handle("POST", "/api/run", body)
        assert response.status == status, body
        payload = json.loads(response.body)
        assert payload["ok"] is False
        assert payload["error"]["code"] == code


def test_oversized_request_body_is_rejected(app: DemoApplication) -> None:
    response = app.handle(
        "POST",
        "/api/run",
        b"x" * (MAX_REQUEST_BYTES + 1),
    )
    assert response.status == 413
    assert json.loads(response.body)["error"]["code"] == "body_too_large"


def test_loopback_server_serves_ui_and_runs_episode() -> None:
    server = build_server("127.0.0.1", 0, service=DemoService(), static_dir=STATIC_DIR)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    host, port = server.server_address[:2]
    assert host == DEFAULT_HOST
    base = f"http://{host}:{port}"
    try:
        with urllib.request.urlopen(base + "/", timeout=5) as response:
            assert response.status == 200
            assert b"NeuroRoute-X Phase 5 Demo" in response.read()

        request = urllib.request.Request(
            base + "/api/run",
            data=json.dumps({"scenario_id": "math_incorrect"}).encode(),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=10) as response:
            payload = json.loads(response.read())
        assert payload["final"]["action"] == "abstain"
        assert payload["final"]["answer_text"] is None

        with pytest.raises(urllib.error.HTTPError) as excinfo:
            urllib.request.urlopen(base + "/api/nope", timeout=5)
        assert excinfo.value.code == 404
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_frontend_uses_text_content_for_untrusted_output() -> None:
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    assert "innerHTML" not in script
    assert "textContent" in script
    assert "/api/run" in script
    assert "/api/scenarios" in script
    # The UI must not contact anywhere except its own origin.
    assert "https://" not in script
    assert "http://" not in script
    assert "unavailable" in script
    assert "non-authoritative" in script


def test_legacy_static_ui_always_requests_mock() -> None:
    script = (STATIC_DIR / "app.js").read_text(encoding="utf-8")
    # The legacy UI has no provider selector; pinning mock keeps its labels true
    # and prevents an accidental live call when the process default is Gemini.
    assert 'provider: "mock"' in script


def test_stylesheet_is_local_and_responsive() -> None:
    css = (STATIC_DIR / "styles.css").read_text(encoding="utf-8")
    assert "@media (max-width: 880px)" in css
    assert "https://" not in css
    assert "url(" not in css
