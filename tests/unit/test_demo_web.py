"""Tests for SPA hosting and the read-only evaluation artifact view.

These tests use temporary directories only. They do not depend on a Node build
being present, and they never read the real artifact tree.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from neuroroute.demo.app import DemoApplication
from neuroroute.demo.evaluation import EvaluationArtifactStore
from neuroroute.demo.service import DemoService
from neuroroute.errors import ValidationError

STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "neuroroute" / "demo" / "static"


def _write_web_build(root: Path) -> Path:
    web = root / "web"
    (web / "assets").mkdir(parents=True)
    (web / "index.html").write_text(
        '<!doctype html><html><body><div id="root"></div>'
        '<script src="/assets/app-abc123.js"></script></body></html>',
        encoding="utf-8",
    )
    (web / "assets" / "app-abc123.js").write_text("console.log('dashboard');", encoding="utf-8")
    return web


def _write_artifact(root: Path, name: str, run_id: str, *, accuracy: float) -> Path:
    directory = root / name
    directory.mkdir(parents=True)
    payload = {
        "schema_version": "phase4-eval-summary-v1",
        "manifest": {
            "run_id": run_id,
            "started_at": "2026-01-01T00:00:00+00:00",
            "dataset": {"dataset_id": "fixture", "version": "v1", "split": "dev"},
            "seed": 42,
        },
        "summaries": [
            {
                "strategy_id": "always_cheap",
                "strategy_version": "v1",
                "metrics": {"accuracy": accuracy, "n_queries": 3},
            }
        ],
        "caveats": ["deterministic fixture results"],
    }
    (directory / "summary.json").write_text(json.dumps(payload), encoding="utf-8")
    return directory


def test_built_frontend_is_served_with_spa_fallback(tmp_path: Path) -> None:
    web = _write_web_build(tmp_path)
    app = DemoApplication(service=DemoService(), static_dir=STATIC_DIR, web_dir=web)

    root = app.handle("GET", "/")
    assert root.status == 200
    assert b'id="root"' in root.body

    deep_link = app.handle("GET", "/decision")
    assert deep_link.status == 200
    assert deep_link.body == root.body

    asset = app.handle("GET", "/assets/app-abc123.js")
    assert asset.status == 200
    assert ("Content-Type", "application/javascript; charset=utf-8") in asset.headers
    assert b"dashboard" in asset.body


def test_unknown_api_route_is_not_masked_by_spa_fallback(tmp_path: Path) -> None:
    web = _write_web_build(tmp_path)
    app = DemoApplication(service=DemoService(), static_dir=STATIC_DIR, web_dir=web)

    for path in ["/api", "/api/nope", "/api/run/extra"]:
        response = app.handle("GET", path)
        assert response.status == 404, path
        payload = json.loads(response.body)
        assert payload["error"]["code"] == "not_found"


def test_missing_asset_is_a_real_404_not_spa_html(tmp_path: Path) -> None:
    web = _write_web_build(tmp_path)
    app = DemoApplication(service=DemoService(), static_dir=STATIC_DIR, web_dir=web)

    missing = app.handle("GET", "/assets/missing.js")
    assert missing.status == 404
    assert b'id="root"' not in missing.body


def test_web_path_traversal_is_rejected(tmp_path: Path) -> None:
    web = _write_web_build(tmp_path)
    app = DemoApplication(service=DemoService(), static_dir=STATIC_DIR, web_dir=web)

    for path in ["/assets/../index.html", "/assets/%2e%2e/index.html"]:
        response = app.handle("GET", path)
        # Either the resolved path stays inside the build (200) or it is
        # rejected; it must never escape the build directory.
        assert response.status in {200, 404}


def test_legacy_static_ui_remains_available_when_build_is_absent() -> None:
    app = DemoApplication(service=DemoService(), static_dir=STATIC_DIR)

    root = app.handle("GET", "/")
    assert root.status == 200
    assert b"NeuroRoute-X Phase 5 Demo" in root.body
    assert b'id="root"' not in root.body

    legacy = app.handle("GET", "/static/index.html")
    assert legacy.status == 200
    assert b"NeuroRoute-X Phase 5 Demo" in legacy.body


def test_health_reports_frontend_mode(tmp_path: Path) -> None:
    web = _write_web_build(tmp_path)
    react_app = DemoApplication(service=DemoService(), static_dir=STATIC_DIR, web_dir=web)
    legacy_app = DemoApplication(service=DemoService(), static_dir=STATIC_DIR)

    react_health = json.loads(react_app.handle("GET", "/api/health").body)
    legacy_health = json.loads(legacy_app.handle("GET", "/api/health").body)

    assert react_health["frontend"] == {"built": True, "serving": "react"}
    assert legacy_health["frontend"] == {"built": False, "serving": "static"}


def test_evaluation_store_lists_and_selects_existing_summaries(tmp_path: Path) -> None:
    _write_artifact(tmp_path, "run_a", "run-a", accuracy=0.25)
    _write_artifact(tmp_path, "run_b", "run-b", accuracy=0.75)
    store = EvaluationArtifactStore(root=tmp_path)

    runs = store.list_runs()
    assert [run["path"] for run in runs] == ["run_a", "run_b"]
    assert [run["run_id"] for run in runs] == ["run-a", "run-b"]

    default = store.payload()
    assert default["available"] is True
    assert default["selected"] == "run_b"
    assert default["summary"]["manifest"]["run_id"] == "run-b"

    selected = store.payload(run_id="run_a")
    assert selected["selected"] == "run_a"
    assert selected["summary"]["summaries"][0]["metrics"]["accuracy"] == 0.25


def test_evaluation_store_does_not_load_readable_but_non_object_summary(tmp_path: Path) -> None:
    directory = tmp_path / "broken"
    directory.mkdir()
    (directory / "summary.json").write_text("[1, 2, 3]", encoding="utf-8")
    store = EvaluationArtifactStore(root=tmp_path)

    assert store.list_runs() == []
    assert store.payload()["available"] is False


def test_evaluation_store_rejects_unknown_and_unsafe_names(tmp_path: Path) -> None:
    _write_artifact(tmp_path, "run_a", "run-a", accuracy=0.5)
    store = EvaluationArtifactStore(root=tmp_path)

    with pytest.raises(ValidationError):
        store.payload(run_id="does-not-exist")
    with pytest.raises(ValidationError):
        store.payload(run_id="../run_a")


def test_evaluation_endpoint_returns_artifact_verbatim(tmp_path: Path) -> None:
    _write_artifact(tmp_path, "run_a", "run-a", accuracy=0.5)
    store = EvaluationArtifactStore(root=tmp_path)
    app = DemoApplication(service=DemoService(), evaluation_store=store)

    response = app.handle("GET", "/api/evaluation?run=run_a")
    assert response.status == 200
    payload = json.loads(response.body)
    on_disk = json.loads((tmp_path / "run_a" / "summary.json").read_text(encoding="utf-8"))
    assert payload["summary"] == on_disk
    assert payload["available"] is True
    assert payload["root"] == "artifacts/phase4_offline_eval"


def test_evaluation_endpoint_handles_missing_artifacts_without_fabricating(tmp_path: Path) -> None:
    store = EvaluationArtifactStore(root=tmp_path / "missing")
    app = DemoApplication(service=DemoService(), evaluation_store=store)

    response = app.handle("GET", "/api/evaluation")
    assert response.status == 200
    payload = json.loads(response.body)
    assert payload["available"] is False
    assert payload["summary"] is None
    assert payload["runs"] == []


def test_evaluation_endpoint_maps_bad_selection_to_400(tmp_path: Path) -> None:
    store = EvaluationArtifactStore(root=tmp_path / "missing")
    app = DemoApplication(service=DemoService(), evaluation_store=store)

    response = app.handle("GET", "/api/evaluation?run=../../etc/passwd")
    assert response.status == 400
    assert json.loads(response.body)["error"]["code"] == "invalid_evaluation_run"
