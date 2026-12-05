"""Phase 10.1 tests: verification profile wired through the live DemoService path.

Both profiles are exercised through ``DemoService`` (coordinator construction,
executor projector, registry trust level, API serialization), not only through
isolated projector tests. Gemini is exercised only with an injected fake
client; no live call is made.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from neuroroute.demo.app import DemoApplication
from neuroroute.demo.service import (
    VERIFICATION_ENV,
    DemoService,
    parse_verification_profile,
)
from neuroroute.errors import ValidationError

STATIC_DIR = Path(__file__).resolve().parents[2] / "src" / "neuroroute" / "demo" / "static"
MISSING_DOTENV = Path("/nonexistent/.env")


class FakeModels:
    def __init__(self, text: str = "Answer: 4") -> None:
        self.text = text
        self.calls: list[dict[str, Any]] = []

    async def generate_content(
        self, *, model: str, contents: str, config: dict[str, object]
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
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
    def __init__(self, text: str = "Answer: 4") -> None:
        self.models = FakeModels(text)
        self.aio = SimpleNamespace(models=self.models)


def math_checker(payload: dict[str, Any]) -> dict[str, Any]:
    return next(c for c in payload["checkers"] if c["challenger"] == "math_benchmark")


# ---------------------------------------------------------------------------
# Profile parsing / configuration
# ---------------------------------------------------------------------------


def test_parse_verification_profile() -> None:
    assert parse_verification_profile("untrusted") == "untrusted"
    assert parse_verification_profile(" TRUSTED_EXACT ") == "trusted_exact"
    with pytest.raises(ValidationError):
        parse_verification_profile("trusted")
    with pytest.raises(ValidationError):
        DemoService(orchestration="coordinator", verification_profile="sometimes")


def test_default_profile_is_untrusted() -> None:
    service = DemoService(orchestration="coordinator", env={})
    assert service.verification_profile == "untrusted"


def test_profile_from_injected_env_mapping() -> None:
    service = DemoService(
        orchestration="coordinator",
        env={VERIFICATION_ENV: "trusted_exact"},
    )
    assert service.verification_profile == "trusted_exact"


def test_profile_from_process_environment(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(VERIFICATION_ENV, "trusted_exact")
    monkeypatch.delenv("NEUROROUTE_PROVIDER", raising=False)
    service = DemoService(orchestration="coordinator")
    assert service.verification_profile == "trusted_exact"
    monkeypatch.delenv(VERIFICATION_ENV, raising=False)


# ---------------------------------------------------------------------------
# DemoService execution path (mock provider)
# ---------------------------------------------------------------------------


def test_default_untrusted_profile_preserves_phase9_demo_semantics() -> None:
    payload = DemoService(orchestration="coordinator", env={}).run(scenario_id="math_correct")

    assert payload["verification_profile"] == "untrusted"
    assert payload["provider"]["verification_profile"] == "untrusted"
    assert math_checker(payload)["trust_level"] == "untrusted"
    assert payload["final"]["action"] == "accept"
    assert payload["final"]["reason"] == "accept_non_authoritative_checker_pass"
    assert payload["final"]["verification_authoritative"] is False
    assert payload["final"]["proof"] is False
    assert payload["final"]["correctness_claim"] is None
    evidence = payload["challenge"]["evidence"]
    assert evidence["authoritative"] is False
    assert evidence["detail"]["checker_trust_level"] == "untrusted"
    assert evidence["detail"]["verification_authoritative"] is False


def test_trusted_exact_profile_accepts_authoritative_pass() -> None:
    payload = DemoService(
        orchestration="coordinator",
        verification_profile="trusted_exact",
        env={},
    ).run(scenario_id="math_correct")

    assert payload["verification_profile"] == "trusted_exact"
    assert payload["provider"]["verification_profile"] == "trusted_exact"
    assert math_checker(payload)["trust_level"] == "trusted_exact"

    assert payload["final"]["action"] == "accept"
    assert payload["final"]["reason"] == "accept_authoritative_checker_pass"
    assert payload["final"]["verification_authoritative"] is True
    assert payload["final"]["proof"] is False
    assert payload["final"]["correctness_claim"] is None

    evidence = payload["challenge"]["evidence"]
    assert evidence["status"] == "pass"
    assert evidence["authoritative"] is True
    assert evidence["detail"]["checker_trust_level"] == "trusted_exact"
    assert evidence["detail"]["verification_authoritative"] is True
    assert payload["post_challenge"]["verification_authoritative"] is True
    assert any("authoritative exact verdict" in line for line in payload["limitations"])


def test_trusted_exact_profile_abstains_on_authoritative_fail() -> None:
    payload = DemoService(
        orchestration="coordinator",
        verification_profile="trusted_exact",
        env={},
    ).run(scenario_id="math_incorrect")

    assert payload["final"]["action"] == "abstain"
    assert payload["final"]["reason"] == "abstain_authoritatively_contradicted"
    assert payload["final"]["verification_authoritative"] is True
    assert payload["final"]["answer_text"] is None
    assert payload["challenge"]["evidence"]["status"] == "fail"
    assert payload["challenge"]["evidence"]["authoritative"] is True


def test_trusted_exact_profile_never_promotes_inconclusive() -> None:
    payload = DemoService(
        orchestration="coordinator",
        verification_profile="trusted_exact",
        env={},
    ).run(scenario_id="math_inconclusive")

    assert payload["verification_profile"] == "trusted_exact"
    assert payload["challenge"]["evidence"]["status"] == "inconclusive"
    assert payload["challenge"]["evidence"]["detail"]["checker_trust_level"] == "trusted_exact"
    assert payload["challenge"]["evidence"]["detail"]["verification_authoritative"] is False
    assert payload["final"]["verification_authoritative"] is False
    assert payload["final"]["action"] == "abstain"


def test_trusted_exact_profile_code_remains_unavailable() -> None:
    payload = DemoService(
        orchestration="coordinator",
        verification_profile="trusted_exact",
        env={},
    ).run(scenario_id="code_unavailable")

    assert payload["verification_profile"] == "trusted_exact"
    assert payload["candidate_code_executed"] is False
    assert payload["final"]["action"] == "abstain"
    assert payload["final"]["reason"] == "abstain_no_challenge"
    assert payload["final"]["verification_authoritative"] is False


# ---------------------------------------------------------------------------
# Gemini path with a fake client (offline) honours the same profile wiring
# ---------------------------------------------------------------------------


def test_trusted_profile_applies_to_fake_gemini_runs() -> None:
    client = FakeClient("Answer: 4")
    service = DemoService(
        provider="gemini",
        gemini_client=client,
        verification_profile="trusted_exact",
        env={},
        dotenv_path=MISSING_DOTENV,
        orchestration="coordinator",
    )
    payload = service.run(scenario_id="math_correct")

    assert payload["mode"] == "gemini_live"
    assert payload["real_model_inference"] is True
    assert payload["verification_profile"] == "trusted_exact"
    assert payload["final"]["reason"] == "accept_authoritative_checker_pass"
    assert payload["final"]["verification_authoritative"] is True
    assert len(client.models.calls) == 1


def test_untrusted_profile_applies_to_fake_gemini_runs() -> None:
    client = FakeClient("Answer: 4")
    service = DemoService(
        provider="gemini",
        gemini_client=client,
        env={},
        dotenv_path=MISSING_DOTENV,
        orchestration="coordinator",
    )
    payload = service.run(scenario_id="math_correct")

    assert payload["verification_profile"] == "untrusted"
    assert payload["final"]["reason"] == "accept_non_authoritative_checker_pass"
    assert payload["final"]["verification_authoritative"] is False


# ---------------------------------------------------------------------------
# HTTP exposure
# ---------------------------------------------------------------------------


def test_health_catalog_and_run_expose_trusted_profile() -> None:
    service = DemoService(
        orchestration="coordinator",
        verification_profile="trusted_exact",
        env={},
    )
    app = DemoApplication(service=service, static_dir=STATIC_DIR)

    health = json.loads(app.handle("GET", "/api/health").body)
    assert health["verification_profile"] == "trusted_exact"

    catalog = json.loads(app.handle("GET", "/api/scenarios").body)
    assert catalog["verification_profile"] == "trusted_exact"
    assert catalog["checkers"]["math"][0]["trust_level"] == "trusted_exact"
    assert catalog["checkers"]["code"][0]["trust_level"] == "untrusted"

    response = app.handle(
        "POST",
        "/api/run",
        json.dumps({"scenario_id": "math_correct"}).encode(),
    )
    assert response.status == 200
    payload = json.loads(response.body)
    assert payload["verification_profile"] == "trusted_exact"
    assert payload["final"]["verification_authoritative"] is True


def test_health_exposes_default_untrusted_profile() -> None:
    app = DemoApplication(
        service=DemoService(orchestration="coordinator", env={}),
        static_dir=STATIC_DIR,
    )
    health = json.loads(app.handle("GET", "/api/health").body)
    assert health["verification_profile"] == "untrusted"
