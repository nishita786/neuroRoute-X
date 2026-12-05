"""Unit tests for Phase 9 demo provider selection.

These tests never call a live provider. Gemini is exercised only through an
injected fake client, and key handling is checked with sentinel values that must
never appear in a payload or an error.
"""

from __future__ import annotations

import asyncio
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from neuroroute.demo import providers
from neuroroute.demo.providers import (
    GEMINI_MODEL,
    GEMINI_PRICING,
    ProviderConfigurationError,
    ProviderMode,
    build_gemini_initial_provider,
    gemini_availability,
    parse_provider,
    read_dotenv,
    resolve_api_key,
)
from neuroroute.domain.enums import AnswerStage, ProviderFailureKind, TaskType
from neuroroute.domain.models import Answer
from neuroroute.errors import ProviderError, ValidationError
from neuroroute.providers.base import (
    EscalationRequest,
    InitialAnswerRequest,
    RepairRequest,
)

SENTINEL_KEY = "sentinel-gemini-key-never-print"
RAW_ERROR_TEXT = "raw-sdk-error-text-never-print"


class FakeModels:
    def __init__(self, *, response: object = None, error: BaseException | None = None) -> None:
        self.response = response
        self.error = error
        self.calls: list[dict[str, object]] = []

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
            prompt_token_count=11,
            candidates_token_count=7,
            thoughts_token_count=None,
        ),
        prompt_feedback=None,
    )


def initial_request() -> InitialAnswerRequest:
    return InitialAnswerRequest(query="What is 2 + 2?", task_type=TaskType.MATH)


def test_parse_provider_accepts_only_supported_modes() -> None:
    assert parse_provider("mock") == "mock"
    assert parse_provider(" GEMINI ") == "gemini"
    assert parse_provider(ProviderMode.GEMINI) == "gemini"
    for bad in ["", "openai", None, 3]:
        with pytest.raises(ValidationError):
            parse_provider(bad)  # type: ignore[arg-type]


def test_gemini_pricing_is_base_tier_free_and_zero_price() -> None:
    assert GEMINI_MODEL.name == "gemini-3.1-flash-lite"
    assert GEMINI_MODEL.tier.value == "base"
    assert GEMINI_PRICING.model_id == GEMINI_MODEL.name
    assert GEMINI_PRICING.free_tier is True
    assert GEMINI_PRICING.input_usd_per_million == 0.0
    assert GEMINI_PRICING.output_usd_per_million == 0.0
    assert GEMINI_PRICING.cost_usd(100, 200) == 0.0


def test_read_dotenv_parses_minimal_file(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(
        "\n".join(
            [
                "# comment",
                "",
                "GEMINI_API_KEY=plain-value",
                "export QUOTED='single'",
                'DOUBLE="double"',
                "IGNORED",
            ]
        ),
        encoding="utf-8",
    )
    values = read_dotenv(path)
    assert values["GEMINI_API_KEY"] == "plain-value"
    assert values["QUOTED"] == "single"
    assert values["DOUBLE"] == "double"
    assert "IGNORED" not in values
    assert read_dotenv(tmp_path / "missing.env") == {}


def test_resolve_api_key_prefers_environment_then_dotenv(tmp_path: Path) -> None:
    path = tmp_path / ".env"
    path.write_text(f"GEMINI_API_KEY={SENTINEL_KEY}-from-file\n", encoding="utf-8")

    assert resolve_api_key(env={"GEMINI_API_KEY": SENTINEL_KEY}, dotenv_path=path) == SENTINEL_KEY
    assert resolve_api_key(env={}, dotenv_path=path) == f"{SENTINEL_KEY}-from-file"


def test_resolve_api_key_missing_is_value_free(tmp_path: Path) -> None:
    with pytest.raises(ProviderConfigurationError) as caught:
        resolve_api_key(env={}, dotenv_path=tmp_path / "missing.env")
    assert caught.value.status_code == 503
    assert caught.value.code == "provider_not_configured"
    assert "GEMINI_API_KEY" in str(caught.value)
    assert SENTINEL_KEY not in str(caught.value)


def test_gemini_availability_reports_booleans_without_the_key(tmp_path: Path) -> None:
    missing = gemini_availability(env={}, dotenv_path=tmp_path / "missing.env")
    assert missing["mode"] == "gemini"
    assert missing["api_key_present"] is False
    assert missing["configured"] is False
    assert missing["reason"] == "gemini_api_key_missing"
    assert missing["model"] == GEMINI_MODEL.name
    assert missing["billing_enabled"] is False
    assert SENTINEL_KEY not in json.dumps(missing)

    present = gemini_availability(
        env={"GEMINI_API_KEY": SENTINEL_KEY},
        dotenv_path=tmp_path / "missing.env",
    )
    assert present["api_key_present"] is True
    assert present["configured"] is True
    assert present["reason"] is None
    assert SENTINEL_KEY not in json.dumps(present)


def test_gemini_availability_reports_missing_sdk(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(providers, "sdk_installed", lambda: False)
    status = gemini_availability(
        env={"GEMINI_API_KEY": SENTINEL_KEY},
        dotenv_path=tmp_path / "missing.env",
    )
    assert status["sdk_installed"] is False
    assert status["configured"] is False
    assert status["reason"] == "gemini_sdk_missing"


def test_build_gemini_initial_provider_uses_fake_client_and_measures_usage() -> None:
    client = FakeClient(response=make_response("Answer: 4"))
    provider = build_gemini_initial_provider(client=client)
    completion = asyncio.run(provider.generate(initial_request()))

    assert completion.text == "Answer: 4"
    assert completion.model.name == GEMINI_MODEL.name
    assert completion.model.tier.value == "base"
    assert completion.tokens_in == 11
    assert completion.tokens_out == 7
    assert completion.cost_usd == 0.0
    assert len(client.models.calls) == 1
    assert client.models.calls[0]["model"] == GEMINI_MODEL.name


def test_build_gemini_initial_provider_without_key_fails_safely(tmp_path: Path) -> None:
    with pytest.raises(ProviderConfigurationError) as caught:
        build_gemini_initial_provider(env={}, dotenv_path=tmp_path / "missing.env")
    assert caught.value.status_code == 503
    assert "GEMINI_API_KEY" in str(caught.value)
    assert SENTINEL_KEY not in str(caught.value)


def test_build_gemini_initial_provider_without_sdk_fails_safely(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(providers, "sdk_installed", lambda: False)
    with pytest.raises(ProviderConfigurationError) as caught:
        build_gemini_initial_provider(
            env={"GEMINI_API_KEY": SENTINEL_KEY},
            dotenv_path=tmp_path / "missing.env",
        )
    assert caught.value.status_code == 503
    assert caught.value.code == "provider_sdk_missing"
    assert SENTINEL_KEY not in str(caught.value)


def test_inert_repair_and_escalation_fail_loudly() -> None:
    prior = Answer(text="Answer: 4", model=GEMINI_MODEL, stage=AnswerStage.INITIAL)
    repair_request = RepairRequest(
        query="What is 2 + 2?",
        task_type=TaskType.MATH,
        prior=prior,
        critique="checker disagreed",
    )
    escalation_request = EscalationRequest(
        query="What is 2 + 2?",
        task_type=TaskType.MATH,
        prior=prior,
        reason="demo escalation is unwired",
    )

    with pytest.raises(ProviderError) as repair_error:
        asyncio.run(providers.UnavailableRepairProvider().repair(repair_request))
    assert repair_error.value.kind is ProviderFailureKind.UNAVAILABLE

    with pytest.raises(ProviderError) as escalation_error:
        asyncio.run(providers.UnavailableEscalationProvider().escalate(escalation_request))
    assert escalation_error.value.kind is ProviderFailureKind.UNAVAILABLE


def test_importing_demo_providers_does_not_import_the_gemini_sdk() -> None:
    root = Path(__file__).resolve().parents[2]
    env = dict(os.environ)
    env["PYTHONPATH"] = str(root / "src")
    code = """
import json, sys
import neuroroute.demo.providers
loaded = sorted(
    name for name in sys.modules
    if name == "google.genai" or name.startswith("google.genai.")
)
print(json.dumps(loaded))
"""
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert json.loads(result.stdout.strip().splitlines()[-1]) == []
