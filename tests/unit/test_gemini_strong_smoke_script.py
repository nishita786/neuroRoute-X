"""Tests for the manually invoked Gemini STRONG smoke-test script.

Every test injects a fake client and a temporary synthetic ``.env`` file. No
network call, no SDK import, no real API key, and no model call happens here.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import os
import subprocess
import sys
from datetime import date
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from neuroroute.domain.enums import FinishReason, ModelTier, ProviderFailureKind, TaskType
from neuroroute.providers.base import EscalationRequest
from neuroroute.providers.gemini_prompts import render_escalation

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
SCRIPT_PATH = ROOT / "examples" / "gemini_strong_smoke_test.py"
BASE_SCRIPT_PATH = ROOT / "examples" / "gemini_base_smoke_test.py"

SENTINEL_KEY = "sentinel-api-key-never-print"
SENTINEL_ANSWER = "SENTINEL_RESPONSE_BODY_NEVER_PRINT"
SENTINEL_ERROR = "raw-sdk-error-text-never-print"
BASE_MODEL_ID = "gemini-3.1-flash-lite"


def load_script() -> Any:
    """Load the example script by path without executing ``__main__``."""

    spec = importlib.util.spec_from_file_location("gemini_strong_smoke_test", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = load_script()


def make_usage(
    *,
    prompt: int = 13,
    candidates: int = 9,
    thoughts: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
    )


def make_response(
    *,
    text: str = SENTINEL_ANSWER,
    finish_reason: object = "STOP",
    usage_metadata: object | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        candidates=[SimpleNamespace(finish_reason=finish_reason)],
        usage_metadata=make_usage() if usage_metadata is None else usage_metadata,
        prompt_feedback=None,
    )


class FakeSdkError(Exception):
    """Synthetic SDK error carrying the attributes the adapter inspects."""

    def __init__(self, *, code: int, status: str, message: str = SENTINEL_ERROR) -> None:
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
        config: dict[str, Any],
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.error is not None:
            raise self.error
        return self.response


class FakeClient:
    def __init__(self, *, response: object = None, error: BaseException | None = None) -> None:
        self.models = FakeModels(response=response, error=error)
        self.aio = SimpleNamespace(models=self.models)


def write_env_file(directory: Path, *, key: str | None = SENTINEL_KEY) -> Path:
    path = directory / ".env"
    lines = ["# synthetic test env file", "UNRELATED=value"]
    if key is not None:
        lines.append(f'export GEMINI_API_KEY="{key}"')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


def test_model_is_pinned_to_the_strong_tier() -> None:
    model = script.build_model()

    assert script.STRONG_MODEL_ID == "gemini-3.6-flash"
    assert model.name == "gemini-3.6-flash"
    assert model.tier is ModelTier.STRONG
    assert model.tier is not ModelTier.BASE


def test_timeout_budget_and_estimate_are_strict() -> None:
    assert script.ORCHESTRATOR_TIMEOUT_S == 25.0
    assert script.ADAPTER_TIMEOUT_S < script.ORCHESTRATOR_TIMEOUT_S
    assert script.MAX_USD == 0.0
    assert script.MAX_LATENCY_MS >= int(script.ORCHESTRATOR_TIMEOUT_S * 1000)
    assert script.LATENCY_ESTIMATE_MS <= script.MAX_LATENCY_MS


def test_prompt_and_task_domain_match_the_base_experiment() -> None:
    assert script.SYNTHETIC_PROMPT == "Explain in one sentence what a Python list is."
    assert script.TASK_TYPE is TaskType.CODE
    assert script._REQUEST.query == script.SYNTHETIC_PROMPT
    assert script._REQUEST.task_type is TaskType.CODE


def test_request_is_an_escalation_with_a_synthetic_prior() -> None:
    request = script._REQUEST

    assert isinstance(request, EscalationRequest)
    assert request.prior.text == script.PRIOR_ANSWER_TEXT
    assert request.prior.stage.value == "initial"
    assert request.reason == script.ESCALATION_REASON
    # The prior is explicitly synthetic: its model reference is not a real model.
    assert request.prior.model.name == "synthetic-prior"


def test_escalation_reason_is_not_model_facing() -> None:
    rendered = render_escalation(script._REQUEST)

    assert "Task type: code" in rendered.text
    assert script.SYNTHETIC_PROMPT in rendered.text
    assert script.PRIOR_ANSWER_TEXT in rendered.text
    assert script.ESCALATION_REASON not in rendered.text
    assert script.ESCALATION_REASON not in rendered.system_instruction


def test_pricing_is_free_tier_zero_with_dated_source() -> None:
    pricing = script.build_pricing()

    assert pricing.model_id == script.STRONG_MODEL_ID
    assert pricing.free_tier is True
    assert pricing.input_usd_per_million == 0.0
    assert pricing.output_usd_per_million == 0.0
    assert pricing.cost_usd(1_000_000, 1_000_000) == 0.0
    assert date.fromisoformat(pricing.as_of) <= date.fromisoformat(pricing.verified_at)
    assert "assumption" in pricing.source.lower()


def test_pricing_matches_the_base_experiment_metadata() -> None:
    base_script = _load_base_script()

    assert script.PRICING_AS_OF == base_script.PRICING_AS_OF
    assert script.PRICING_VERIFIED_AT == base_script.PRICING_VERIFIED_AT
    assert script.MAX_USD == base_script.MAX_USD
    assert script.MAX_LATENCY_MS == base_script.MAX_LATENCY_MS
    assert script.ORCHESTRATOR_TIMEOUT_S == base_script.ORCHESTRATOR_TIMEOUT_S
    assert script.SYNTHETIC_PROMPT == base_script.SYNTHETIC_PROMPT
    assert script.TASK_TYPE is base_script.TASK_TYPE


def _load_base_script() -> Any:
    spec = importlib.util.spec_from_file_location("gemini_base_smoke_test", BASE_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_default_env_file_points_at_the_repository_root() -> None:
    assert script.DEFAULT_ENV_FILE == ROOT / ".env"
    assert script.DEFAULT_ENV_FILE.name == ".env"


def test_unused_initial_and_repair_stubs_fail_loudly() -> None:
    initial_stub = script._UnusedActionProvider("initial")
    repair_stub = script._UnusedActionProvider("repair")

    with pytest.raises(RuntimeError):
        asyncio.run(initial_stub.generate(object()))
    with pytest.raises(RuntimeError):
        asyncio.run(repair_stub.repair(object()))
    with pytest.raises(RuntimeError):
        asyncio.run(initial_stub.escalate(object()))


# ---------------------------------------------------------------------------
# .env loading
# ---------------------------------------------------------------------------


def test_env_file_loader_parses_values_without_exposing_them(tmp_path: Path) -> None:
    path = write_env_file(tmp_path)

    values = script.read_env_file(path)

    assert values[script.ENV_KEY] == SENTINEL_KEY
    assert values["UNRELATED"] == "value"


def test_env_file_loader_ignores_missing_file(tmp_path: Path) -> None:
    assert script.read_env_file(tmp_path / "absent.env") == {}


def test_env_file_wins_over_process_environment(tmp_path: Path) -> None:
    path = write_env_file(tmp_path, key=SENTINEL_KEY)

    key, source = script.resolve_api_key(
        env_file=path,
        environ={script.ENV_KEY: "process-environment-key"},
    )

    assert key == SENTINEL_KEY
    assert source == ".env file"


def test_process_environment_is_a_fallback(tmp_path: Path) -> None:
    path = write_env_file(tmp_path, key=None)

    key, source = script.resolve_api_key(
        env_file=path,
        environ={script.ENV_KEY: "process-environment-key"},
    )

    assert key == "process-environment-key"
    assert source == "process environment"


# ---------------------------------------------------------------------------
# Safe output and single-call behavior
# ---------------------------------------------------------------------------


def test_successful_run_prints_only_safe_diagnostics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeClient(response=make_response())
    env_file = write_env_file(tmp_path)

    exit_code = asyncio.run(script.main(client=fake, env_file=env_file, environ={}))
    out = capsys.readouterr().out

    assert exit_code == 0
    assert len(fake.models.calls) == 1

    call = fake.models.calls[0]
    assert call["model"] == "gemini-3.6-flash"
    assert script.SYNTHETIC_PROMPT in call["contents"]
    assert script.PRIOR_ANSWER_TEXT in call["contents"]
    assert script.ESCALATION_REASON not in call["contents"]
    assert call["config"]["candidate_count"] == 1

    assert "execution status    : success" in out
    assert "configured model ID : gemini-3.6-flash" in out
    assert "model reference (configured) : gemini-3.6-flash" in out
    assert "returned model ID" not in out
    assert f"finish reason       : {FinishReason.STOP.value}" in out
    assert "tokens in/out       : 13 / 9" in out
    assert "latency             : " in out
    assert "cost                : $0.000000" in out
    assert "failure kind" not in out

    assert BASE_MODEL_ID not in out
    assert SENTINEL_ANSWER not in out
    assert SENTINEL_KEY not in out
    assert SENTINEL_ERROR not in out


def test_failed_run_prints_sanitized_kind_and_transport_diagnostics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeClient(
        error=FakeSdkError(code=503, status="UNAVAILABLE", message=SENTINEL_ERROR)
    )
    env_file = write_env_file(tmp_path)

    exit_code = asyncio.run(script.main(client=fake, env_file=env_file, environ={}))
    out = capsys.readouterr().out

    assert exit_code == 1
    assert len(fake.models.calls) == 1
    assert "execution status    : provider_failure" in out
    assert "model reference (configured) : gemini-3.6-flash" in out
    assert "returned model ID" not in out
    assert f"failure kind        : {ProviderFailureKind.UNAVAILABLE.value}" in out
    assert "provider HTTP status: 503" in out
    assert "provider status     : UNAVAILABLE" in out
    assert SENTINEL_ERROR not in out
    assert SENTINEL_ANSWER not in out
    assert SENTINEL_KEY not in out


def test_connection_failure_prints_unavailable_diagnostics(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeClient(error=ConnectionError(SENTINEL_ERROR))
    env_file = write_env_file(tmp_path)

    exit_code = asyncio.run(script.main(client=fake, env_file=env_file, environ={}))
    out = capsys.readouterr().out

    assert exit_code == 1
    assert f"failure kind        : {ProviderFailureKind.UNAVAILABLE.value}" in out
    assert "provider HTTP status: unavailable" in out
    assert "provider status     : unavailable" in out
    assert SENTINEL_ERROR not in out
    assert SENTINEL_KEY not in out


def test_missing_key_fails_before_any_provider_call(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake = FakeClient(response=make_response())
    env_file = write_env_file(tmp_path, key=None)

    exit_code = asyncio.run(script.main(client=fake, env_file=env_file, environ={}))
    out = capsys.readouterr().out

    assert exit_code == 1
    assert fake.models.calls == []
    assert "GEMINI_API_KEY is not set" in out
    assert SENTINEL_KEY not in out
    assert SENTINEL_ANSWER not in out


def test_importing_the_script_has_no_side_effects() -> None:
    code = f"""
import importlib.util, inspect, json, sys

spec = importlib.util.spec_from_file_location("strong_smoke_probe", {str(SCRIPT_PATH)!r})
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
print(json.dumps({{
    "has_main": hasattr(module, "main"),
    "main_is_async": inspect.iscoroutinefunction(module.main),
    "sdk_loaded": sorted(
        name for name in sys.modules
        if name in {{"google.genai", "google.generativeai"}}
        or name.startswith("google.genai.")
        or name.startswith("google.generativeai.")
    ),
}}))
"""
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    process = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )

    assert process.returncode == 0, process.stderr
    stdout_lines = [line for line in process.stdout.splitlines() if line.strip() != ""]
    assert len(stdout_lines) == 1, "importing the script must not print anything"
    payload = json.loads(stdout_lines[0])
    assert payload["has_main"] is True
    assert payload["main_is_async"] is True
    assert payload["sdk_loaded"] == []
