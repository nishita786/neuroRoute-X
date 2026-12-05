"""Unit tests for the Phase 2.2a Gemini provider adapter.

No Gemini SDK call, network request, API key lookup or paid call is performed.
Every test injects a fake client with synthetic response objects.
"""

from __future__ import annotations

import asyncio
import inspect
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import (
    AnswerStage,
    FinishReason,
    ModelTier,
    ProviderFailureKind,
    TaskType,
)
from neuroroute.domain.models import Answer, Budget, CostEstimate, ModelRef
from neuroroute.errors import ProviderError, ValidationError
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.execution.results import ExecutionFailureCode, ExecutionStatus
from neuroroute.providers.base import (
    Completion,
    EscalationProvider,
    EscalationRequest,
    InitialAnswerProvider,
    InitialAnswerRequest,
    RepairProvider,
    RepairRequest,
)
from neuroroute.providers.gemini import (
    DEFAULT_GEMINI_TIMEOUT_S,
    GeminiEscalationProvider,
    GeminiInitialProvider,
    GeminiPricing,
    GeminiRepairProvider,
    _GeminiCaller,
    api_key_from_env,
)

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

BASE_MODEL = ModelRef(name="gemini-3.1-flash-lite", tier=ModelTier.BASE)
STRONG_MODEL = ModelRef(name="gemini-3.6-flash", tier=ModelTier.STRONG)
SENTINEL_KEY = "sentinel-api-key-never-log"
RAW_ERROR_TEXT = "raw-sdk-error-text-never-log"
_DEFAULT = object()


def run(coro: Any) -> Any:
    return asyncio.run(coro)


def make_usage(
    *,
    prompt: int | None = 10,
    candidates: int | None = 5,
    thoughts: int | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        prompt_token_count=prompt,
        candidates_token_count=candidates,
        thoughts_token_count=thoughts,
    )


def make_response(
    *,
    text: object = "answer",
    finish_reason: object = "STOP",
    usage_metadata: object = _DEFAULT,
    candidates: list[Any] | None = None,
    prompt_feedback: object = None,
) -> SimpleNamespace:
    if usage_metadata is _DEFAULT:
        usage_metadata = make_usage()
    if candidates is None:
        candidates = [SimpleNamespace(finish_reason=finish_reason)]
    return SimpleNamespace(
        text=text,
        candidates=candidates,
        usage_metadata=usage_metadata,
        prompt_feedback=prompt_feedback,
    )


class FakeSdkError(Exception):
    """Synthetic SDK error with the attributes the adapter inspects."""

    def __init__(
        self,
        *,
        code: int | None = None,
        status: str | None = None,
        message: str = RAW_ERROR_TEXT,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.status = status


class FakeGeminiModels:
    def __init__(
        self,
        *,
        response: object = None,
        error: BaseException | None = None,
        delay: float = 0.0,
    ) -> None:
        self.response = response
        self.error = error
        self.delay = delay
        self.calls: list[dict[str, Any]] = []

    async def generate_content(
        self,
        *,
        model: str,
        contents: str,
        config: dict[str, Any],
    ) -> Any:
        self.calls.append({"model": model, "contents": contents, "config": config})
        if self.delay:
            await asyncio.sleep(self.delay)
        if self.error is not None:
            raise self.error
        response = self.response
        if callable(response):
            response = response()
        return response


class FakeGeminiClient:
    def __init__(self, **kwargs: Any) -> None:
        self.models = FakeGeminiModels(**kwargs)
        self.aio = SimpleNamespace(models=self.models)


def clock_sequence(*values: int) -> Any:
    iterator = iter(values)
    last = values[-1] if values else 0

    def clock() -> int:
        nonlocal last
        try:
            last = next(iterator)
        except StopIteration:
            pass
        return last

    return clock


def pricing_values(**overrides: object) -> dict[str, object]:
    values: dict[str, object] = {
        "model_id": BASE_MODEL.name,
        "free_tier": True,
        "input_usd_per_million": 0.0,
        "output_usd_per_million": 0.0,
        "as_of": "2026-12-02",
        "source": "synthetic unit-test fixture; no provider call",
        "verified_at": "2026-12-02",
    }
    values.update(overrides)
    return values


def free_pricing(model: ModelRef = BASE_MODEL) -> GeminiPricing:
    return GeminiPricing(**pricing_values(model_id=model.name))  # type: ignore[arg-type]


def paid_pricing(model: ModelRef = BASE_MODEL) -> GeminiPricing:
    return GeminiPricing(
        **pricing_values(  # type: ignore[arg-type]
            model_id=model.name,
            free_tier=False,
            input_usd_per_million=1.0,
            output_usd_per_million=2.0,
        )
    )


def make_caller(
    *,
    model: ModelRef = BASE_MODEL,
    pricing: GeminiPricing | None = None,
    client: Any | None = None,
    clock: Any | None = None,
    free_tier_only: bool = True,
    request_timeout_s: float = 5.0,
    api_key: str | None = None,
    **kwargs: Any,
) -> _GeminiCaller:
    if client is None:
        client = FakeGeminiClient(response=make_response())
    return _GeminiCaller(
        model=model,
        pricing=free_pricing(model) if pricing is None else pricing,
        api_key=api_key,
        client=client,
        clock_ns=clock or clock_sequence(1_000_000_000, 1_012_000_000),
        free_tier_only=free_tier_only,
        request_timeout_s=request_timeout_s,
        **kwargs,
    )


def prior_answer(text: str = "prior answer text") -> Answer:
    return Answer(text=text, model=BASE_MODEL, stage=AnswerStage.INITIAL)


def initial_request(query: str = "2 + 2") -> InitialAnswerRequest:
    return InitialAnswerRequest(query=query, task_type=TaskType.MATH)


def repair_request(critique: str = "the sum should be 4") -> RepairRequest:
    return RepairRequest(
        query="2 + 2",
        task_type=TaskType.MATH,
        prior=prior_answer(),
        critique=critique,
    )


def escalation_request(reason: str = "internal reason sentinel") -> EscalationRequest:
    return EscalationRequest(
        query="2 + 2",
        task_type=TaskType.MATH,
        prior=prior_answer(),
        reason=reason,
    )


def state(*, usd: float = 0.0, ms: int = 1_000) -> BudgetState:
    return BudgetState(budget=Budget(max_usd=usd, max_ms=ms))


def estimate(*, usd: float = 0.0, ms: int = 100) -> CostEstimate:
    return CostEstimate(usd=usd, latency_ms=ms)


def build_orchestrator(
    *,
    initial_client: FakeGeminiClient,
    repair_client: FakeGeminiClient | None = None,
    escalation_client: FakeGeminiClient | None = None,
    timeout_s: float = 5.0,
) -> ExecutionOrchestrator:
    return ExecutionOrchestrator(
        initial=GeminiInitialProvider(make_caller(client=initial_client)),
        repair=GeminiRepairProvider(
            make_caller(client=repair_client or FakeGeminiClient(response=make_response()))
        ),
        escalation=GeminiEscalationProvider(
            make_caller(
                model=STRONG_MODEL,
                client=escalation_client or FakeGeminiClient(response=make_response()),
            )
        ),
        timeout_s=timeout_s,
    )


# ---------------------------------------------------------------------------
# Protocol and coroutine conformance
# ---------------------------------------------------------------------------


def test_gemini_providers_satisfy_existing_protocols() -> None:
    base_caller = make_caller()
    strong_caller = make_caller(model=STRONG_MODEL)

    assert isinstance(GeminiInitialProvider(base_caller), InitialAnswerProvider)
    assert isinstance(GeminiRepairProvider(base_caller), RepairProvider)
    assert isinstance(GeminiEscalationProvider(strong_caller), EscalationProvider)


def test_public_protocol_methods_are_coroutine_functions() -> None:
    assert inspect.iscoroutinefunction(GeminiInitialProvider(make_caller()).generate)
    assert inspect.iscoroutinefunction(GeminiRepairProvider(make_caller()).repair)
    assert inspect.iscoroutinefunction(
        GeminiEscalationProvider(make_caller(model=STRONG_MODEL)).escalate
    )


# ---------------------------------------------------------------------------
# Pricing and constructor validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "overrides",
    [
        {"input_usd_per_million": 0.01},
        {"output_usd_per_million": 0.01},
    ],
)
def test_free_tier_pricing_requires_exact_zero_prices(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        GeminiPricing(**pricing_values(**overrides))  # type: ignore[arg-type]


@pytest.mark.parametrize(
    "overrides",
    [
        {"model_id": ""},
        {"source": " "},
        {"as_of": ""},
        {"as_of": "not-a-date"},
        {"verified_at": ""},
        {"verified_at": "2026-13-40"},
        {"free_tier": "yes"},
        {"input_usd_per_million": -0.01},
        {"output_usd_per_million": float("nan")},
    ],
)
def test_pricing_rejects_invalid_metadata(overrides: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        GeminiPricing(**pricing_values(**overrides))  # type: ignore[arg-type]


def test_paid_pricing_cost_math() -> None:
    pricing = paid_pricing()

    assert pricing.cost_usd(1_000_000, 500_000) == pytest.approx(2.0)
    assert pricing.cost_usd(0, 0) == 0.0


@pytest.mark.parametrize(
    "tokens_in, tokens_out",
    [(-1, 0), (0, -1), (True, 0), (0, False)],
)
def test_pricing_rejects_invalid_token_values(tokens_in: object, tokens_out: object) -> None:
    with pytest.raises(ValidationError):
        paid_pricing().cost_usd(tokens_in, tokens_out)  # type: ignore[arg-type]


def test_caller_rejects_model_pricing_mismatch() -> None:
    with pytest.raises(ValidationError):
        _GeminiCaller(
            model=BASE_MODEL,
            pricing=free_pricing(STRONG_MODEL),
            client=FakeGeminiClient(response=make_response()),
        )


def test_caller_rejects_paid_pricing_when_free_tier_only() -> None:
    with pytest.raises(ValidationError):
        _GeminiCaller(
            model=BASE_MODEL,
            pricing=paid_pricing(),
            client=FakeGeminiClient(response=make_response()),
            free_tier_only=True,
        )


def test_caller_requires_explicit_key_without_injected_client() -> None:
    with pytest.raises(ValidationError):
        _GeminiCaller(
            model=BASE_MODEL,
            pricing=free_pricing(),
            api_key="",
            client=None,
        )


def test_caller_rejects_invalid_client() -> None:
    with pytest.raises(ValidationError):
        _GeminiCaller(
            model=BASE_MODEL,
            pricing=free_pricing(),
            client=object(),
        )


@pytest.mark.parametrize(
    "kwargs",
    [
        {"request_timeout_s": 0},
        {"request_timeout_s": -1},
        {"request_timeout_s": float("inf")},
        {"request_timeout_s": float("nan")},
        {"temperature": -0.1},
        {"max_output_tokens": 0},
        {"seed": -1},
        {"clock_ns": "not callable"},
    ],
)
def test_caller_rejects_invalid_settings(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _GeminiCaller(
            model=BASE_MODEL,
            pricing=free_pricing(),
            client=FakeGeminiClient(response=make_response()),
            **kwargs,  # type: ignore[arg-type]
        )


def test_role_providers_enforce_model_tiers() -> None:
    strong_caller = make_caller(model=STRONG_MODEL)
    base_caller = make_caller()

    with pytest.raises(ValidationError):
        GeminiInitialProvider(strong_caller)
    with pytest.raises(ValidationError):
        GeminiRepairProvider(strong_caller)
    with pytest.raises(ValidationError):
        GeminiEscalationProvider(base_caller)


def test_api_key_from_env_reads_name_without_exposing_value() -> None:
    assert api_key_from_env({"GEMINI_API_KEY": "test-key"}) == "test-key"
    with pytest.raises(ValidationError):
        api_key_from_env({})
    with pytest.raises(ValidationError):
        api_key_from_env({"GEMINI_API_KEY": "   "})


# ---------------------------------------------------------------------------
# Prompt and request mapping
# ---------------------------------------------------------------------------


def test_initial_prompt_and_config_are_sent() -> None:
    fake = FakeGeminiClient(response=make_response(text="4"))
    provider = GeminiInitialProvider(make_caller(client=fake))

    run(provider.generate(initial_request(query="2 + 2")))

    call = fake.models.calls[0]
    assert call["model"] == BASE_MODEL.name
    assert "2 + 2" in call["contents"]
    assert "<query>" in call["contents"]
    assert call["config"]["candidate_count"] == 1
    assert call["config"]["temperature"] == 0.0
    assert call["config"]["max_output_tokens"] == 1024
    assert call["config"]["seed"] == 0
    assert "untrusted data" in call["config"]["system_instruction"]


def test_repair_prompt_includes_prior_and_critique() -> None:
    fake = FakeGeminiClient(response=make_response(text="4"))
    provider = GeminiRepairProvider(make_caller(client=fake))

    run(provider.repair(repair_request(critique="the sum should be 4")))

    call = fake.models.calls[0]
    assert "prior answer text" in call["contents"]
    assert "the sum should be 4" in call["contents"]
    assert "<critique>" in call["contents"]


def test_escalation_prompt_excludes_internal_reason() -> None:
    sentinel = "INTERNAL_REASON_SENTINEL_DO_NOT_PROMPT"
    fake = FakeGeminiClient(response=make_response(text="4"))
    provider = GeminiEscalationProvider(make_caller(model=STRONG_MODEL, client=fake))

    run(provider.escalate(escalation_request(reason=sentinel)))

    call = fake.models.calls[0]
    assert "prior answer text" in call["contents"]
    assert sentinel not in call["contents"]
    assert sentinel not in call["config"]["system_instruction"]


@pytest.mark.parametrize(
    "provider_factory, payload, method_name",
    [
        (
            lambda base, strong: GeminiInitialProvider(base),
            object(),
            "generate",
        ),
        (
            lambda base, strong: GeminiRepairProvider(base),
            object(),
            "repair",
        ),
        (
            lambda base, strong: GeminiEscalationProvider(strong),
            object(),
            "escalate",
        ),
    ],
)
def test_role_providers_reject_wrong_request_types(
    provider_factory: object,
    payload: object,
    method_name: str,
) -> None:
    base_caller = make_caller(model=BASE_MODEL)
    strong_caller = make_caller(model=STRONG_MODEL)
    provider = provider_factory(base_caller, strong_caller)  # type: ignore[operator]
    with pytest.raises(ValidationError):
        run(getattr(provider, method_name)(payload))


# ---------------------------------------------------------------------------
# Response mapping
# ---------------------------------------------------------------------------


def test_stop_response_maps_to_completion() -> None:
    fake = FakeGeminiClient(
        response=make_response(
            text="4",
            finish_reason="STOP",
            usage_metadata=make_usage(prompt=10, candidates=5, thoughts=3),
        )
    )
    provider = GeminiInitialProvider(
        make_caller(
            client=fake,
            clock=clock_sequence(1_000_000_000, 1_012_000_000),
        )
    )

    completion = run(provider.generate(initial_request()))

    assert completion == Completion(
        text="4",
        model=BASE_MODEL,
        stage=AnswerStage.INITIAL,
        tokens_in=10,
        tokens_out=8,
        latency_ms=12,
        cost_usd=0.0,
        finish_reason=FinishReason.STOP,
    )
    assert completion.finish_reason is FinishReason.STOP


def test_max_tokens_response_maps_to_length() -> None:
    fake = FakeGeminiClient(response=make_response(text="partial", finish_reason="MAX_TOKENS"))
    provider = GeminiInitialProvider(make_caller(client=fake))

    completion = run(provider.generate(initial_request()))

    assert completion.finish_reason is FinishReason.LENGTH
    assert completion.text == "partial"


def test_empty_text_is_preserved_for_orchestrator_classification() -> None:
    fake = FakeGeminiClient(response=make_response(text=""))
    provider = GeminiInitialProvider(make_caller(client=fake))

    completion = run(provider.generate(initial_request()))

    assert completion.text == ""
    assert completion.finish_reason is FinishReason.STOP


@pytest.mark.parametrize(
    "finish_reason",
    [
        "SAFETY",
        "BLOCKLIST",
        "PROHIBITED_CONTENT",
        "SPII",
        "RECITATION",
        "OTHER",
        "FINISH_REASON_UNSPECIFIED",
    ],
)
def test_blocked_or_unusable_finish_reason_raises_invalid_output(
    finish_reason: str,
) -> None:
    fake = FakeGeminiClient(response=make_response(finish_reason=finish_reason))
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    assert caught.value.kind is ProviderFailureKind.INVALID_OUTPUT
    assert caught.value.cost_usd == 0.0


def test_prompt_feedback_block_raises_invalid_output() -> None:
    fake = FakeGeminiClient(
        response=make_response(
            candidates=[],
            prompt_feedback=SimpleNamespace(block_reason="SAFETY"),
        )
    )
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    assert caught.value.kind is ProviderFailureKind.INVALID_OUTPUT


def test_missing_candidates_raises_invalid_output() -> None:
    fake = FakeGeminiClient(response=make_response(candidates=[]))
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    assert caught.value.kind is ProviderFailureKind.INVALID_OUTPUT
    assert "no candidates" in str(caught.value)


def test_missing_finish_reason_raises_invalid_output() -> None:
    fake = FakeGeminiClient(
        response=make_response(candidates=[SimpleNamespace(finish_reason=None)])
    )
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    assert caught.value.kind is ProviderFailureKind.INVALID_OUTPUT


@pytest.mark.parametrize(
    "response",
    [
        None,
        object(),
        make_response(text=123),
        make_response(candidates="not-a-list"),
    ],
)
def test_malformed_response_objects_raise_invalid_output(response: object) -> None:
    fake = FakeGeminiClient(response=response)
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    assert caught.value.kind is ProviderFailureKind.INVALID_OUTPUT


@pytest.mark.parametrize(
    "usage_metadata",
    [
        None,
        make_usage(prompt=None),
        make_usage(candidates=None),
        make_usage(thoughts=-1),
    ],
)
def test_missing_or_invalid_usage_metadata_raises_invalid_output(
    usage_metadata: object,
) -> None:
    fake = FakeGeminiClient(response=make_response(usage_metadata=usage_metadata))
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    assert caught.value.kind is ProviderFailureKind.INVALID_OUTPUT


def test_thinking_tokens_are_added_without_double_counting() -> None:
    fake = FakeGeminiClient(
        response=make_response(
            usage_metadata=make_usage(prompt=10, candidates=5, thoughts=3),
        )
    )
    provider = GeminiInitialProvider(make_caller(client=fake))

    completion = run(provider.generate(initial_request()))

    assert completion.tokens_in == 10
    assert completion.tokens_out == 8


def test_paid_cost_mapping_uses_explicit_pricing() -> None:
    fake = FakeGeminiClient(
        response=make_response(
            usage_metadata=make_usage(
                prompt=1_000_000,
                candidates=500_000,
                thoughts=0,
            )
        )
    )
    caller = make_caller(
        client=fake,
        pricing=paid_pricing(),
        free_tier_only=False,
    )
    provider = GeminiInitialProvider(caller)

    completion = run(provider.generate(initial_request()))

    assert completion.cost_usd == pytest.approx(2.0)


def test_latency_never_goes_negative_if_clock_moves_backwards() -> None:
    fake = FakeGeminiClient(response=make_response())
    provider = GeminiInitialProvider(
        make_caller(
            client=fake,
            clock=clock_sequence(2_000_000_000, 1_000_000_000),
        )
    )

    completion = run(provider.generate(initial_request()))

    assert completion.latency_ms == 0


# ---------------------------------------------------------------------------
# Error mapping and secret handling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "code, expected_kind",
    [
        (400, ProviderFailureKind.INVALID_OUTPUT),
        (401, ProviderFailureKind.AUTH),
        (403, ProviderFailureKind.AUTH),
        (404, ProviderFailureKind.UNAVAILABLE),
        (408, ProviderFailureKind.TIMEOUT),
        (418, ProviderFailureKind.INTERNAL),
        (429, ProviderFailureKind.RATE_LIMIT),
        (500, ProviderFailureKind.UNAVAILABLE),
        (502, ProviderFailureKind.UNAVAILABLE),
        (503, ProviderFailureKind.UNAVAILABLE),
        (504, ProviderFailureKind.UNAVAILABLE),
        (501, ProviderFailureKind.INTERNAL),
    ],
)
def test_http_status_error_mapping(code: int, expected_kind: ProviderFailureKind) -> None:
    fake = FakeGeminiClient(error=FakeSdkError(code=code, status="ERROR"))
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    error = caught.value
    assert error.kind is expected_kind
    assert error.provider == "gemini"
    assert error.model == BASE_MODEL.name
    assert error.elapsed_ms == 12
    assert RAW_ERROR_TEXT not in str(error)


@pytest.mark.parametrize(
    "status, expected_kind",
    [
        ("UNAUTHENTICATED", ProviderFailureKind.AUTH),
        ("PERMISSION_DENIED", ProviderFailureKind.AUTH),
        ("RESOURCE_EXHAUSTED", ProviderFailureKind.RATE_LIMIT),
        ("DEADLINE_EXCEEDED", ProviderFailureKind.TIMEOUT),
        ("UNAVAILABLE", ProviderFailureKind.UNAVAILABLE),
        ("INVALID_ARGUMENT", ProviderFailureKind.INVALID_OUTPUT),
        ("FAILED_PRECONDITION", ProviderFailureKind.INVALID_OUTPUT),
        ("NOT_FOUND", ProviderFailureKind.UNAVAILABLE),
        ("INTERNAL", ProviderFailureKind.INTERNAL),
    ],
)
def test_status_name_error_mapping(status: str, expected_kind: ProviderFailureKind) -> None:
    fake = FakeGeminiClient(error=FakeSdkError(status=status))
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    assert caught.value.kind is expected_kind


def test_timeout_and_network_errors_map_to_expected_kinds() -> None:
    timeout_fake = FakeGeminiClient(error=TimeoutError("raw timeout"))
    timeout_provider = GeminiInitialProvider(make_caller(client=timeout_fake))
    with pytest.raises(ProviderError) as timeout_caught:
        run(timeout_provider.generate(initial_request()))
    assert timeout_caught.value.kind is ProviderFailureKind.TIMEOUT

    network_fake = FakeGeminiClient(error=ConnectionError("raw network"))
    network_provider = GeminiInitialProvider(make_caller(client=network_fake))
    with pytest.raises(ProviderError) as network_caught:
        run(network_provider.generate(initial_request()))
    assert network_caught.value.kind is ProviderFailureKind.UNAVAILABLE


def test_unknown_error_maps_to_internal_without_raw_text() -> None:
    fake = FakeGeminiClient(error=RuntimeError(RAW_ERROR_TEXT))
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    assert caught.value.kind is ProviderFailureKind.INTERNAL
    assert RAW_ERROR_TEXT not in str(caught.value)


@pytest.mark.parametrize(
    "code, status, expected_kind",
    [
        (503, "UNAVAILABLE", ProviderFailureKind.UNAVAILABLE),
        (404, "NOT_FOUND", ProviderFailureKind.UNAVAILABLE),
        (429, "RESOURCE_EXHAUSTED", ProviderFailureKind.RATE_LIMIT),
        (401, "UNAUTHENTICATED", ProviderFailureKind.AUTH),
        (403, "PERMISSION_DENIED", ProviderFailureKind.AUTH),
    ],
)
def test_transport_diagnostics_are_exposed_without_raw_text(
    code: int,
    status: str,
    expected_kind: ProviderFailureKind,
) -> None:
    fake = FakeGeminiClient(error=FakeSdkError(code=code, status=status))
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    error = caught.value
    assert error.kind is expected_kind
    assert error.http_status == code
    assert error.status_name == status
    assert RAW_ERROR_TEXT not in str(error)
    assert RAW_ERROR_TEXT not in repr(error)


def test_connection_failure_has_no_transport_diagnostics() -> None:
    fake = FakeGeminiClient(error=ConnectionError(RAW_ERROR_TEXT))
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    error = caught.value
    assert error.kind is ProviderFailureKind.UNAVAILABLE
    assert error.http_status is None
    assert error.status_name is None
    assert RAW_ERROR_TEXT not in str(error)


def test_unsafe_status_text_is_dropped_from_diagnostics() -> None:
    unsafe_status = "UNAVAILABLE with secret-looking detail"
    fake = FakeGeminiClient(error=FakeSdkError(code=503, status=unsafe_status))
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    error = caught.value
    assert error.kind is ProviderFailureKind.UNAVAILABLE
    assert error.http_status == 503
    assert error.status_name is None
    assert unsafe_status not in str(error)


def test_free_tier_known_failure_reports_zero_cost() -> None:
    fake = FakeGeminiClient(error=FakeSdkError(code=401, status="UNAUTHENTICATED"))
    provider = GeminiInitialProvider(make_caller(client=fake))

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    assert caught.value.cost_usd == 0.0


def test_paid_failure_cost_is_unmeasured() -> None:
    fake = FakeGeminiClient(error=FakeSdkError(code=503, status="UNAVAILABLE"))
    caller = make_caller(
        client=fake,
        pricing=paid_pricing(),
        free_tier_only=False,
    )
    provider = GeminiInitialProvider(caller)

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    assert caught.value.kind is ProviderFailureKind.UNAVAILABLE
    assert caught.value.cost_usd is None


def test_secret_key_is_never_included_in_errors() -> None:
    fake = FakeGeminiClient(
        error=FakeSdkError(
            code=401,
            status="UNAUTHENTICATED",
            message=f"authorization failed for {SENTINEL_KEY}",
        )
    )
    caller = make_caller(client=fake, api_key=SENTINEL_KEY)
    provider = GeminiInitialProvider(caller)

    with pytest.raises(ProviderError) as caught:
        run(provider.generate(initial_request()))

    error = caught.value
    assert SENTINEL_KEY not in str(error)
    assert SENTINEL_KEY not in repr(error)
    assert SENTINEL_KEY not in " ".join(str(argument) for argument in error.args)


def test_cancellation_is_reraised() -> None:
    fake = FakeGeminiClient(response=make_response(), delay=10.0)
    provider = GeminiInitialProvider(make_caller(client=fake))

    async def scenario() -> None:
        task = asyncio.create_task(provider.generate(initial_request()))
        await asyncio.sleep(0)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(scenario())


# ---------------------------------------------------------------------------
# SDK boundary
# ---------------------------------------------------------------------------


def test_default_client_passes_key_explicitly_and_disables_sdk_retries(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import types

    captured: dict[str, Any] = {}

    class FakeSdkClient:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)
            self.aio = SimpleNamespace(models=SimpleNamespace(generate_content=lambda **_: None))

    fake_genai = types.ModuleType("google.genai")
    fake_genai.Client = FakeSdkClient  # type: ignore[attr-defined]
    fake_google = types.ModuleType("google")
    fake_google.genai = fake_genai  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "google", fake_google)
    monkeypatch.setitem(sys.modules, "google.genai", fake_genai)

    caller = _GeminiCaller(
        model=BASE_MODEL,
        pricing=free_pricing(),
        api_key=SENTINEL_KEY,
        request_timeout_s=5.0,
    )

    assert captured["vertexai"] is False
    assert captured["api_key"] == SENTINEL_KEY
    assert captured["http_options"]["timeout"] == 5_000
    assert captured["http_options"]["retry_options"]["attempts"] == 1
    assert SENTINEL_KEY not in repr(caller)


def test_missing_sdk_raises_actionable_import_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import builtins

    real_import = builtins.__import__

    def blocked_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "google" or name.startswith("google."):
            raise ImportError("blocked for test")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked_import)

    with pytest.raises(ImportError) as caught:
        _GeminiCaller(
            model=BASE_MODEL,
            pricing=free_pricing(),
            api_key=SENTINEL_KEY,
        )

    assert "google-genai" in str(caught.value)
    assert SENTINEL_KEY not in str(caught.value)


# ---------------------------------------------------------------------------
# Orchestrator integration
# ---------------------------------------------------------------------------


def test_orchestrator_success_settles_free_tier_cost() -> None:
    fake = FakeGeminiClient(
        response=make_response(
            text="4",
            usage_metadata=make_usage(prompt=10, candidates=5, thoughts=0),
        )
    )
    orchestrator = build_orchestrator(initial_client=fake)

    result = run(
        orchestrator.generate_initial(
            initial_request(),
            state=state(usd=0.0, ms=1_000),
            estimate=estimate(usd=0.0, ms=100),
        )
    )

    assert result.ok
    assert result.status is ExecutionStatus.SUCCESS
    assert result.completion is not None
    assert result.completion.text == "4"
    assert result.actual == CostEstimate(usd=0.0, latency_ms=12)
    assert result.budget.spent_usd == 0.0
    assert result.budget.spent_ms == 12
    assert result.budget.open_reservation_ids == ()
    assert not result.reservation_is_open


def test_orchestrator_budget_rejection_never_calls_provider() -> None:
    fake = FakeGeminiClient(response=make_response())
    orchestrator = build_orchestrator(initial_client=fake)

    result = run(
        orchestrator.generate_initial(
            initial_request(),
            state=state(usd=0.0, ms=5),
            estimate=estimate(usd=0.0, ms=100),
        )
    )

    assert fake.models.calls == []
    assert result.status is ExecutionStatus.BUDGET_REJECTED
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.BUDGET_REJECTED


def test_orchestrator_maps_rate_limit_failure_and_settles_zero_cost() -> None:
    fake = FakeGeminiClient(error=FakeSdkError(code=429, status="RESOURCE_EXHAUSTED"))
    orchestrator = build_orchestrator(initial_client=fake)

    result = run(
        orchestrator.generate_initial(
            initial_request(),
            state=state(usd=0.0, ms=1_000),
            estimate=estimate(usd=0.0, ms=100),
        )
    )

    assert result.status is ExecutionStatus.PROVIDER_FAILURE
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.PROVIDER_RATE_LIMIT
    assert result.failure.retryable is True
    assert result.actual == CostEstimate(usd=0.0, latency_ms=12)
    assert not result.reservation_is_open


def test_orchestrator_overspend_from_latency_is_surfaced() -> None:
    fake = FakeGeminiClient(response=make_response(text="4"))
    initial_caller = make_caller(
        client=fake,
        clock=clock_sequence(1_000_000_000, 1_200_000_000),
    )
    orchestrator = ExecutionOrchestrator(
        initial=GeminiInitialProvider(initial_caller),
        repair=GeminiRepairProvider(make_caller()),
        escalation=GeminiEscalationProvider(make_caller(model=STRONG_MODEL)),
        timeout_s=5.0,
    )

    result = run(
        orchestrator.generate_initial(
            initial_request(),
            state=state(usd=0.0, ms=100),
            estimate=estimate(usd=0.0, ms=100),
        )
    )

    assert result.status is ExecutionStatus.COST_OVERSPEND
    assert result.completion is not None
    assert result.actual == CostEstimate(usd=0.0, latency_ms=200)
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.ACTUAL_COST_OVERSPEND
    assert result.reservation_is_open
    assert result.budget.spent_ms == 100


def test_orchestrator_unmeasured_failure_keeps_reservation_open() -> None:
    fake = FakeGeminiClient(error=FakeSdkError(code=500, status="UNAVAILABLE"))
    caller = make_caller(
        client=fake,
        pricing=paid_pricing(),
        free_tier_only=False,
    )
    orchestrator = ExecutionOrchestrator(
        initial=GeminiInitialProvider(caller),
        repair=GeminiRepairProvider(make_caller()),
        escalation=GeminiEscalationProvider(make_caller(model=STRONG_MODEL)),
        timeout_s=5.0,
    )

    result = run(
        orchestrator.generate_initial(
            initial_request(),
            state=state(usd=0.01, ms=1_000),
            estimate=estimate(usd=0.001, ms=100),
        )
    )

    assert result.status is ExecutionStatus.PROVIDER_FAILURE
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.PROVIDER_UNAVAILABLE
    assert result.actual is None
    assert result.reservation_is_open
    assert result.budget.spent_usd == pytest.approx(0.001)


def test_orchestrator_wall_clock_timeout_leaves_reservation_open() -> None:
    fake = FakeGeminiClient(response=make_response(), delay=10.0)
    orchestrator = build_orchestrator(initial_client=fake, timeout_s=0.01)

    result = run(
        orchestrator.generate_initial(
            initial_request(),
            state=state(usd=0.0, ms=1_000),
            estimate=estimate(usd=0.0, ms=100),
        )
    )

    assert result.status is ExecutionStatus.TIMEOUT
    assert result.failure is not None
    assert result.failure.code is ExecutionFailureCode.PROVIDER_TIMEOUT
    assert result.completion is None
    assert result.actual is None
    assert result.reservation_is_open


def test_orchestrator_preserves_length_finish_reason() -> None:
    fake = FakeGeminiClient(response=make_response(text="partial", finish_reason="MAX_TOKENS"))
    orchestrator = build_orchestrator(initial_client=fake)

    result = run(
        orchestrator.generate_initial(
            initial_request(),
            state=state(usd=0.0, ms=1_000),
            estimate=estimate(usd=0.0, ms=100),
        )
    )

    assert result.ok
    assert result.completion is not None
    assert result.completion.finish_reason is FinishReason.LENGTH


# ---------------------------------------------------------------------------
# Import purity without the Gemini SDK
# ---------------------------------------------------------------------------


def _run_subprocess(code: str) -> dict[str, object]:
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
    return json.loads(process.stdout.strip().splitlines()[-1])


def test_importing_gemini_adapter_does_not_load_sdk() -> None:
    code = """
import json, sys
import neuroroute.providers.gemini
loaded = sorted(
    m for m in sys.modules
    if m in {"google.genai", "google.generativeai"}
    or m.startswith("google.genai.")
    or m.startswith("google.generativeai.")
)
print(json.dumps({"loaded": loaded}))
"""
    assert _run_subprocess(code)["loaded"] == []


def test_core_provider_modules_do_not_import_gemini_adapter() -> None:
    code = """
import json, sys
import neuroroute.providers.base
import neuroroute.providers.fake
import neuroroute.execution.orchestrator
import neuroroute.execution.results
print(json.dumps({
    "gemini_loaded": "neuroroute.providers.gemini" in sys.modules,
    "sdk_loaded": sorted(
        m for m in sys.modules
        if m in {"google.genai", "google.generativeai"}
        or m.startswith("google.genai.")
        or m.startswith("google.generativeai.")
    ),
}))
"""
    payload = _run_subprocess(code)
    assert payload["gemini_loaded"] is False
    assert payload["sdk_loaded"] == []


def test_default_timeout_is_explicit() -> None:
    assert DEFAULT_GEMINI_TIMEOUT_S == 25.0
