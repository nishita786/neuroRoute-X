"""Minimal Gemini Developer API provider adapter (Phase 2.2a).

This module is additive. It implements the existing Phase 2.1 provider
protocols without changing them. The Google SDK is imported lazily, so importing
the core project does not require ``google-genai``.

Safety boundaries:

- no live call is made by the test suite;
- the adapter only accepts pricing explicitly marked free-tier when
  ``free_tier_only`` is enabled;
- API keys are passed explicitly and are never included in errors or logs;
- provider exceptions are converted to sanitized ``ProviderError`` values;
- automatic retries and circuit breakers are deferred.
"""

from __future__ import annotations

import asyncio
import math
import os
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date
from typing import Any, TypeGuard

from neuroroute.domain.enums import (
    AnswerStage,
    FinishReason,
    ModelTier,
    ProviderFailureKind,
)
from neuroroute.domain.models import ModelRef
from neuroroute.errors import ProviderError, ValidationError
from neuroroute.providers.base import (
    Completion,
    EscalationRequest,
    InitialAnswerRequest,
    RepairRequest,
)
from neuroroute.providers.gemini_prompts import (
    RenderedPrompt,
    render_escalation,
    render_initial,
    render_repair,
)

PROVIDER_NAME = "gemini"
DEFAULT_GEMINI_TIMEOUT_S = 25.0
DEFAULT_TEMPERATURE = 0.0
DEFAULT_MAX_OUTPUT_TOKENS = 1024
DEFAULT_SEED = 0


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _text(value: str, name: str) -> None:
    _require(isinstance(value, str) and value.strip() != "", f"{name} must be non-empty")


def _finite_non_negative(value: float, name: str) -> float:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{name} must be numeric",
    )
    number = float(value)
    _require(math.isfinite(number), f"{name} must be finite")
    _require(number >= 0.0, f"{name} must be >= 0")
    return number


def _non_negative_int(value: int, name: str) -> int:
    _require(
        isinstance(value, int) and not isinstance(value, bool),
        f"{name} must be int",
    )
    _require(value >= 0, f"{name} must be >= 0")
    return value


def _is_non_negative_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool) and value >= 0


def _iso_date(value: str, name: str) -> None:
    _text(value, name)
    try:
        date.fromisoformat(value)
    except ValueError as exc:
        raise ValidationError(f"{name} must be an ISO date (YYYY-MM-DD)") from exc


def _enum_name(value: object) -> str | None:
    if value is None:
        return None
    name = getattr(value, "name", None)
    if isinstance(name, str) and name.strip() != "":
        return name.upper()
    if isinstance(value, str) and value.strip() != "":
        return value.upper()
    return None


def _is_blocked(value: object) -> bool:
    name = _enum_name(value)
    return name is not None and name not in {
        "BLOCK_REASON_UNSPECIFIED",
        "UNSPECIFIED",
        "NONE",
    }


def _kind_for_http_status(code: int) -> ProviderFailureKind:
    if code in (401, 403):
        return ProviderFailureKind.AUTH
    if code == 400:
        return ProviderFailureKind.INVALID_OUTPUT
    if code == 408:
        return ProviderFailureKind.TIMEOUT
    if code == 429:
        return ProviderFailureKind.RATE_LIMIT
    if code in (404, 500, 502, 503, 504):
        return ProviderFailureKind.UNAVAILABLE
    return ProviderFailureKind.INTERNAL


def _safe_status_name(value: object) -> str | None:
    """Return a sanitized provider status token, or ``None``.

    Only short upper-case tokens are accepted, so arbitrary SDK text can never
    reach structured diagnostics or the console.
    """

    name = _enum_name(value)
    if name is None:
        return None
    if len(name) > 64:
        return None
    if not name[0].isalpha():
        return None
    if not all(character in "ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_" for character in name):
        return None
    return name


def _kind_for_status_name(status: str) -> ProviderFailureKind:
    if status in {"UNAUTHENTICATED", "PERMISSION_DENIED"}:
        return ProviderFailureKind.AUTH
    if status == "RESOURCE_EXHAUSTED":
        return ProviderFailureKind.RATE_LIMIT
    if status == "DEADLINE_EXCEEDED":
        return ProviderFailureKind.TIMEOUT
    if status in {"UNAVAILABLE", "NOT_FOUND"}:
        return ProviderFailureKind.UNAVAILABLE
    if status in {"INVALID_ARGUMENT", "FAILED_PRECONDITION"}:
        return ProviderFailureKind.INVALID_OUTPUT
    return ProviderFailureKind.INTERNAL


@dataclass(frozen=True, slots=True)
class GeminiPricing:
    """Validated pricing metadata for one Gemini model.

    ``free_tier=True`` means the model is *configured* as free-tier eligible for
    this project. It is an application-level assertion, not a guarantee that
    Google will not bill the project. Billing must remain disabled on the
    Google project.
    """

    model_id: str
    free_tier: bool
    input_usd_per_million: float
    output_usd_per_million: float
    as_of: str
    source: str
    verified_at: str

    def __post_init__(self) -> None:
        _text(self.model_id, "pricing model_id")
        _require(isinstance(self.free_tier, bool), "free_tier must be bool")
        input_price = _finite_non_negative(
            self.input_usd_per_million,
            "input_usd_per_million",
        )
        output_price = _finite_non_negative(
            self.output_usd_per_million,
            "output_usd_per_million",
        )
        _iso_date(self.as_of, "as_of")
        _iso_date(self.verified_at, "verified_at")
        _text(self.source, "source")
        if self.free_tier:
            _require(
                input_price == 0.0 and output_price == 0.0,
                "free_tier pricing must have exactly zero input and output prices",
            )

    def cost_usd(self, tokens_in: int, tokens_out: int) -> float:
        """Return measured USD cost for the given usage.

        Free-tier pricing always returns ``0.0``. Paid pricing is supported only
        for synthetic tests; the approved Phase 2.2a configuration is
        free-tier-only.
        """

        _non_negative_int(tokens_in, "tokens_in")
        _non_negative_int(tokens_out, "tokens_out")
        if self.free_tier:
            return 0.0
        cost = (
            tokens_in * float(self.input_usd_per_million)
            + tokens_out * float(self.output_usd_per_million)
        ) / 1_000_000.0
        _require(math.isfinite(cost) and cost >= 0.0, "computed cost must be finite and >= 0")
        return cost


class _GeminiCaller:
    """Shared SDK boundary for the three role-specific providers."""

    def __init__(
        self,
        *,
        model: ModelRef,
        pricing: GeminiPricing | None = None,
        api_key: str | None = None,
        client: Any | None = None,
        request_timeout_s: float = DEFAULT_GEMINI_TIMEOUT_S,
        clock_ns: Callable[[], int] = time.perf_counter_ns,
        free_tier_only: bool = True,
        temperature: float = DEFAULT_TEMPERATURE,
        max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS,
        seed: int | None = DEFAULT_SEED,
    ) -> None:
        _require(isinstance(model, ModelRef), "model must be a ModelRef")
        _require(isinstance(pricing, GeminiPricing), "pricing must be GeminiPricing")
        assert pricing is not None  # narrows the type after validation

        _require(
            model.name == pricing.model_id,
            "pricing model_id must match the configured model name",
        )
        _require(isinstance(free_tier_only, bool), "free_tier_only must be bool")
        if free_tier_only:
            _require(
                pricing.free_tier,
                "free_tier_only requires pricing explicitly marked free_tier",
            )

        _require(
            isinstance(request_timeout_s, (int, float)) and not isinstance(request_timeout_s, bool),
            "request_timeout_s must be numeric",
        )
        timeout_s = float(request_timeout_s)
        _require(math.isfinite(timeout_s), "request_timeout_s must be finite")
        _require(timeout_s > 0.0, "request_timeout_s must be > 0")

        temperature_value = _finite_non_negative(temperature, "temperature")
        _non_negative_int(max_output_tokens, "max_output_tokens")
        _require(max_output_tokens > 0, "max_output_tokens must be > 0")
        if seed is not None:
            _non_negative_int(seed, "seed")

        _require(callable(clock_ns), "clock_ns must be callable")

        if client is None:
            _require(
                isinstance(api_key, str) and api_key.strip() != "",
                "api_key must be a non-empty string when no client is injected",
            )
            assert api_key is not None
            timeout_ms = max(1, int(timeout_s * 1000))
            client = self._build_default_client(api_key, timeout_ms)
        else:
            self._validate_client(client)

        self._client = client
        self._model = model
        self._pricing = pricing
        self._temperature = temperature_value
        self._max_output_tokens = max_output_tokens
        self._seed = seed
        self._clock_ns = clock_ns

    @staticmethod
    def _build_default_client(api_key: str, timeout_ms: int) -> Any:
        try:
            from google import genai
        except ImportError as exc:
            raise ImportError(
                "The Gemini adapter requires the optional dependency 'google-genai'. "
                "Install it with: pip install -e '.[gemini]'"
            ) from exc

        # Force the Gemini Developer API and disable SDK-internal retries. A
        # retry must become a new cost record in the execution layer.
        return genai.Client(
            vertexai=False,
            api_key=api_key,
            http_options={
                "timeout": timeout_ms,
                "retry_options": {"attempts": 1},
            },
        )

    @staticmethod
    def _validate_client(client: Any) -> None:
        aio = getattr(client, "aio", None)
        models = getattr(aio, "models", None)
        _require(
            callable(getattr(models, "generate_content", None)),
            "client must expose an async aio.models.generate_content method",
        )

    @property
    def model(self) -> ModelRef:
        return self._model

    @property
    def pricing(self) -> GeminiPricing:
        return self._pricing

    @property
    def client(self) -> Any:
        return self._client

    async def complete(self, prompt: RenderedPrompt, stage: AnswerStage) -> Completion:
        """Run one Gemini generation and map it to the existing ``Completion``."""

        _require(isinstance(prompt, RenderedPrompt), "prompt must be a RenderedPrompt")
        _require(isinstance(stage, AnswerStage), "stage must be an AnswerStage")

        start_ns = self._now_ns()
        try:
            response = await self._client.aio.models.generate_content(
                model=self._model.name,
                contents=prompt.text,
                config={
                    "system_instruction": prompt.system_instruction,
                    "temperature": self._temperature,
                    "max_output_tokens": self._max_output_tokens,
                    "candidate_count": 1,
                    "seed": self._seed,
                },
            )
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            elapsed_ms = self._elapsed_ms(start_ns)
            raise self._error_from_exception(exc, elapsed_ms) from None

        elapsed_ms = self._elapsed_ms(start_ns)
        try:
            return self._completion_from_response(response, stage, elapsed_ms)
        except ProviderError:
            raise
        except asyncio.CancelledError:
            raise
        except Exception:
            raise self._invalid_output("gemini response could not be parsed", elapsed_ms) from None

    def _completion_from_response(
        self,
        response: Any,
        stage: AnswerStage,
        elapsed_ms: int,
    ) -> Completion:
        if response is None:
            raise self._invalid_output("gemini response was empty", elapsed_ms)

        candidates = getattr(response, "candidates", None)
        if not isinstance(candidates, (list, tuple)) or not candidates:
            raise self._invalid_output("gemini response contained no candidates", elapsed_ms)

        feedback = getattr(response, "prompt_feedback", None)
        if feedback is not None and _is_blocked(getattr(feedback, "block_reason", None)):
            raise self._invalid_output(
                "gemini response was blocked by provider safety filters",
                elapsed_ms,
            )

        candidate = candidates[0]
        finish_name = _enum_name(getattr(candidate, "finish_reason", None))
        if finish_name is None:
            raise self._invalid_output(
                "gemini response did not include a finish reason",
                elapsed_ms,
            )

        usage = getattr(response, "usage_metadata", None)
        if usage is None:
            raise self._invalid_output(
                "gemini response did not include usage metadata",
                elapsed_ms,
            )

        raw_tokens_in: object = getattr(usage, "prompt_token_count", None)
        if not _is_non_negative_int(raw_tokens_in):
            raise self._invalid_output(
                "gemini response did not include prompt token usage",
                elapsed_ms,
            )
        tokens_in = raw_tokens_in

        raw_candidate_tokens: object = getattr(usage, "candidates_token_count", None)
        if not _is_non_negative_int(raw_candidate_tokens):
            raise self._invalid_output(
                "gemini response did not include output token usage",
                elapsed_ms,
            )
        candidates_tokens = raw_candidate_tokens

        raw_thoughts_tokens: object = getattr(usage, "thoughts_token_count", None)
        thoughts_tokens = 0
        if raw_thoughts_tokens is not None:
            if not _is_non_negative_int(raw_thoughts_tokens):
                raise self._invalid_output(
                    "gemini response included invalid thinking token usage",
                    elapsed_ms,
                )
            thoughts_tokens = raw_thoughts_tokens

        tokens_out = candidates_tokens + thoughts_tokens
        cost_usd = self._pricing.cost_usd(tokens_in, tokens_out)

        if finish_name not in {"STOP", "MAX_TOKENS"}:
            raise self._invalid_output(
                f"gemini response finished with unusable reason {finish_name}",
                elapsed_ms,
            )

        text = getattr(response, "text", None)
        if text is None:
            text = ""
        if not isinstance(text, str):
            raise self._invalid_output("gemini response text was not a string", elapsed_ms)

        finish_reason = FinishReason.LENGTH if finish_name == "MAX_TOKENS" else FinishReason.STOP
        return Completion(
            text=text,
            model=self._model,
            stage=stage,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            latency_ms=elapsed_ms,
            cost_usd=cost_usd,
            finish_reason=finish_reason,
        )

    def _invalid_output(self, message: str, elapsed_ms: int) -> ProviderError:
        return ProviderError(
            message,
            provider=PROVIDER_NAME,
            model=self._model.name,
            kind=ProviderFailureKind.INVALID_OUTPUT,
            elapsed_ms=elapsed_ms,
            cost_usd=self._failure_cost(),
        )

    def _failure_cost(self) -> float | None:
        # Free-tier USD cost is known to be zero. A future paid mode has no
        # measured cost on a failure unless the response supplied usage.
        return 0.0 if self._pricing.free_tier else None

    def _error_from_exception(self, exc: Exception, elapsed_ms: int) -> ProviderError:
        if isinstance(exc, asyncio.CancelledError):
            raise exc

        kind = ProviderFailureKind.INTERNAL
        code = getattr(exc, "code", None)
        raw_status = getattr(exc, "status", None)
        status = _safe_status_name(raw_status)
        class_name = type(exc).__name__.lower()

        http_status: int | None = None
        if isinstance(code, int) and not isinstance(code, bool) and 100 <= code <= 599:
            http_status = code

        if isinstance(exc, TimeoutError) or "timeout" in class_name:
            kind = ProviderFailureKind.TIMEOUT
        elif isinstance(exc, ConnectionError) or "connect" in class_name or "network" in class_name:
            kind = ProviderFailureKind.UNAVAILABLE
        elif http_status is not None:
            kind = _kind_for_http_status(http_status)
        elif status is not None:
            kind = _kind_for_status_name(status)

        measured_cost: float | None = None
        if kind in {
            ProviderFailureKind.AUTH,
            ProviderFailureKind.INVALID_OUTPUT,
            ProviderFailureKind.RATE_LIMIT,
        }:
            measured_cost = self._failure_cost()

        message = f"gemini request failed ({kind.value})"
        if http_status is not None:
            message = f"{message} with HTTP status {http_status}"

        return ProviderError(
            message,
            provider=PROVIDER_NAME,
            model=self._model.name,
            kind=kind,
            elapsed_ms=elapsed_ms,
            cost_usd=measured_cost,
            http_status=http_status,
            status_name=status,
        )

    def _now_ns(self) -> int:
        value = self._clock_ns()
        _require(
            isinstance(value, int) and not isinstance(value, bool),
            "clock_ns must return an int",
        )
        _require(value >= 0, "clock_ns must return a non-negative int")
        return value

    def _elapsed_ms(self, start_ns: int) -> int:
        return max(0, (self._now_ns() - start_ns) // 1_000_000)


class GeminiInitialProvider:
    """Initial-answer provider backed by the Gemini Developer API."""

    def __init__(self, caller: _GeminiCaller) -> None:
        _require(isinstance(caller, _GeminiCaller), "caller must be a _GeminiCaller")
        _require(
            caller.model.tier is ModelTier.BASE,
            "GeminiInitialProvider requires a BASE-tier model",
        )
        self._caller = caller

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        _require(
            isinstance(request, InitialAnswerRequest),
            "request must be an InitialAnswerRequest",
        )
        return await self._caller.complete(
            render_initial(request),
            AnswerStage.INITIAL,
        )


def build_initial_provider(
    *,
    model: ModelRef,
    pricing: GeminiPricing,
    api_key: str | None = None,
    client: Any | None = None,
    request_timeout_s: float = DEFAULT_GEMINI_TIMEOUT_S,
) -> GeminiInitialProvider:
    """Build a BASE-tier initial provider around the shared SDK caller.

    Callers can inject ``client`` for tests or provide ``api_key`` for a real
    call. The key is passed through and never logged.
    """

    caller = _GeminiCaller(
        model=model,
        pricing=pricing,
        api_key=api_key,
        client=client,
        request_timeout_s=request_timeout_s,
    )
    return GeminiInitialProvider(caller)


class GeminiRepairProvider:
    """Repair provider backed by the Gemini Developer API."""

    def __init__(self, caller: _GeminiCaller) -> None:
        _require(isinstance(caller, _GeminiCaller), "caller must be a _GeminiCaller")
        _require(
            caller.model.tier is ModelTier.BASE,
            "GeminiRepairProvider requires a BASE-tier model",
        )
        self._caller = caller

    async def repair(self, request: RepairRequest) -> Completion:
        _require(isinstance(request, RepairRequest), "request must be a RepairRequest")
        return await self._caller.complete(
            render_repair(request),
            AnswerStage.REPAIR,
        )


class GeminiEscalationProvider:
    """Escalation provider backed by the Gemini Developer API.

    Construction requires an explicitly STRONG-tier model. If no verified
    free-tier STRONG model exists, do not construct this provider; never label
    the BASE model as STRONG to make escalation work.
    """

    def __init__(self, caller: _GeminiCaller) -> None:
        _require(isinstance(caller, _GeminiCaller), "caller must be a _GeminiCaller")
        _require(
            caller.model.tier is ModelTier.STRONG,
            "GeminiEscalationProvider requires a STRONG-tier model",
        )
        self._caller = caller

    async def escalate(self, request: EscalationRequest) -> Completion:
        _require(isinstance(request, EscalationRequest), "request must be an EscalationRequest")
        return await self._caller.complete(
            render_escalation(request),
            AnswerStage.ESCALATION,
        )


def api_key_from_env(env: Mapping[str, str] | None = None) -> str:
    """Read ``GEMINI_API_KEY`` without printing or logging its value."""

    source = os.environ if env is None else env
    value = source.get("GEMINI_API_KEY")
    if not isinstance(value, str) or value.strip() == "":
        raise ValidationError("GEMINI_API_KEY is not set")
    return value


__all__ = [
    "DEFAULT_GEMINI_TIMEOUT_S",
    "DEFAULT_MAX_OUTPUT_TOKENS",
    "DEFAULT_SEED",
    "DEFAULT_TEMPERATURE",
    "GeminiEscalationProvider",
    "GeminiInitialProvider",
    "GeminiPricing",
    "GeminiRepairProvider",
    "PROVIDER_NAME",
    "api_key_from_env",
    "build_initial_provider",
]
