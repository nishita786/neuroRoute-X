"""Manually invoked Phase 2.2b.2 Gemini STRONG smoke test.

This script makes **exactly one** request to the configured STRONG model through
the existing ``GeminiEscalationProvider`` and ``ExecutionOrchestrator``. It is
not imported by the package, the test suite, or application startup, and it runs
only when executed directly.

Usage (from the repository root, with the existing ``.env``)::

    pip install -e '.[gemini]'
    PYTHONPATH=src python3 examples/gemini_strong_smoke_test.py

Controlled comparison: the query, task domain, timeouts, budgets, and pricing
metadata match the BASE smoke test. The escalation request additionally carries
a synthetic prior answer, because ``EscalationRequest`` requires one; no model
produced that text and it contains no user data.

Safety properties:

- one request, one SDK attempt; no retries, no second call, no BASE fallback;
- the initial and repair slots are inert stubs and are never invoked;
- the API key is read from ``.env`` (falling back to the process environment)
  and is never printed or logged;
- the prompt and the response body are never written to disk and the response
  body is never printed;
- only status metadata is printed: status, model reference, finish reason, token
  counts, latency, cost, a sanitized failure kind, and the sanitized HTTP
  status/provider status name when a provider call failed;

Pricing note: the free-tier price table below is an **application-level
assumption**, not a billing guarantee. The reported cost is the adapter's
configured free-tier price, not a measured provider invoice, and a zero USD
application budget says nothing about provider-side cost. STRONG-model
availability and free-tier limits (5 RPM, 250K TPM, 20 RPD) were confirmed
manually in Google AI Studio on 2026-12-02; this script still performs no
network check before the single call, and billing must stay disabled on the
Google project.
"""

from __future__ import annotations

import asyncio
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from neuroroute.controller.budget import BudgetState
from neuroroute.domain.enums import AnswerStage, ModelTier, TaskType
from neuroroute.domain.models import Answer, Budget, CostEstimate, ModelRef
from neuroroute.errors import ValidationError
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.execution.results import ExecutionResult
from neuroroute.providers.base import (
    Completion,
    EscalationRequest,
    InitialAnswerRequest,
    RepairRequest,
)
from neuroroute.providers.gemini import (
    GeminiEscalationProvider,
    GeminiPricing,
    _GeminiCaller,
    api_key_from_env,
)

STRONG_MODEL_ID = "gemini-3.6-flash"
STRONG_MODEL_TIER = ModelTier.STRONG
# Maintainer-verified free-tier model (2026-12-02): 5 RPM, 250K TPM, 20 RPD.
# Quotas are account-side and can change; this constant is a model ID only.
SYNTHETIC_PROMPT = "Explain in one sentence what a Python list is."
# Same task domain as the BASE smoke test: TaskType has only MATH and CODE, and
# this Python-domain conceptual question belongs to CODE, not MATH.
TASK_TYPE = TaskType.CODE

# Synthetic prior required by EscalationRequest. No model produced this text and
# it is not user data. The escalation prompt does not include the reason below.
PRIOR_ANSWER_TEXT = "Synthetic prior answer placeholder for the STRONG smoke test."
PRIOR_ANSWER = Answer(
    text=PRIOR_ANSWER_TEXT,
    model=ModelRef(name="synthetic-prior", tier=ModelTier.BASE),
    stage=AnswerStage.INITIAL,
)
ESCALATION_REASON = "Manual STRONG-model smoke test; internal routing note."

# The orchestrator owns the hard wall-clock limit; the adapter timeout is
# shorter so the SDK gives up first and reports a timeout through ProviderError.
ORCHESTRATOR_TIMEOUT_S = 25.0
ADAPTER_TIMEOUT_S = 20.0

# Zero USD budget: the free-tier assumption must hold for this run.
MAX_USD = 0.0
# Conservative latency budget: equal to the hard timeout, so a completion that
# arrives in time can never overspend the latency budget. The estimate is what
# the orchestrator reserves before the call.
MAX_LATENCY_MS = 25_000
LATENCY_ESTIMATE_MS = 10_000

PRICING_AS_OF = "2026-12-02"
PRICING_VERIFIED_AT = "2026-12-02"
PRICING_SOURCE = (
    "operator-configured free-tier assumption for this model; verify eligibility "
    "in Google AI Studio with billing disabled; no network check was performed"
)

ENV_KEY = "GEMINI_API_KEY"
DEFAULT_ENV_FILE = Path(__file__).resolve().parents[1] / ".env"

_REQUEST = EscalationRequest(
    query=SYNTHETIC_PROMPT,
    task_type=TASK_TYPE,
    prior=PRIOR_ANSWER,
    reason=ESCALATION_REASON,
)
_ESTIMATE = CostEstimate(usd=0.0, latency_ms=LATENCY_ESTIMATE_MS)


def read_env_file(path: Path) -> dict[str, str]:
    """Parse a minimal ``KEY=VALUE`` file without importing a dotenv package.

    Supports blank lines, ``#`` comments, an optional ``export`` prefix, and
    single- or double-quoted values. Never prints or logs a value.
    """

    values: dict[str, str] = {}
    if not isinstance(path, Path):
        raise ValidationError("env file path must be a Path")
    if not path.is_file():
        return values

    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if line == "" or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].lstrip()
        key, separator, value = line.partition("=")
        if separator == "":
            continue
        key = key.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {'"', "'"}:
            value = value[1:-1]
        if key != "":
            values[key] = value
    return values


def resolve_api_key(
    *,
    env_file: Path = DEFAULT_ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> tuple[str, str]:
    """Return ``(key, source_label)``; the key value is never printed.

    The local ``.env`` file wins; the process environment is only a fallback so
    the script also works in a shell that exports the variable directly.
    """

    file_values = read_env_file(env_file)
    file_key = file_values.get(ENV_KEY, "")
    if isinstance(file_key, str) and file_key.strip() != "":
        return file_key.strip(), ".env file"

    source = os.environ if environ is None else environ
    return api_key_from_env(source), "process environment"


def build_model() -> ModelRef:
    """Return the pinned STRONG model reference."""

    return ModelRef(name=STRONG_MODEL_ID, tier=STRONG_MODEL_TIER)


def build_pricing() -> GeminiPricing:
    """Return the explicit zero-price free-tier table for this model."""

    return GeminiPricing(
        model_id=STRONG_MODEL_ID,
        free_tier=True,
        input_usd_per_million=0.0,
        output_usd_per_million=0.0,
        as_of=PRICING_AS_OF,
        source=PRICING_SOURCE,
        verified_at=PRICING_VERIFIED_AT,
    )


def build_caller(
    *,
    api_key: str | None,
    client: Any | None = None,
) -> _GeminiCaller:
    """Build the shared Gemini caller with retries disabled by the adapter."""

    return _GeminiCaller(
        model=build_model(),
        pricing=build_pricing(),
        api_key=api_key,
        client=client,
        request_timeout_s=ADAPTER_TIMEOUT_S,
        free_tier_only=True,
    )


class _UnusedActionProvider:
    """Inert stand-in for initial and repair.

    The orchestrator requires all three slots. This script executes only the
    escalation action, so no initial (BASE) or repair provider is configured;
    any accidental call fails loudly instead of reaching a model.
    """

    __slots__ = ("_role",)

    def __init__(self, role: str) -> None:
        self._role = role

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        raise RuntimeError(f"{self._role} is not configured for this smoke test")

    async def repair(self, request: RepairRequest) -> Completion:
        raise RuntimeError(f"{self._role} is not configured for this smoke test")

    async def escalate(self, request: EscalationRequest) -> Completion:
        raise RuntimeError(f"{self._role} is not configured for this smoke test")


def build_orchestrator(caller: _GeminiCaller) -> ExecutionOrchestrator:
    """Return an orchestrator wired for the escalation action only."""

    return ExecutionOrchestrator(
        initial=_UnusedActionProvider("initial"),
        repair=_UnusedActionProvider("repair"),
        escalation=GeminiEscalationProvider(caller),
        timeout_s=ORCHESTRATOR_TIMEOUT_S,
    )


def print_result(result: ExecutionResult) -> None:
    """Print safe diagnostics only. Never the prompt, response body, or key."""

    completion = result.completion
    failure = result.failure

    model_reference = "unavailable"
    finish_reason = "unavailable"
    tokens = "unavailable"
    latency = "unavailable"
    cost = "unavailable (unmeasured)"

    if completion is not None:
        # The adapter reports the configured ModelRef; it does not preserve
        # Google's actual response model_version. The label below says so.
        model_reference = completion.model.name
        finish_reason = completion.finish_reason.value
        tokens = f"{completion.tokens_in} / {completion.tokens_out}"
        latency = f"{completion.latency_ms} ms"
        cost = f"${completion.cost_usd:.6f}"
    elif result.actual is not None:
        latency = f"{result.actual.latency_ms} ms"
        cost = f"${result.actual.usd:.6f}"
    if failure is not None and failure.model is not None:
        model_reference = failure.model

    print(f"configured model ID : {STRONG_MODEL_ID}")
    print(f"execution status    : {result.status.value}")
    print(f"model reference (configured) : {model_reference}")
    print(f"finish reason       : {finish_reason}")
    print(f"tokens in/out       : {tokens}")
    print(f"latency             : {latency}")
    print(f"cost                : {cost}")
    if failure is not None:
        if failure.provider_failure_kind is not None:
            print(f"failure kind        : {failure.provider_failure_kind.value}")
        # Sanitized transport diagnostics only: a numeric HTTP status and a
        # short provider status token. No headers, bodies, or raw SDK text.
        http_status = (
            str(failure.provider_http_status)
            if failure.provider_http_status is not None
            else "unavailable"
        )
        status_name = failure.provider_status_name or "unavailable"
        print(f"provider HTTP status: {http_status}")
        print(f"provider status     : {status_name}")


async def main(
    *,
    client: Any | None = None,
    env_file: Path = DEFAULT_ENV_FILE,
    environ: Mapping[str, str] | None = None,
) -> int:
    """Run one escalation call and return a process exit code.

    ``client`` exists for unit tests; production use leaves it ``None`` so the
    adapter builds one real SDK client.
    """

    print("NeuroRoute-X Phase 2.2b.2 - Gemini STRONG smoke test")
    print("One request only. Free-tier assumption; no retries; no BASE fallback.")

    try:
        api_key, key_source = resolve_api_key(env_file=env_file, environ=environ)
    except ValidationError:
        print("Configuration error: GEMINI_API_KEY is not set.")
        print("Add it to .env (see .env.example). The value is never printed.")
        return 1

    print(f"API key source      : {key_source} (value withheld)")

    try:
        caller = build_caller(api_key=api_key, client=client)
    except (ImportError, ValidationError) as exc:
        print(f"Configuration error: {exc}")
        return 1

    orchestrator = build_orchestrator(caller)
    state = BudgetState(budget=Budget(max_usd=MAX_USD, max_ms=MAX_LATENCY_MS))

    try:
        result = await orchestrator.escalate(
            _REQUEST,
            state=state,
            estimate=_ESTIMATE,
        )
    except Exception as exc:  # never surface raw exception text
        print(f"Unexpected error    : {type(exc).__name__}")
        print("execution status    : error")
        return 1

    print_result(result)
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
