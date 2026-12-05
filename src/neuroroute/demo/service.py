"""Service layer for the local demo.

This module wires the demo to the real execution pipeline. The service can run
either the reference ``AdaptiveEpisodeCoordinator`` or the optional compiled
LangGraph workflow; both execute the same stages and return the same
``AdaptiveEpisodeResult`` semantics.

The default provider is the deterministic scripted mock. Gemini is opt-in per
run through :mod:`neuroroute.demo.providers`; a selected Gemini failure is
surfaced as a failure and never replaced by scripted mock text. Provider
construction and key handling live outside this module. No candidate-code
execution or billing path is reachable here.
"""

from __future__ import annotations

import asyncio
import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from neuroroute.challengers.base import VerificationContext
from neuroroute.challengers.registry import (
    TRUSTED_EXACT_CHECKERS,
    EvidenceProjector,
    default_registry,
    trusted_evidence_projector,
)
from neuroroute.controller.adaptive import AdaptivePolicy
from neuroroute.controller.budget import BudgetState
from neuroroute.demo.providers import (
    DEFAULT_PROVIDER,
    GEMINI_BUDGET_MS,
    GEMINI_BUDGET_USD,
    GEMINI_CHALLENGE_TIMEOUT_S,
    GEMINI_EPISODE_TIMEOUT_S,
    GEMINI_ESTIMATE_MS,
    GEMINI_ESTIMATE_USD,
    GEMINI_MODEL,
    GEMINI_ORCHESTRATOR_TIMEOUT_S,
    PROVIDER_ENV,
    ProviderConfigurationError,
    ProviderMode,
    UnavailableEscalationProvider,
    UnavailableRepairProvider,
    build_gemini_initial_provider,
    gemini_availability,
    parse_provider,
)
from neuroroute.domain.enums import (
    AnswerStage,
    CalibrationStatus,
    FinishReason,
    ModelTier,
    ScoreType,
    TaskType,
)
from neuroroute.domain.models import Budget, CostEstimate, ModelRef, RateEstimate
from neuroroute.domain.serialization import to_jsonable
from neuroroute.errors import ValidationError
from neuroroute.execution.challenge import ChallengeExecutor
from neuroroute.execution.episode import AdaptiveEpisodeCoordinator, AdaptiveEpisodeResult
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.execution.results import ExecutionStatus
from neuroroute.providers.base import Completion, InitialAnswerRequest
from neuroroute.providers.fake import MockEscalationProvider, MockRepairProvider

logger = logging.getLogger(__name__)

DEMO_SCHEMA_VERSION = "phase5-demo-v1"
DEMO_MODE = "deterministic_scripted_mock"
DEMO_PROVIDER = "deterministic-scripted-mock"
DEMO_MODEL = ModelRef(name="mock-demo-base-1", tier=ModelTier.BASE)
DEMO_BUDGET = Budget(max_usd=0.01, max_ms=10_000)
DEMO_ESTIMATE = CostEstimate(usd=0.0005, latency_ms=50)
DEMO_EPISODE_TIMEOUT_S = 10.0
DEMO_ORCHESTRATOR_TIMEOUT_S = 2.0
DEMO_CHALLENGE_TIMEOUT_S = 1.0
DEMO_MAX_QUERY_CHARS = 2_000
DEMO_ACCEPT_RATE = RateEstimate(
    success_rate=0.5,
    rate_type=ScoreType.UNCALIBRATED_HEURISTIC,
    calibration_status=CalibrationStatus.NONE,
    sample_size=None,
    note="provisional uncalibrated demo heuristic; not a calibrated probability",
)
DEMO_POLICY = AdaptivePolicy()

#: Verification-profile configuration. The default (`untrusted`) preserves the
#: Phase 9 demo semantics exactly. `trusted_exact` is explicit opt-in via the
#: constructor, ``NEUROROUTE_VERIFICATION_PROFILE``, or ``--verification-profile``;
#: it is never hardcoded globally. See docs/PHASE10_1_REPORT.md.
VERIFICATION_ENV = "NEUROROUTE_VERIFICATION_PROFILE"
DEFAULT_VERIFICATION_PROFILE = "untrusted"


class VerificationProfile(StrEnum):
    """Live-demo evidence authority profile."""

    UNTRUSTED = "untrusted"
    TRUSTED_EXACT = "trusted_exact"


def parse_verification_profile(value: str | VerificationProfile) -> str:
    """Return a validated verification profile string."""

    if isinstance(value, VerificationProfile):
        return value.value
    if not isinstance(value, str) or value.strip() == "":
        raise ValidationError("verification_profile must be 'untrusted' or 'trusted_exact'")
    normalized = value.strip().lower()
    if normalized not in {profile.value for profile in VerificationProfile}:
        raise ValidationError(
            f"unsupported verification_profile: {value!r}; expected 'untrusted' or 'trusted_exact'"
        )
    return normalized


def _projector_for_profile(profile: str) -> EvidenceProjector:
    if profile == VerificationProfile.TRUSTED_EXACT.value:
        return trusted_evidence_projector()
    return EvidenceProjector()


def _registry_for_profile(profile: str) -> Any:
    return default_registry(trusted_exact_math=profile == VerificationProfile.TRUSTED_EXACT.value)


def _derived_profile_for_coordinator(coordinator: AdaptiveEpisodeCoordinator) -> str:
    """Report an injected coordinator's projector as untrusted/trusted_exact."""

    executor = getattr(coordinator, "_executor", None)
    projector = getattr(executor, "_projector", None)
    trusted: frozenset[str] = getattr(projector, "trusted_checkers", frozenset())
    if trusted == TRUSTED_EXACT_CHECKERS:
        return VerificationProfile.TRUSTED_EXACT.value
    return VerificationProfile.UNTRUSTED.value


#: Environment variables that choose the default orchestration mode for the
#: local demo. ``NEUROROUTE_ORCHESTRATION`` wins when both are set.
ORCHESTRATION_ENV = "NEUROROUTE_ORCHESTRATION"
ORCHESTRATION_ENV_ALIAS = "NEUROROUTE_ORCHESTRATOR"
DEFAULT_ORCHESTRATION = "langgraph"

DEMO_GEMINI_MODE = "gemini_live"


@dataclass(frozen=True, slots=True)
class _RunConfig:
    """Provider-specific accounting and timeout values for one demo run."""

    selection: str
    mode: str
    provider_name: str
    model: ModelRef
    budget: Budget
    estimate: CostEstimate
    orchestrator_timeout_s: float
    episode_timeout_s: float
    challenge_timeout_s: float
    free_tier: bool | None


def _mode_for_provider(provider: str) -> str:
    return DEMO_GEMINI_MODE if provider == ProviderMode.GEMINI.value else DEMO_MODE


def _run_config(provider: str) -> _RunConfig:
    if provider == ProviderMode.GEMINI.value:
        return _RunConfig(
            selection=ProviderMode.GEMINI.value,
            mode=DEMO_GEMINI_MODE,
            provider_name="gemini",
            model=GEMINI_MODEL,
            budget=Budget(max_usd=GEMINI_BUDGET_USD, max_ms=GEMINI_BUDGET_MS),
            estimate=CostEstimate(usd=GEMINI_ESTIMATE_USD, latency_ms=GEMINI_ESTIMATE_MS),
            orchestrator_timeout_s=GEMINI_ORCHESTRATOR_TIMEOUT_S,
            episode_timeout_s=GEMINI_EPISODE_TIMEOUT_S,
            challenge_timeout_s=GEMINI_CHALLENGE_TIMEOUT_S,
            free_tier=True,
        )
    return _RunConfig(
        selection=ProviderMode.MOCK.value,
        mode=DEMO_MODE,
        provider_name=DEMO_PROVIDER,
        model=DEMO_MODEL,
        budget=DEMO_BUDGET,
        estimate=DEMO_ESTIMATE,
        orchestrator_timeout_s=DEMO_ORCHESTRATOR_TIMEOUT_S,
        episode_timeout_s=DEMO_EPISODE_TIMEOUT_S,
        challenge_timeout_s=DEMO_CHALLENGE_TIMEOUT_S,
        free_tier=None,
    )


class OrchestrationMode(StrEnum):
    """How the demo executes one episode."""

    COORDINATOR = "coordinator"
    LANGGRAPH = "langgraph"


@dataclass(frozen=True, slots=True)
class OrchestrationStatus:
    """Requested versus effective orchestration for one service or run.

    ``effective`` is ``coordinator`` when the graph extra is unavailable or the
    injected coordinator is not graph-compatible. That fallback is explicit and
    is never reported as a graph execution.
    """

    requested: str
    effective: str
    fallback: bool
    fallback_reason: str | None
    graph_available: bool

    def to_dict(self) -> dict[str, Any]:
        return {
            "requested": self.requested,
            "effective": self.effective,
            "fallback": self.fallback,
            "fallback_reason": self.fallback_reason,
            "graph_available": self.graph_available,
        }


def _parse_orchestration(value: str | OrchestrationMode) -> str:
    if isinstance(value, OrchestrationMode):
        return value.value
    if not isinstance(value, str) or value.strip() == "":
        raise ValidationError("orchestration must be 'coordinator' or 'langgraph'")
    normalized = value.strip().lower()
    if normalized not in {mode.value for mode in OrchestrationMode}:
        raise ValidationError(
            f"unsupported orchestration: {value!r}; expected 'coordinator' or 'langgraph'"
        )
    return normalized


def _load_episode_graph() -> type[Any]:
    """Import the optional graph adapter only when a demo service is built.

    Keeping this import lazy means importing ``neuroroute.demo.service`` never
    requires LangGraph, and a missing optional dependency degrades to the
    coordinator instead of breaking the demo.
    """

    from neuroroute.workflow import EpisodeGraph

    return EpisodeGraph


DEMO_LIMITATIONS: tuple[str, ...] = (
    "Inference in the default mock mode is deterministic scripted mock "
    "inference; no Gemini or external provider is called.",
    "Mock token counts, cost, and latency are configured fixtures, not measured "
    "real-model performance.",
    "Adaptive decisions use provisional uncalibrated heuristic priors; "
    "controller_degraded=true records that provenance.",
    "A math checker PASS is a non-authoritative checker verdict, never proof of correctness.",
    "The STRONG Gemini provider is unverified and is not used by this demo.",
    "Code execution is unavailable by default; submitted code is never executed.",
    "No candidate code, shell command, or external network request is executed.",
)

GEMINI_LIMITATIONS: tuple[str, ...] = (
    "Gemini inference is opt-in per run. Each episode makes at most one initial "
    "Gemini call; repair and escalation are not wired.",
    "Gemini token usage and latency are measured from the provider response. USD "
    "cost uses the configured free-tier zero-price table; billing remains disabled.",
    "Challenge cost and latency remain local configured fixtures, not provider billing.",
    "Scenario expected outcomes describe the scripted mock path only. Gemini "
    "output is shown as produced and is not graded against those expectations.",
    "Adaptive decisions use provisional uncalibrated heuristic priors; "
    "controller_degraded=true records that provenance.",
    "A math checker PASS is a non-authoritative checker verdict, never proof of correctness.",
    "The STRONG Gemini provider is unverified and is not used by this demo.",
    "Code execution is unavailable by default; submitted code is never executed.",
)


def _limitations(
    provider: str,
    verification_profile: str = DEFAULT_VERIFICATION_PROFILE,
) -> tuple[str, ...]:
    base = GEMINI_LIMITATIONS if provider == ProviderMode.GEMINI.value else DEMO_LIMITATIONS
    if verification_profile == VerificationProfile.TRUSTED_EXACT.value:
        return tuple(
            (
                "A math checker PASS under the trusted_exact profile is an authoritative "
                "exact verdict within its supported domain, still never proof or a "
                "calibrated probability."
                if line.startswith("A math checker PASS is a non-authoritative")
                else line
            )
            for line in base
        )
    return base


SCRIPTED_ANSWERS: Mapping[str, str] = {
    "What is 2 + 2?": "Answer: 4",
    "What is 6 * 7?": "Answer: 41",
    "What is 1 / 3?": "Answer: 1/2",
    "What is x + 2 when x is unknown?": "Answer: x + 2",
    "What is the capital of France?": "Answer: Paris",
    "Write a function that adds two numbers.": (
        "Answer: [mock code] def add(a, b):\n    return a + b"
    ),
}


@dataclass(frozen=True, slots=True)
class DemoScenario:
    """One reproducible demo input and the outcome it is designed to show."""

    scenario_id: str
    label: str
    description: str
    task_type: TaskType
    query: str
    expected_outcome: str

    def to_dict(self) -> dict[str, object]:
        return {
            "scenario_id": self.scenario_id,
            "label": self.label,
            "description": self.description,
            "task_type": self.task_type.value,
            "query": self.query,
            "expected_outcome": self.expected_outcome,
        }


DEMO_SCENARIOS: tuple[DemoScenario, ...] = (
    DemoScenario(
        scenario_id="math_correct",
        label="Correct answer, independently checked",
        description="The mock answer matches the arithmetic checker.",
        task_type=TaskType.MATH,
        query="What is 2 + 2?",
        expected_outcome="Challenge PASS, final ACCEPT, non-authoritative evidence.",
    ),
    DemoScenario(
        scenario_id="math_incorrect",
        label="Incorrect answer, challenged",
        description="The mock answer contradicts the arithmetic checker.",
        task_type=TaskType.MATH,
        query="What is 6 * 7?",
        expected_outcome="Challenge FAIL, final ABSTAIN, contradicted answer withheld.",
    ),
    DemoScenario(
        scenario_id="math_inconclusive",
        label="Inconclusive checker, baseline fallback",
        description="The math checker has no numeric claim to verify.",
        task_type=TaskType.MATH,
        query="What is x + 2 when x is unknown?",
        expected_outcome="Challenge INCONCLUSIVE, baseline fallback ABSTAIN.",
    ),
    DemoScenario(
        scenario_id="code_unavailable",
        label="Code checker unavailable",
        description="The code challenger is registered but not executable.",
        task_type=TaskType.CODE,
        query="Write a function that adds two numbers.",
        expected_outcome="No challenge; code_execution_not_enabled is visible.",
    ),
)

_SCENARIO_BY_ID = {scenario.scenario_id: scenario for scenario in DEMO_SCENARIOS}


class DemoError(Exception):
    """A safe, user-facing demo error with an HTTP status mapping."""

    def __init__(self, message: str, *, status_code: int = 400, code: str = "bad_request") -> None:
        if not isinstance(message, str) or not message.strip():
            raise ValidationError("demo error message must be non-empty")
        if not isinstance(status_code, int) or isinstance(status_code, bool):
            raise ValidationError("demo error status_code must be int")
        if not 400 <= status_code <= 599:
            raise ValidationError("demo error status_code must be in [400, 599]")
        if not isinstance(code, str) or not code.strip():
            raise ValidationError("demo error code must be non-empty")
        super().__init__(message)
        self.status_code = status_code
        self.code = code


def demo_scenarios() -> tuple[DemoScenario, ...]:
    """Return the deterministic scenario catalog."""

    return DEMO_SCENARIOS


class ScriptedInitialProvider:
    """Deterministic provider that maps only the request query to fixed text.

    It has no dataset handle and no gold-answer handle, so it cannot read an
    evaluation answer at runtime.
    """

    def __init__(
        self,
        answers: Mapping[str, str] | None = None,
        *,
        model: ModelRef = DEMO_MODEL,
        tokens_in: int = 8,
        tokens_out: int = 16,
        latency_ms: int = 40,
        cost_usd: float = 0.0004,
    ) -> None:
        self._answers = dict(SCRIPTED_ANSWERS if answers is None else answers)
        self._model = model
        self._tokens_in = tokens_in
        self._tokens_out = tokens_out
        self._latency_ms = latency_ms
        self._cost_usd = cost_usd

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        if not isinstance(request, InitialAnswerRequest):
            raise ValidationError("request must be an InitialAnswerRequest")
        text = self._answers.get(
            request.query.strip(),
            "Answer: [mock fallback] no scripted answer for this query",
        )
        return Completion(
            text=text,
            model=self._model,
            stage=AnswerStage.INITIAL,
            tokens_in=self._tokens_in,
            tokens_out=self._tokens_out,
            latency_ms=self._latency_ms,
            cost_usd=self._cost_usd,
            finish_reason=FinishReason.STOP,
        )


def build_default_coordinator(
    verification_profile: str | VerificationProfile = DEFAULT_VERIFICATION_PROFILE,
) -> AdaptiveEpisodeCoordinator:
    """Build the real coordinator with deterministic mock providers.

    ``verification_profile="trusted_exact"`` wires the trusted-exact projector
    and registry trust level into the live execution path; the default
    ``"untrusted"`` preserves Phase 9 behavior.
    """

    profile = parse_verification_profile(verification_profile)
    orchestrator = ExecutionOrchestrator(
        initial=ScriptedInitialProvider(),
        repair=MockRepairProvider(),
        escalation=MockEscalationProvider(),
        timeout_s=DEMO_ORCHESTRATOR_TIMEOUT_S,
    )
    return AdaptiveEpisodeCoordinator(
        orchestrator=orchestrator,
        executor=ChallengeExecutor(
            timeout_s=DEMO_CHALLENGE_TIMEOUT_S,
            projector=_projector_for_profile(profile),
        ),
        registry=_registry_for_profile(profile),
        policy=DEMO_POLICY,
    )


class DemoService:
    """Run one demo episode through the coordinator or the optional graph.

    ``orchestration`` is explicit: ``coordinator`` runs the reference
    coordinator directly, while ``langgraph`` runs the compiled four-node graph.
    If the optional graph extra is unavailable, or the injected coordinator is
    not graph-compatible, the service falls back to the coordinator and reports
    that fallback in the payload. It never fabricates a graph trace.
    """

    def __init__(
        self,
        *,
        coordinator: AdaptiveEpisodeCoordinator | None = None,
        timeout_s: float | None = None,
        orchestration: str | OrchestrationMode | None = None,
        provider: str | ProviderMode | None = None,
        gemini_client: Any | None = None,
        verification_profile: str | VerificationProfile | None = None,
        env: Mapping[str, str] | None = None,
        dotenv_path: Path | None = None,
    ) -> None:
        raw_provider = provider
        if raw_provider is None:
            raw_provider = os.environ.get(PROVIDER_ENV) or DEFAULT_PROVIDER
        self._requested_provider = parse_provider(raw_provider)
        self._gemini_client = gemini_client
        self._env = env
        self._dotenv_path = dotenv_path

        env_profile: str | None = None
        if verification_profile is not None:
            env_profile = (
                verification_profile.value
                if isinstance(verification_profile, VerificationProfile)
                else verification_profile
            )  # type: ignore[assignment]
        elif env is not None:
            env_profile = env.get(VERIFICATION_ENV)
        else:
            env_profile = os.environ.get(VERIFICATION_ENV)
        explicit_profile = verification_profile is not None or env_profile is not None
        if env_profile is not None and env_profile.strip() != "":
            self._verification_profile = parse_verification_profile(env_profile)
        elif coordinator is not None and not explicit_profile:
            self._verification_profile = _derived_profile_for_coordinator(coordinator)
        else:
            self._verification_profile = DEFAULT_VERIFICATION_PROFILE

        resolved_timeout = (
            _run_config(self._requested_provider).episode_timeout_s
            if timeout_s is None
            else timeout_s
        )
        if not isinstance(resolved_timeout, (int, float)) or isinstance(resolved_timeout, bool):
            raise ValidationError("timeout_s must be numeric")
        if not math.isfinite(float(resolved_timeout)) or float(resolved_timeout) <= 0.0:
            raise ValidationError("timeout_s must be finite and > 0")
        self._coordinator = (
            build_default_coordinator(verification_profile=self._verification_profile)
            if coordinator is None
            else coordinator
        )
        self._timeout_s = float(resolved_timeout)
        self._timeout_override = None if timeout_s is None else float(timeout_s)

        raw_orchestration = orchestration
        if raw_orchestration is None:
            raw_orchestration = (
                os.environ.get(ORCHESTRATION_ENV)
                or os.environ.get(ORCHESTRATION_ENV_ALIAS)
                or DEFAULT_ORCHESTRATION
            )
        self._requested_orchestration = _parse_orchestration(raw_orchestration)

        self._graph: Any | None = None
        self._graph_fallback_reason: str | None = None
        if isinstance(self._coordinator, AdaptiveEpisodeCoordinator):
            try:
                graph_type = _load_episode_graph()
                self._graph = graph_type(self._coordinator)
            except ImportError:
                self._graph_fallback_reason = "langgraph_unavailable"
        else:
            self._graph_fallback_reason = "coordinator_not_graph_compatible"

        self._orchestration = self._status_for(self._requested_orchestration)

    @property
    def coordinator(self) -> AdaptiveEpisodeCoordinator:
        return self._coordinator

    @property
    def orchestration(self) -> OrchestrationStatus:
        """Default orchestration status for this service instance."""

        return self._orchestration

    @property
    def graph_available(self) -> bool:
        return self._graph is not None

    @property
    def default_provider(self) -> str:
        return self._requested_provider

    @property
    def default_mode(self) -> str:
        return _mode_for_provider(self._requested_provider)

    @property
    def verification_profile(self) -> str:
        """Active verification profile: ``untrusted`` (default) or ``trusted_exact``."""

        return self._verification_profile

    @property
    def limitations(self) -> tuple[str, ...]:
        return _limitations(self._requested_provider, self._verification_profile)

    def limitations_for(self, provider: str | ProviderMode | None = None) -> tuple[str, ...]:
        """Return safe limitations for a requested provider.

        An unknown provider falls back to the service default so this helper is
        safe to call from an error handler. The verification profile is a
        service-level setting, so it is always the active profile.
        """

        if provider is None:
            return _limitations(self._requested_provider, self._verification_profile)
        try:
            resolved = parse_provider(provider)
        except ValidationError:
            resolved = self._requested_provider
        return _limitations(resolved, self._verification_profile)

    def provider_status(self) -> dict[str, Any]:
        """Return safe provider availability for the dashboard and health."""

        mock = _run_config(ProviderMode.MOCK.value)
        return {
            "default": self._requested_provider,
            "providers": [
                {
                    "mode": ProviderMode.MOCK.value,
                    "configured": True,
                    "available": True,
                    "reason": None,
                    "sdk_installed": True,
                    "api_key_present": None,
                    "model": mock.model.name,
                    "tier": mock.model.tier.value,
                    "free_tier": None,
                    "billing_enabled": False,
                },
                gemini_availability(env=self._env, dotenv_path=self._dotenv_path),
            ],
        }

    def _status_for(
        self,
        requested: str,
        *,
        graph_available: bool | None = None,
        fallback_reason: str | None = None,
    ) -> OrchestrationStatus:
        available = self._graph is not None if graph_available is None else graph_available
        if requested == OrchestrationMode.COORDINATOR.value:
            return OrchestrationStatus(
                requested=requested,
                effective=OrchestrationMode.COORDINATOR.value,
                fallback=False,
                fallback_reason=None,
                graph_available=available,
            )
        if available:
            return OrchestrationStatus(
                requested=requested,
                effective=OrchestrationMode.LANGGRAPH.value,
                fallback=False,
                fallback_reason=None,
                graph_available=True,
            )
        return OrchestrationStatus(
            requested=requested,
            effective=OrchestrationMode.COORDINATOR.value,
            fallback=True,
            fallback_reason=(
                fallback_reason or self._graph_fallback_reason or "langgraph_unavailable"
            ),
            graph_available=False,
        )

    def _build_gemini_coordinator(self) -> AdaptiveEpisodeCoordinator:
        initial = build_gemini_initial_provider(
            client=self._gemini_client,
            env=self._env,
            dotenv_path=self._dotenv_path,
        )
        orchestrator = ExecutionOrchestrator(
            initial=initial,
            repair=UnavailableRepairProvider(),
            escalation=UnavailableEscalationProvider(),
            timeout_s=GEMINI_ORCHESTRATOR_TIMEOUT_S,
        )
        return AdaptiveEpisodeCoordinator(
            orchestrator=orchestrator,
            executor=ChallengeExecutor(
                timeout_s=GEMINI_CHALLENGE_TIMEOUT_S,
                projector=_projector_for_profile(self._verification_profile),
            ),
            registry=_registry_for_profile(self._verification_profile),
            policy=DEMO_POLICY,
        )

    def _build_gemini_environment(
        self,
    ) -> tuple[AdaptiveEpisodeCoordinator, Any | None, str | None]:
        coordinator = self._build_gemini_coordinator()
        try:
            graph_type = _load_episode_graph()
            return coordinator, graph_type(coordinator), None
        except ImportError:
            return coordinator, None, "langgraph_unavailable"

    def run(
        self,
        *,
        query: str | None = None,
        task_type: str | TaskType | None = None,
        scenario_id: str | None = None,
        episode_id: str | None = None,
        orchestration: str | OrchestrationMode | None = None,
        provider: str | ProviderMode | None = None,
    ) -> dict[str, Any]:
        """Run one demo episode synchronously and return a JSON-safe payload."""

        try:
            return asyncio.run(
                self.run_async(
                    query=query,
                    task_type=task_type,
                    scenario_id=scenario_id,
                    episode_id=episode_id,
                    orchestration=orchestration,
                    provider=provider,
                )
            )
        except DemoError:
            raise
        except ProviderConfigurationError as exc:
            raise DemoError(str(exc), status_code=exc.status_code, code=exc.code) from exc
        except ValidationError as exc:
            raise DemoError(str(exc), status_code=400, code="validation_error") from exc
        except Exception as exc:  # noqa: BLE001 - public boundary must fail safely
            logger.exception("demo episode failed")
            raise DemoError(
                "demo episode failed safely; see server logs",
                status_code=500,
                code="internal_error",
            ) from exc

    async def run_async(
        self,
        *,
        query: str | None = None,
        task_type: str | TaskType | None = None,
        scenario_id: str | None = None,
        episode_id: str | None = None,
        orchestration: str | OrchestrationMode | None = None,
        provider: str | ProviderMode | None = None,
    ) -> dict[str, Any]:
        """Run one demo episode without blocking an existing event loop."""

        requested_provider = (
            self._requested_provider if provider is None else parse_provider(provider)
        )
        config = _run_config(requested_provider)

        requested_orchestration = (
            self._requested_orchestration
            if orchestration is None
            else _parse_orchestration(orchestration)
        )

        if requested_provider == ProviderMode.GEMINI.value:
            coordinator, graph, gemini_fallback_reason = self._build_gemini_environment()
            graph_available = graph is not None
            fallback_reason = gemini_fallback_reason
        else:
            coordinator = self._coordinator
            graph = self._graph
            graph_available = self._graph is not None
            fallback_reason = self._graph_fallback_reason

        status = self._status_for(
            requested_orchestration,
            graph_available=graph_available,
            fallback_reason=fallback_reason,
        )
        timeout_s = (
            self._timeout_override
            if self._timeout_override is not None
            else config.episode_timeout_s
        )

        resolved_query, resolved_task, scenario = self._resolve_request(
            query=query,
            task_type=task_type,
            scenario_id=scenario_id,
        )
        final_episode_id = (
            episode_id
            if episode_id is not None
            else f"demo:{scenario.scenario_id if scenario else 'custom'}:{resolved_task.value}"
        )
        context = VerificationContext(
            query=resolved_query,
            task_type=resolved_task,
            case_id="demo-code-unavailable" if resolved_task is TaskType.CODE else None,
        )
        request = InitialAnswerRequest(
            query=resolved_query,
            task_type=resolved_task,
        )
        state = BudgetState(budget=config.budget)

        try:
            if status.effective == OrchestrationMode.LANGGRAPH.value:
                assert graph is not None
                workflow = await asyncio.wait_for(
                    graph.run(
                        episode_id=final_episode_id,
                        request=request,
                        state=state,
                        estimate=config.estimate,
                        accept_rate=DEMO_ACCEPT_RATE,
                        context=context,
                    ),
                    timeout=timeout_s,
                )
                result = workflow.result
                trace = tuple(event.to_dict() for event in workflow.trace)
                node_sequence = workflow.node_sequence
            else:
                result = await asyncio.wait_for(
                    coordinator.run(
                        episode_id=final_episode_id,
                        request=request,
                        state=state,
                        estimate=config.estimate,
                        accept_rate=DEMO_ACCEPT_RATE,
                        context=context,
                    ),
                    timeout=timeout_s,
                )
                trace = ()
                node_sequence = ()
        except TimeoutError as exc:
            raise DemoError(
                "demo episode exceeded its wall-clock limit",
                status_code=504,
                code="episode_timeout",
            ) from exc
        return _serialize_result(
            result=result,
            query=resolved_query,
            task_type=resolved_task,
            scenario=scenario,
            coordinator=coordinator,
            verification_profile=self._verification_profile,
            provider_config=config,
            orchestration=status,
            graph_executed=status.effective == OrchestrationMode.LANGGRAPH.value,
            trace=trace,
            node_sequence=node_sequence,
        )

    def checkers(self, task_type: TaskType) -> list[dict[str, object]]:
        """Return the registry's audit view for one task type."""

        return [
            {
                "challenger": status.challenger,
                "challenger_version": status.challenger_version,
                "task_type": status.task_type.value,
                "availability": status.availability.value,
                "availability_reason": status.availability_reason,
                "planning_cost": {
                    "usd": status.planning_cost.usd,
                    "latency_ms": status.planning_cost.latency_ms,
                },
                "planning_estimate_version": status.planning_estimate_version,
                "cost_basis": status.cost_basis,
                "latency_basis": status.latency_basis,
                "trust_level": status.trust_level.value,
            }
            for status in self._coordinator.registry.status_for(task_type)
        ]

    def _resolve_request(
        self,
        *,
        query: str | None,
        task_type: str | TaskType | None,
        scenario_id: str | None,
    ) -> tuple[str, TaskType, DemoScenario | None]:
        if scenario_id is not None:
            if not isinstance(scenario_id, str) or not scenario_id.strip():
                raise DemoError("scenario_id must be a non-empty string", code="invalid_scenario")
            scenario = _SCENARIO_BY_ID.get(scenario_id.strip())
            if scenario is None:
                raise DemoError(
                    f"unknown demo scenario: {scenario_id!r}",
                    code="unknown_scenario",
                )
            return scenario.query, scenario.task_type, scenario

        if query is None:
            raise DemoError("query is required", code="missing_query")
        if not isinstance(query, str):
            raise DemoError("query must be a string", code="invalid_query")
        cleaned = query.strip()
        if not cleaned:
            raise DemoError("query must be non-empty", code="invalid_query")
        if len(cleaned) > DEMO_MAX_QUERY_CHARS:
            raise DemoError(
                f"query exceeds the {DEMO_MAX_QUERY_CHARS}-character demo limit",
                code="query_too_large",
            )
        resolved_task = _parse_task_type(task_type)
        return cleaned, resolved_task, None


def _parse_task_type(value: str | TaskType | None) -> TaskType:
    if isinstance(value, TaskType):
        return value
    if not isinstance(value, str):
        raise DemoError("task_type must be 'math' or 'code'", code="invalid_task_type")
    normalized = value.strip().lower()
    if normalized == TaskType.MATH.value:
        return TaskType.MATH
    if normalized == TaskType.CODE.value:
        return TaskType.CODE
    raise DemoError(
        f"unsupported task_type: {value!r}; expected 'math' or 'code'",
        code="unsupported_task_type",
    )


def _serialize_result(
    *,
    result: AdaptiveEpisodeResult,
    query: str,
    task_type: TaskType,
    scenario: DemoScenario | None,
    coordinator: AdaptiveEpisodeCoordinator,
    verification_profile: str,
    provider_config: _RunConfig,
    orchestration: OrchestrationStatus,
    graph_executed: bool,
    trace: tuple[dict[str, Any], ...],
    node_sequence: tuple[str, ...],
) -> dict[str, Any]:
    provider_selection = provider_config.selection
    provider_mode = provider_config.mode
    is_gemini = provider_selection == ProviderMode.GEMINI.value
    call_attempted = is_gemini and result.initial.status is not ExecutionStatus.BUDGET_REJECTED
    real_inference = is_gemini and result.initial.completion is not None
    if is_gemini:
        cost_provenance = (
            "initial stage: measured Gemini usage priced with the configured "
            "free-tier zero-price table; challenge stage: configured local "
            "checker fixture; billing disabled"
        )
        latency_provenance = (
            "initial stage: measured provider wall-clock; challenge stage: local checker wall-clock"
        )
    else:
        cost_provenance = "configured mock fixture; not real provider billing"
        latency_provenance = "configured mock fixture; not measured network latency"

    initial_actual = result.initial.actual
    challenge_actual = None if result.challenge is None else result.challenge.actual_cost
    cost_known = initial_actual is not None and (
        result.challenge is None or challenge_actual is not None
    )
    total_cost = None
    if cost_known:
        total_cost = float(initial_actual.usd)  # type: ignore[union-attr]
        if challenge_actual is not None:
            total_cost += float(challenge_actual.usd)

    total_latency: int | None = None
    if initial_actual is not None and (result.challenge is None or challenge_actual is not None):
        total_latency = int(initial_actual.latency_ms)
        if challenge_actual is not None:
            total_latency += int(challenge_actual.latency_ms)

    checkers = [
        {
            "challenger": status.challenger,
            "challenger_version": status.challenger_version,
            "task_type": status.task_type.value,
            "availability": status.availability.value,
            "availability_reason": status.availability_reason,
            "planning_cost": {
                "usd": status.planning_cost.usd,
                "latency_ms": status.planning_cost.latency_ms,
            },
            "planning_estimate_version": status.planning_estimate_version,
            "cost_basis": status.cost_basis,
            "latency_basis": status.latency_basis,
            "trust_level": status.trust_level.value,
        }
        for status in coordinator.registry.status_for(task_type)
    ]

    return {
        "schema_version": DEMO_SCHEMA_VERSION,
        "ok": True,
        "mode": provider_mode,
        "mock_inference": not is_gemini,
        "real_model_inference": real_inference,
        "gemini_called": call_attempted,
        "candidate_code_executed": False,
        "billing_enabled": False,
        "declared_provider_identity": provider_config.provider_name,
        "declared_model_identity": provider_config.model.name,
        "verification_profile": verification_profile,
        "provider": {
            "requested": provider_selection,
            "effective": provider_selection,
            "name": provider_config.provider_name,
            "model": provider_config.model.name,
            "tier": provider_config.model.tier.value,
            "free_tier": provider_config.free_tier,
            "call_attempted": call_attempted,
            "real_inference": real_inference,
            "billing_enabled": False,
            "scenario_expectations": "mock_only" if is_gemini else "scripted_mock",
            "verification_profile": verification_profile,
        },
        "orchestration": orchestration.effective,
        "orchestration_requested": orchestration.requested,
        "orchestration_effective": orchestration.effective,
        "orchestration_fallback": orchestration.fallback,
        "orchestration_fallback_reason": orchestration.fallback_reason,
        "orchestration_graph_available": orchestration.graph_available,
        "orchestration_status": orchestration.to_dict(),
        "graph_executed": graph_executed,
        "trace": list(trace),
        "node_sequence": list(node_sequence),
        "scenario": None if scenario is None else scenario.to_dict(),
        "request": {
            "query": query,
            "task_type": task_type.value,
            "episode_id": result.episode_id,
        },
        "checkers": checkers,
        "initial": _execution_summary(result.initial, provider_name=provider_config.provider_name),
        "decision": _decision_summary(result.decision),
        "challenge": _challenge_summary(result.challenge),
        "post_challenge": _post_challenge_summary(result.post_challenge),
        "final": _final_summary(result),
        "budget": _budget_summary(result.budget, provider_mode=provider_selection),
        "cost": {
            "initial_actual_usd": None if initial_actual is None else initial_actual.usd,
            "challenge_actual_usd": (None if challenge_actual is None else challenge_actual.usd),
            "total_actual_usd": total_cost,
            "initial_estimate_usd": result.initial.estimate.usd,
            "unit": "USD",
            "provenance": cost_provenance,
        },
        "latency": {
            "initial_ms": None if initial_actual is None else initial_actual.latency_ms,
            "challenge_ms": (None if challenge_actual is None else challenge_actual.latency_ms),
            "total_ms": total_latency,
            "initial_estimate_ms": result.initial.estimate.latency_ms,
            "provenance": latency_provenance,
        },
        "limitations": list(_limitations(provider_selection, verification_profile)),
    }


def _execution_summary(execution: Any, *, provider_name: str) -> dict[str, Any]:
    completion = execution.completion
    failure = execution.failure
    actual = execution.actual
    return {
        "stage": execution.stage.value,
        "status": execution.status.value,
        "answer_text": None if completion is None else completion.text,
        "finish_reason": (None if completion is None else completion.finish_reason.value),
        "model": (
            None
            if completion is None
            else {
                "name": completion.model.name,
                "tier": completion.model.tier.value,
                "quantization": completion.model.quantization,
            }
        ),
        "provider": provider_name,
        "tokens_in": None if completion is None else completion.tokens_in,
        "tokens_out": None if completion is None else completion.tokens_out,
        "latency_ms": None if completion is None else completion.latency_ms,
        "cost_usd": None if completion is None else completion.cost_usd,
        "estimate": {
            "usd": execution.estimate.usd,
            "latency_ms": execution.estimate.latency_ms,
        },
        "actual": (
            None if actual is None else {"usd": actual.usd, "latency_ms": actual.latency_ms}
        ),
        "reservation_id": execution.reservation_id,
        "reservation_is_open": execution.reservation_is_open,
        "failure": (
            None
            if failure is None
            else {
                "code": failure.code.value,
                "message": failure.message,
                "provider": failure.provider,
                "model": failure.model,
                "provider_failure_kind": (
                    None
                    if failure.provider_failure_kind is None
                    else failure.provider_failure_kind.value
                ),
                "retryable": failure.retryable,
                "provider_http_status": failure.provider_http_status,
                "provider_status_name": failure.provider_status_name,
            }
        ),
    }


def _decision_summary(decision: Any) -> dict[str, Any] | None:
    if decision is None:
        return None
    provenance = decision.provenance
    degraded_reasons = provenance.get("degraded_reasons", ())
    return {
        "chosen_action": decision.chosen_action.value,
        "terminal_reason": decision.terminal_reason.value,
        "challenger": decision.challenger,
        "challenger_version": decision.challenger_version,
        "policy_version": decision.policy_version,
        "budget_exhausted": decision.budget_exhausted,
        "degraded": decision.degraded,
        "degraded_reasons": list(degraded_reasons),
        "candidates": [
            {
                "action": candidate.action.value,
                "expected_utility": candidate.expected_utility,
                "feasible": candidate.feasible,
                "infeasible_reason": candidate.infeasible_reason,
                "net_gain_over_best_now": candidate.net_gain_over_best_now,
                "estimated_cost_usd": candidate.estimated_cost_usd,
                "estimated_latency_ms": candidate.estimated_latency_ms,
                "challenger": candidate.challenger,
                "challenger_version": candidate.challenger_version,
                "detail": to_jsonable(candidate.detail),
            }
            for candidate in decision.candidates
        ],
        "provenance": to_jsonable(provenance),
    }


def _challenge_summary(challenge: Any) -> dict[str, Any] | None:
    if challenge is None:
        return None
    evidence = challenge.evidence
    failure = challenge.failure
    challenge_result = challenge.challenge_result
    return {
        "challenger": challenge.challenger,
        "challenger_version": challenge.challenger_version,
        "invoked": challenge.invoked,
        "verification_status": (
            None if challenge.verification_status is None else challenge.verification_status.value
        ),
        "verdict": (None if challenge_result is None else challenge_result.verdict.value),
        "verdict_reason": (None if challenge_result is None else challenge_result.reason.value),
        "budget_status": challenge.budget_status.value,
        "planning_cost": {
            "usd": challenge.planning_cost.usd,
            "latency_ms": challenge.planning_cost.latency_ms,
        },
        "actual_cost": (
            None
            if challenge.actual_cost is None
            else {
                "usd": challenge.actual_cost.usd,
                "latency_ms": challenge.actual_cost.latency_ms,
            }
        ),
        "executor_elapsed_ms": challenge.executor_elapsed_ms,
        "verification_latency_ms": challenge.verification_latency_ms,
        "deadline_exceeded": challenge.deadline_exceeded,
        "overspend_usd": challenge.overspend_usd,
        "overspend_ms": challenge.overspend_ms,
        "reservation_id": challenge.reservation_id,
        "reservation_is_open": challenge.reservation_is_open,
        "evidence": _evidence_summary(evidence),
        "failure": (
            None
            if failure is None
            else {
                "code": failure.code.value,
                "message": failure.message,
                "verification_status": failure.verification_status.value,
                "timed_out": failure.timed_out,
                "discarded_verdict": (
                    None if failure.discarded_verdict is None else failure.discarded_verdict.value
                ),
            }
        ),
    }


def _evidence_summary(evidence: Any) -> dict[str, Any] | None:
    if evidence is None:
        return None
    return {
        "challenger": evidence.challenger,
        "status": evidence.status.value,
        "score": evidence.score,
        "score_type": evidence.score_type.value,
        "authoritative": evidence.authoritative,
        "detail": to_jsonable(evidence.detail),
        "cost_usd": evidence.cost_usd,
        "latency_ms": evidence.latency_ms,
    }


def _post_challenge_summary(outcome: Any) -> dict[str, Any] | None:
    if outcome is None:
        return None
    return {
        "action": outcome.action.value,
        "reason": outcome.reason.value,
        "verification_status": outcome.verification_status.value,
        "accept_utility": outcome.accept_utility,
        "abstain_utility": outcome.abstain_utility,
        "acceptance_basis": outcome.acceptance_basis,
        "budget_violation": outcome.budget_violation,
        "budget_violation_usd": outcome.budget_violation_usd,
        "budget_violation_ms": outcome.budget_violation_ms,
        "notes": list(outcome.notes),
        "proof": outcome.proof,
        "verification_authoritative": outcome.verification_authoritative,
        "correctness_claim": outcome.correctness_claim,
    }


def _final_summary(result: AdaptiveEpisodeResult) -> dict[str, Any]:
    return {
        "action": result.action.value,
        "reason": result.reason.value,
        "answer_text": None if result.answer is None else result.answer.text,
        "answer": None if result.answer is None else to_jsonable(result.answer),
        "proof": result.proof,
        "verification_authoritative": result.verification_authoritative,
        "correctness_claim": result.correctness_claim,
        "degraded": result.degraded,
        "degraded_reason": result.degraded_reason,
        "controller_degraded": result.controller_degraded,
        "challenges_used": result.challenges_used,
        "budget_violation": result.budget_violation,
        "budget_violation_usd": result.budget_violation_usd,
        "budget_violation_ms": result.budget_violation_ms,
        "open_reservation_ids": list(result.open_reservation_ids),
    }


def _budget_summary(state: BudgetState, *, provider_mode: str) -> dict[str, Any]:
    provenance = (
        "hard ledger over the configured zero-USD Gemini policy; billing remains disabled"
        if provider_mode == ProviderMode.GEMINI.value
        else "mock fixture accounting; not real billing"
    )
    return {
        "max_usd": state.budget.max_usd,
        "max_ms": state.budget.max_ms,
        "spent_usd": state.spent_usd,
        "spent_ms": state.spent_ms,
        "remaining_usd": state.remaining_usd,
        "remaining_ms": state.remaining_ms,
        "reserved_usd": state.reserved_usd,
        "reserved_ms": state.reserved_ms,
        "open_reservation_ids": list(state.open_reservation_ids),
        "provenance": provenance,
    }
