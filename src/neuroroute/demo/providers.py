"""Provider selection for the local demo (Phase 9).

The demo defaults to the deterministic scripted mock. Gemini is opt-in per run
and never falls back to mock: a configured Gemini failure is surfaced as a
failure. This module is the only demo module that knows about the Gemini SDK,
the API-key variable, or the pinned free-tier pricing. The SDK is imported
lazily, so importing the demo never requires ``google-genai``.

Key handling:

1. the process environment wins;
2. a local gitignored ``.env`` is a fallback;
3. the value is passed only to the adapter and is never logged, serialized, or
   included in an error message.

No live call is made by importing this module or by the automated tests.
"""

from __future__ import annotations

import importlib.metadata
import os
from collections.abc import Mapping
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

from neuroroute.domain.enums import ModelTier, ProviderFailureKind
from neuroroute.domain.models import ModelRef
from neuroroute.errors import ProviderError, ValidationError
from neuroroute.providers.base import (
    Completion,
    EscalationRequest,
    RepairRequest,
)
from neuroroute.providers.gemini import (
    PROVIDER_NAME,
    GeminiPricing,
    build_initial_provider,
)

PROVIDER_ENV = "NEUROROUTE_PROVIDER"
DEFAULT_PROVIDER = "mock"
GEMINI_API_KEY_ENV = "GEMINI_API_KEY"
GEMINI_SDK_DISTRIBUTION = "google-genai"
DEFAULT_DOTENV_NAME = ".env"

GEMINI_MODEL_ID = "gemini-3.1-flash-lite"
GEMINI_MODEL = ModelRef(name=GEMINI_MODEL_ID, tier=ModelTier.BASE)

#: The audited Phase 2.2b free-tier configuration. Free-tier pricing must be
#: exactly zero; this is an application-level assertion, not a guarantee that
#: Google will not bill the project. Billing stays disabled on the project.
GEMINI_PRICING = GeminiPricing(
    model_id=GEMINI_MODEL_ID,
    free_tier=True,
    input_usd_per_million=0.0,
    output_usd_per_million=0.0,
    as_of="2026-12-02",
    source="Phase 2.2b audited free-tier configuration",
    verified_at="2026-12-02",
)

#: A real call needs more wall clock than the mock path. The adapter timeout is
#: the inner bound; the orchestrator and episode bounds sit outside it.
GEMINI_ADAPTER_TIMEOUT_S = 20.0
GEMINI_ORCHESTRATOR_TIMEOUT_S = 25.0
GEMINI_EPISODE_TIMEOUT_S = 35.0
GEMINI_CHALLENGE_TIMEOUT_S = 1.0

#: Zero-USD policy guard. It is not a billing check: any measured nonzero
#: provider cost is recorded as an overspend instead of being clamped.
GEMINI_BUDGET_USD = 0.0
GEMINI_BUDGET_MS = 30_000
GEMINI_ESTIMATE_USD = 0.0
GEMINI_ESTIMATE_MS = 10_000


class ProviderMode(StrEnum):
    """Selectable demo inference providers."""

    MOCK = "mock"
    GEMINI = "gemini"


class ProviderConfigurationError(Exception):
    """A provider was selected but cannot be constructed safely.

    The message is user-facing and value-free: it never contains an API key,
    header, or raw SDK text.
    """

    def __init__(self, message: str, *, code: str = "provider_not_configured") -> None:
        if not isinstance(message, str) or not message.strip():
            raise ValidationError("provider configuration error message must be non-empty")
        if not isinstance(code, str) or not code.strip():
            raise ValidationError("provider configuration error code must be non-empty")
        super().__init__(message)
        self.status_code = 503
        self.code = code


def parse_provider(value: str | ProviderMode) -> str:
    """Return a validated provider mode string."""

    if isinstance(value, ProviderMode):
        return value.value
    if not isinstance(value, str) or value.strip() == "":
        raise ValidationError("provider must be 'mock' or 'gemini'")
    normalized = value.strip().lower()
    if normalized not in {mode.value for mode in ProviderMode}:
        raise ValidationError(f"unsupported provider: {value!r}; expected 'mock' or 'gemini'")
    return normalized


def default_dotenv_path() -> Path:
    """Return the repository-root ``.env`` path used as a key fallback."""

    return Path(__file__).resolve().parents[3] / DEFAULT_DOTENV_NAME


def read_dotenv(path: Path | None = None) -> dict[str, str]:
    """Parse a minimal ``KEY=VALUE`` file without expanding variables.

    Comments, blank lines, an optional ``export`` prefix, and matching single or
    double quotes are supported. A missing file yields an empty mapping. Values
    are returned to the caller only; they are never logged here.
    """

    dotenv = default_dotenv_path() if path is None else Path(path)
    if not dotenv.is_file():
        return {}
    values: dict[str, str] = {}
    try:
        lines = dotenv.read_text(encoding="utf-8").splitlines()
    except OSError:
        return {}
    for line in lines:
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped[len("export ") :].lstrip()
        if "=" not in stripped:
            continue
        key, _, value = stripped.partition("=")
        key = key.strip()
        if not key:
            continue
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def _key_from_mapping(source: Mapping[str, str]) -> str | None:
    value = source.get(GEMINI_API_KEY_ENV)
    if isinstance(value, str) and value.strip() != "":
        return value
    return None


def resolve_api_key(
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> str:
    """Resolve ``GEMINI_API_KEY`` from the environment, then ``.env``.

    The returned value is the only place the key exists in this module. It is
    never logged and never included in an exception.
    """

    environment = os.environ if env is None else env
    key = _key_from_mapping(environment)
    if key is not None:
        return key
    key = _key_from_mapping(read_dotenv(dotenv_path))
    if key is not None:
        return key
    raise ProviderConfigurationError("GEMINI_API_KEY is not set in the process environment or .env")


def sdk_installed() -> bool:
    """Return whether the optional ``google-genai`` distribution is installed.

    Distribution metadata is used instead of importing ``google.genai`` so the
    check has no SDK import side effect.
    """

    try:
        importlib.metadata.version(GEMINI_SDK_DISTRIBUTION)
    except importlib.metadata.PackageNotFoundError:
        return False
    return True


def _key_present(
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> bool:
    environment = os.environ if env is None else env
    if _key_from_mapping(environment) is not None:
        return True
    return _key_from_mapping(read_dotenv(dotenv_path)) is not None


def gemini_availability(
    *,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> dict[str, Any]:
    """Describe whether Gemini *could* be selected, without claiming it works.

    ``configured`` means the SDK is installed and a key is present. It does not
    prove quota, model access, or successful inference.
    """

    installed = sdk_installed()
    key_present = _key_present(env=env, dotenv_path=dotenv_path)
    reason: str | None = None
    if not installed:
        reason = "gemini_sdk_missing"
    elif not key_present:
        reason = "gemini_api_key_missing"
    configured = installed and key_present
    return {
        "mode": ProviderMode.GEMINI.value,
        "configured": configured,
        "available": configured,
        "reason": reason,
        "sdk_installed": installed,
        "api_key_present": key_present,
        "model": GEMINI_MODEL_ID,
        "tier": GEMINI_MODEL.tier.value,
        "free_tier": GEMINI_PRICING.free_tier,
        "billing_enabled": False,
    }


def build_gemini_initial_provider(
    *,
    api_key: str | None = None,
    client: Any | None = None,
    request_timeout_s: float = GEMINI_ADAPTER_TIMEOUT_S,
    env: Mapping[str, str] | None = None,
    dotenv_path: Path | None = None,
) -> Any:
    """Build the pinned BASE-tier Gemini initial provider.

    Tests inject a fake ``client``; production resolves the key from the
    environment and then ``.env``. Repair and escalation are deliberately not
    built here because the demo episode never calls them.
    """

    if client is None:
        if not sdk_installed():
            raise ProviderConfigurationError(
                "the optional google-genai SDK is not installed; "
                "install it with: pip install -e '.[gemini]'",
                code="provider_sdk_missing",
            )
        if api_key is None:
            api_key = resolve_api_key(env=env, dotenv_path=dotenv_path)
        try:
            return build_initial_provider(
                model=GEMINI_MODEL,
                pricing=GEMINI_PRICING,
                api_key=api_key,
                request_timeout_s=request_timeout_s,
            )
        except ImportError:
            raise ProviderConfigurationError(
                "the optional google-genai SDK is not installed; "
                "install it with: pip install -e '.[gemini]'",
                code="provider_sdk_missing",
            ) from None
    return build_initial_provider(
        model=GEMINI_MODEL,
        pricing=GEMINI_PRICING,
        client=client,
        request_timeout_s=request_timeout_s,
    )


class UnavailableRepairProvider:
    """Inert repair provider.

    The Phase 9 episode never repairs. If a future path calls this provider it
    fails loudly instead of inventing an answer.
    """

    async def repair(self, request: RepairRequest) -> Completion:
        raise ProviderError(
            "Gemini repair is not wired into the demo",
            provider=PROVIDER_NAME,
            model=GEMINI_MODEL_ID,
            kind=ProviderFailureKind.UNAVAILABLE,
        )


class UnavailableEscalationProvider:
    """Inert escalation provider.

    STRONG Gemini remains unverified, so the demo must never escalate.
    """

    async def escalate(self, request: EscalationRequest) -> Completion:
        raise ProviderError(
            "Gemini escalation is not wired into the demo",
            provider=PROVIDER_NAME,
            model=GEMINI_MODEL_ID,
            kind=ProviderFailureKind.UNAVAILABLE,
        )


@dataclass(frozen=True, slots=True)
class GeminiRunSpec:
    """Static values used to run one Gemini-backed demo episode."""

    mode: str = ProviderMode.GEMINI.value
    provider_name: str = PROVIDER_NAME
    model: ModelRef = GEMINI_MODEL
    budget_usd: float = GEMINI_BUDGET_USD
    budget_ms: int = GEMINI_BUDGET_MS
    estimate_usd: float = GEMINI_ESTIMATE_USD
    estimate_ms: int = GEMINI_ESTIMATE_MS
    adapter_timeout_s: float = GEMINI_ADAPTER_TIMEOUT_S
    orchestrator_timeout_s: float = GEMINI_ORCHESTRATOR_TIMEOUT_S
    episode_timeout_s: float = GEMINI_EPISODE_TIMEOUT_S
    challenge_timeout_s: float = GEMINI_CHALLENGE_TIMEOUT_S
    free_tier: bool | None = True


GEMINI_RUN_SPEC = GeminiRunSpec()


__all__ = [
    "DEFAULT_DOTENV_NAME",
    "DEFAULT_PROVIDER",
    "GEMINI_ADAPTER_TIMEOUT_S",
    "GEMINI_API_KEY_ENV",
    "GEMINI_BUDGET_MS",
    "GEMINI_BUDGET_USD",
    "GEMINI_CHALLENGE_TIMEOUT_S",
    "GEMINI_EPISODE_TIMEOUT_S",
    "GEMINI_ESTIMATE_MS",
    "GEMINI_ESTIMATE_USD",
    "GEMINI_MODEL",
    "GEMINI_MODEL_ID",
    "GEMINI_ORCHESTRATOR_TIMEOUT_S",
    "GEMINI_PRICING",
    "GEMINI_RUN_SPEC",
    "GeminiRunSpec",
    "PROVIDER_ENV",
    "ProviderConfigurationError",
    "ProviderMode",
    "UnavailableEscalationProvider",
    "UnavailableRepairProvider",
    "build_gemini_initial_provider",
    "default_dotenv_path",
    "gemini_availability",
    "parse_provider",
    "read_dotenv",
    "resolve_api_key",
    "sdk_installed",
]
