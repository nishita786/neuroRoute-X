"""Independent verification engine (Phase 2.3 foundation, Phase 3.2 registry).

The package produces structured verification outcomes for one answer. It is
stdlib-only, performs no I/O, makes no model calls, and executes no candidate
code. It imports nothing from the controller, the execution layer, or the
provider adapters; the controller-facing ``ChallengeOption`` is assembled by the
execution layer from the static offers exposed here.

Phase 3.2 adds the registry-owned evidence projection. The default
``TRUSTED_CHECKERS`` set ships empty, so default-projected evidence is
non-authoritative. Phase 10 adds explicit trust levels and an opt-in
trusted-exact projector profile for deterministic exact arithmetic checkers.
"""

from __future__ import annotations

from neuroroute.challengers.base import (
    DETAIL_ALLOWLIST,
    Challenger,
    ChallengeResult,
    VerificationContext,
    VerificationReason,
    VerificationVerdict,
)
from neuroroute.challengers.code import CodeChallenger
from neuroroute.challengers.math import MathChallenger
from neuroroute.challengers.registry import (
    ADMITTED_COST_BASES,
    COST_BASIS_LOCAL_NO_MARGINAL_API_COST,
    EXACT_EXPECTED_CHECKER,
    EXACT_EXPECTED_CHECKER_VERSION,
    LATENCY_BASIS_CONFIGURED_PROVISIONAL,
    LATENCY_BASIS_UNSPECIFIED_ZERO,
    PLANNING_ESTIMATE_VERSION,
    TRUSTED_CHECKERS,
    TRUSTED_EXACT_CHECKERS,
    ChallengeAvailability,
    ChallengeOffer,
    ChallengeOfferStatus,
    ChallengerRegistry,
    CheckerTrustLevel,
    EvidenceProjector,
    RegisteredChallenger,
    default_registry,
    project_evidence,
    project_trusted_evidence,
    trust_level_for,
    trusted_evidence_projector,
)

__all__ = [
    "ADMITTED_COST_BASES",
    "COST_BASIS_LOCAL_NO_MARGINAL_API_COST",
    "DETAIL_ALLOWLIST",
    "EXACT_EXPECTED_CHECKER",
    "EXACT_EXPECTED_CHECKER_VERSION",
    "LATENCY_BASIS_CONFIGURED_PROVISIONAL",
    "LATENCY_BASIS_UNSPECIFIED_ZERO",
    "PLANNING_ESTIMATE_VERSION",
    "TRUSTED_CHECKERS",
    "TRUSTED_EXACT_CHECKERS",
    "ChallengeAvailability",
    "ChallengeOffer",
    "ChallengeOfferStatus",
    "ChallengeResult",
    "Challenger",
    "ChallengerRegistry",
    "CheckerTrustLevel",
    "CodeChallenger",
    "EvidenceProjector",
    "MathChallenger",
    "RegisteredChallenger",
    "VerificationContext",
    "VerificationReason",
    "VerificationVerdict",
    "default_registry",
    "project_evidence",
    "project_trusted_evidence",
    "trust_level_for",
    "trusted_evidence_projector",
]
