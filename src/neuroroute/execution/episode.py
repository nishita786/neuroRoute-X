"""Single-challenge adaptive episode coordinator (Phase 3.2).

This module wires the pieces together for exactly one episode:

1. generate the initial answer through the existing execution orchestrator;
2. ask the adaptive controller **once** what to do next;
3. if it selects a challenge, resolve that challenger in the static registry and
   run it once through the challenge executor;
4. apply the post-challenge policy and return an auditable result.

What it deliberately does **not** do:

- it never asks the controller a second time (no second adaptive decision);
- it never runs more than one challenge per episode;
- it never repairs, escalates, retries a challenge, or learns from the outcome;
- it never converts checker evidence into a success rate or a correctness claim;
- it never executes candidate code, and it never wraps the challenge executor in
  a second timeout.

A challenge-layer failure is *not* evidence. If the verifier times out, errors,
or cannot run, the post-challenge policy falls back to the baseline
accept-versus-abstain comparison and the episode is marked degraded. A PASS is
recorded as a checker pass — authoritative only when the executor's projector
is configured with the trusted-exact set — and never as formal proof.

Budget accounting stays all-or-nothing: the ledger state carried by the initial
generation is handed to the challenge executor, and the final ledger is whatever
the last step accepted. A refused reconciliation leaves the reservation open and
is surfaced as ``budget_violation`` plus ``open_reservation_ids``; it is never
rounded away.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import StrEnum
from types import MappingProxyType
from typing import Any

from neuroroute.challengers.base import VerificationContext
from neuroroute.challengers.registry import (
    PLANNING_ESTIMATE_VERSION,
    ChallengeAvailability,
    ChallengerRegistry,
    RegisteredChallenger,
    default_registry,
)
from neuroroute.controller.adaptive import (
    AdaptiveAction,
    AdaptiveDecision,
    AdaptivePolicy,
    AdaptiveRequest,
    ChallengeOption,
    decide_adaptive,
)
from neuroroute.controller.budget import BudgetState
from neuroroute.controller.post_challenge import (
    PostChallengeAction,
    PostChallengeOutcome,
    PostChallengeReason,
    apply_post_challenge,
)
from neuroroute.domain.enums import EvidenceStatus, TaskType
from neuroroute.domain.models import Answer, CostEstimate, EvidenceItem, RateEstimate
from neuroroute.errors import ValidationError
from neuroroute.execution.challenge import (
    ChallengeBudgetStatus,
    ChallengeExecutionResult,
    ChallengeExecutor,
)
from neuroroute.execution.orchestrator import ExecutionOrchestrator
from neuroroute.execution.results import ExecutionResult, ExecutionStatus
from neuroroute.providers.base import InitialAnswerRequest

#: This coordinator is scoped to one challenge per episode by design.
MAX_CHALLENGES_PER_EPISODE = 1

#: Bumped when the coordinator's wiring changes in a way that alters decisions.
EPISODE_COORDINATOR_VERSION = "phase3.2-single-challenge-v1"

#: Stable reason recorded when the initial generation did not succeed.
DEGRADED_INITIAL_FAILURE = "initial_generation_failed"

#: Stable reason recorded when the initial generation overspent its budget.
DEGRADED_INITIAL_OVERSPEND = "initial_generation_cost_overspend"


class EpisodeAction(StrEnum):
    """The only two things an episode can return: an answer or nothing."""

    ACCEPT = "accept"
    ABSTAIN = "abstain"


class EpisodeReason(StrEnum):
    """Auditable reason for the episode's final action.

    The four post-challenge reasons mirror :class:`PostChallengeReason`; the two
    ``*_NO_CHALLENGE`` reasons mean the controller saw no worthwhile challenge and
    none was attempted.
    """

    ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS = "accept_non_authoritative_checker_pass"
    ACCEPT_AUTHORITATIVE_CHECKER_PASS = "accept_authoritative_checker_pass"
    ABSTAIN_CONTRADICTED_BY_CHALLENGE = "abstain_contradicted_by_challenge"
    ABSTAIN_AUTHORITATIVELY_CONTRADICTED = "abstain_authoritatively_contradicted"
    ACCEPT_BASELINE_FALLBACK = "accept_baseline_fallback"
    ABSTAIN_BASELINE_FALLBACK = "abstain_baseline_fallback"
    ACCEPT_NO_CHALLENGE = "accept_no_challenge"
    ABSTAIN_NO_CHALLENGE = "abstain_no_challenge"
    DEGRADED_INITIAL_FAILURE = "degraded_initial_generation_failed"
    DEGRADED_INITIAL_OVERSPEND = "degraded_initial_generation_cost_overspend"


_POST_CHALLENGE_REASONS: Mapping[PostChallengeReason, EpisodeReason] = MappingProxyType(
    {
        PostChallengeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS: (
            EpisodeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS
        ),
        PostChallengeReason.ACCEPT_AUTHORITATIVE_CHECKER_PASS: (
            EpisodeReason.ACCEPT_AUTHORITATIVE_CHECKER_PASS
        ),
        PostChallengeReason.ABSTAIN_CONTRADICTED_BY_CHALLENGE: (
            EpisodeReason.ABSTAIN_CONTRADICTED_BY_CHALLENGE
        ),
        PostChallengeReason.ABSTAIN_AUTHORITATIVELY_CONTRADICTED: (
            EpisodeReason.ABSTAIN_AUTHORITATIVELY_CONTRADICTED
        ),
        PostChallengeReason.ACCEPT_BASELINE_FALLBACK: EpisodeReason.ACCEPT_BASELINE_FALLBACK,
        PostChallengeReason.ABSTAIN_BASELINE_FALLBACK: EpisodeReason.ABSTAIN_BASELINE_FALLBACK,
    }
)


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _text(value: str, name: str) -> str:
    _require(isinstance(value, str) and value.strip() != "", f"{name} must be a non-empty string")
    return value


def _json_safe(value: Any, name: str) -> Any:
    """Validate and freeze provenance to JSON-safe, immutable values."""

    if value is None or isinstance(value, bool):
        return value
    if type(value) is str:
        return value
    if type(value) is int:
        return value
    if type(value) is float:
        if not math.isfinite(value):
            raise ValidationError(f"{name} must be a finite number")
        return value
    if isinstance(value, Mapping):
        frozen: dict[str, Any] = {}
        for key, item in value.items():
            if type(key) is not str:
                raise ValidationError(f"{name} keys must be strings")
            frozen[key] = _json_safe(item, f"{name}.{key}")
        return MappingProxyType(frozen)
    if type(value) in (list, tuple):
        return tuple(_json_safe(item, f"{name}[{index}]") for index, item in enumerate(value))
    raise ValidationError(f"{name} is not a JSON-safe value: {type(value).__name__}")


def _mapping(value: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    _require(isinstance(value, Mapping), f"{name} must be a mapping")
    return _json_safe(dict(value), name)


@dataclass(frozen=True, slots=True)
class AdaptiveEpisodeResult:
    """Everything an episode did, in one auditable record.

    ``answer`` is present iff the episode accepted. ``decision`` is present
    whenever the adaptive controller actually ran, which is only after a
    successful initial generation. ``challenge`` and ``post_challenge`` are
    present iff a challenge was executed.
    """

    episode_id: str
    task_type: TaskType
    action: EpisodeAction
    reason: EpisodeReason
    initial: ExecutionResult
    budget: BudgetState
    answer: Answer | None = None
    decision: AdaptiveDecision | None = None
    challenge: ChallengeExecutionResult | None = None
    post_challenge: PostChallengeOutcome | None = None
    challenges_used: int = 0
    budget_violation: bool = False
    budget_violation_usd: float = 0.0
    budget_violation_ms: int = 0
    open_reservation_ids: tuple[str, ...] = ()
    degraded: bool = False
    degraded_reason: str | None = None
    controller_degraded: bool = False
    provenance: Mapping[str, Any] = MappingProxyType({})
    proof: bool = False
    verification_authoritative: bool = False
    correctness_claim: str | None = None

    def __post_init__(self) -> None:
        _text(self.episode_id, "episode_id")
        _require(isinstance(self.task_type, TaskType), "task_type must be a TaskType")
        _require(isinstance(self.action, EpisodeAction), "action must be an EpisodeAction")
        _require(isinstance(self.reason, EpisodeReason), "reason must be an EpisodeReason")
        _require(isinstance(self.initial, ExecutionResult), "initial must be an ExecutionResult")
        _require(isinstance(self.budget, BudgetState), "budget must be a BudgetState")
        _require(
            self.answer is None or isinstance(self.answer, Answer),
            "answer must be an Answer or None",
        )
        _require(
            self.decision is None or isinstance(self.decision, AdaptiveDecision),
            "decision must be an AdaptiveDecision or None",
        )
        _require(
            self.challenge is None or isinstance(self.challenge, ChallengeExecutionResult),
            "challenge must be a ChallengeExecutionResult or None",
        )
        _require(
            self.post_challenge is None or isinstance(self.post_challenge, PostChallengeOutcome),
            "post_challenge must be a PostChallengeOutcome or None",
        )
        _require(
            isinstance(self.challenges_used, int)
            and not isinstance(self.challenges_used, bool)
            and 0 <= self.challenges_used <= MAX_CHALLENGES_PER_EPISODE,
            "challenges_used must be 0 or 1",
        )
        _require(isinstance(self.budget_violation, bool), "budget_violation must be bool")
        _require(
            isinstance(self.budget_violation_usd, (int, float))
            and not isinstance(self.budget_violation_usd, bool)
            and self.budget_violation_usd >= 0.0,
            "budget_violation_usd must be a non-negative number",
        )
        _require(
            isinstance(self.budget_violation_ms, int)
            and not isinstance(self.budget_violation_ms, bool)
            and self.budget_violation_ms >= 0,
            "budget_violation_ms must be a non-negative int",
        )
        _require(
            isinstance(self.open_reservation_ids, tuple)
            and all(
                isinstance(rid, str) and rid.strip() != "" for rid in self.open_reservation_ids
            ),
            "open_reservation_ids must be a tuple of non-empty strings",
        )
        _require(isinstance(self.degraded, bool), "degraded must be bool")
        _require(
            self.degraded_reason is None or (isinstance(self.degraded_reason, str)),
            "degraded_reason must be a string or None",
        )
        _require(isinstance(self.controller_degraded, bool), "controller_degraded must be bool")
        object.__setattr__(self, "provenance", _mapping(self.provenance, "provenance"))

        # Honesty fields. They are part of the record, not derived on read, so a
        # serialized episode cannot lose them.
        _require(
            self.proof is False,
            "checker verification is evidence within a supported domain, never formal proof",
        )
        _require(
            isinstance(self.verification_authoritative, bool),
            "verification_authoritative must be a bool",
        )
        if self.post_challenge is None:
            _require(
                self.verification_authoritative is False,
                "without a challenge nothing can be authoritative",
            )
        else:
            _require(
                self.verification_authoritative is self.post_challenge.verification_authoritative,
                "verification_authoritative must match the post-challenge outcome",
            )
        _require(
            self.correctness_claim is None,
            "no calibration artifact exists, so no correctness claim is allowed",
        )

        # The answer is returned iff the episode accepted.
        _require(
            (self.answer is not None) == (self.action is EpisodeAction.ACCEPT),
            "an answer is returned iff the episode accepted",
        )
        # A challenge result exists iff a challenge was counted.
        _require(
            (self.challenge is not None) == (self.challenges_used == 1),
            "challenges_used must equal the number of recorded challenges",
        )
        _require(
            (self.challenge is None) == (self.post_challenge is None),
            "a post-challenge outcome exists iff a challenge ran",
        )
        _require(
            self.degraded == (self.degraded_reason is not None),
            "degraded is exactly the presence of a degraded reason",
        )
        _require(
            self.controller_degraded is (self.decision is not None and self.decision.degraded),
            "controller_degraded must reflect the adaptive decision",
        )

        if self.budget_violation:
            _require(
                self.budget_violation_usd > 0.0 or self.budget_violation_ms > 0,
                "a budget violation must report a positive overage",
            )
        else:
            _require(
                self.budget_violation_usd == 0.0 and self.budget_violation_ms == 0,
                "no budget violation means no overage",
            )

        # Reason consistency: the final action and the recorded reason must agree.
        accept_reasons = {
            EpisodeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS,
            EpisodeReason.ACCEPT_AUTHORITATIVE_CHECKER_PASS,
            EpisodeReason.ACCEPT_BASELINE_FALLBACK,
            EpisodeReason.ACCEPT_NO_CHALLENGE,
            EpisodeReason.DEGRADED_INITIAL_OVERSPEND,
        }
        if self.reason in accept_reasons:
            _require(self.action is EpisodeAction.ACCEPT, "reason does not match ACCEPT")
        else:
            _require(self.action is EpisodeAction.ABSTAIN, "reason does not match ABSTAIN")

        if self.reason in {
            EpisodeReason.ACCEPT_NON_AUTHORITATIVE_CHECKER_PASS,
            EpisodeReason.ACCEPT_AUTHORITATIVE_CHECKER_PASS,
            EpisodeReason.ABSTAIN_CONTRADICTED_BY_CHALLENGE,
            EpisodeReason.ABSTAIN_AUTHORITATIVELY_CONTRADICTED,
            EpisodeReason.ACCEPT_BASELINE_FALLBACK,
            EpisodeReason.ABSTAIN_BASELINE_FALLBACK,
        }:
            _require(self.post_challenge is not None, "this reason requires a challenge")
            assert self.post_challenge is not None
            _require(
                _POST_CHALLENGE_REASONS[self.post_challenge.reason] is self.reason,
                "reason must match the post-challenge policy",
            )
            _require(
                self.post_challenge.action.value == self.action.value,
                "the episode action must match the post-challenge action",
            )
        else:
            _require(
                self.post_challenge is None,
                "this reason must not carry a post-challenge outcome",
            )

        if self.budget_violation:
            challenge_violation = (
                self.post_challenge is not None and self.post_challenge.budget_violation
            )
            _require(
                challenge_violation or self.initial.status is ExecutionStatus.COST_OVERSPEND,
                "a budget violation must come from the initial call or the challenge",
            )
        if self.reason is EpisodeReason.DEGRADED_INITIAL_OVERSPEND:
            _require(
                self.initial.status is ExecutionStatus.COST_OVERSPEND,
                "the initial-overspend reason needs an overspending initial call",
            )
        if self.reason is EpisodeReason.DEGRADED_INITIAL_FAILURE:
            _require(
                self.initial.status
                not in {ExecutionStatus.SUCCESS, ExecutionStatus.COST_OVERSPEND},
                "the initial-failure reason needs a failed initial call",
            )

    @property
    def evidence(self) -> tuple[EvidenceItem, ...]:
        """At most one projected evidence item, for audit only."""

        if self.challenge is None or self.challenge.evidence is None:
            return ()
        return (self.challenge.evidence,)

    @property
    def verification_status(self) -> EvidenceStatus | None:
        if self.challenge is None:
            return None
        if self.challenge.evidence is not None:
            return self.challenge.evidence.status
        if self.challenge.failure is not None:
            return self.challenge.failure.verification_status
        return None


class AdaptiveEpisodeCoordinator:
    """Run one episode: initial answer, one adaptive decision, maybe one challenge.

    Everything is injected: the orchestrator that can call providers, the
    challenge executor, the static challenger registry and the adaptive policy.
    The coordinator itself has no I/O and creates no provider, challenger, or
    registry of its own.
    """

    def __init__(
        self,
        *,
        orchestrator: ExecutionOrchestrator,
        executor: ChallengeExecutor,
        registry: ChallengerRegistry | None = None,
        policy: AdaptivePolicy | None = None,
    ) -> None:
        _require(
            isinstance(orchestrator, ExecutionOrchestrator),
            "orchestrator must be an ExecutionOrchestrator",
        )
        _require(isinstance(executor, ChallengeExecutor), "executor must be a ChallengeExecutor")
        if registry is not None:
            _require(
                isinstance(registry, ChallengerRegistry),
                "registry must be a ChallengerRegistry",
            )
        if policy is not None:
            _require(isinstance(policy, AdaptivePolicy), "policy must be an AdaptivePolicy")

        self._orchestrator = orchestrator
        self._executor = executor
        self._registry = default_registry() if registry is None else registry
        self._policy = AdaptivePolicy() if policy is None else policy

    @property
    def registry(self) -> ChallengerRegistry:
        return self._registry

    @property
    def policy(self) -> AdaptivePolicy:
        return self._policy

    def challenge_options(self, task_type: TaskType) -> tuple[ChallengeOption, ...]:
        """Offers the controller may select, excluding unavailable challengers."""

        _require(isinstance(task_type, TaskType), "task_type must be a TaskType")
        return tuple(
            ChallengeOption(
                challenger=offer.challenger,
                challenger_version=offer.challenger_version,
                cost=offer.planning_cost,
                p_pass_given_correct=offer.p_pass_given_correct,
                p_fail_given_wrong=offer.p_fail_given_wrong,
            )
            for offer in self._registry.available_offers(task_type)
        )

    def validate_inputs(
        self,
        *,
        episode_id: str,
        request: InitialAnswerRequest,
        state: BudgetState,
        estimate: CostEstimate,
        accept_rate: RateEstimate,
        context: VerificationContext,
    ) -> None:
        """Validate the episode inputs exactly once, before any stage runs.

        The graph runner calls this before entering the graph so validation
        ordering matches :meth:`run`; the coordinator calls it internally too.
        """

        _text(episode_id, "episode_id")
        _require(
            isinstance(request, InitialAnswerRequest),
            "request must be an InitialAnswerRequest",
        )
        _require(isinstance(state, BudgetState), "state must be a BudgetState")
        _require(isinstance(estimate, CostEstimate), "estimate must be a CostEstimate")
        _require(isinstance(accept_rate, RateEstimate), "accept_rate must be a RateEstimate")
        _require(
            isinstance(context, VerificationContext),
            "context must be a VerificationContext",
        )
        _require(
            request.task_type is context.task_type,
            "the request and the verification context must share a task type",
        )
        _require(
            request.query == context.query,
            "the verification context must describe the request's query",
        )

    async def initial_stage(
        self,
        *,
        request: InitialAnswerRequest,
        state: BudgetState,
        estimate: CostEstimate,
    ) -> ExecutionResult:
        """Stage 1: execute the existing initial inference exactly once."""

        return await self._orchestrator.generate_initial(
            request,
            state=state,
            estimate=estimate,
        )

    def initial_failure_result(
        self,
        *,
        episode_id: str,
        context: VerificationContext,
        initial: ExecutionResult,
    ) -> AdaptiveEpisodeResult:
        """Build the terminal result when initial inference did not succeed."""

        return self._initial_failure_result(
            episode_id=episode_id,
            context=context,
            initial=initial,
        )

    def successful_initial(
        self,
        *,
        context: VerificationContext,
        initial: ExecutionResult,
    ) -> tuple[Answer, VerificationContext]:
        """Return the real answer and the verification context it implies."""

        assert initial.completion is not None
        assert initial.actual is not None
        answer = initial.completion.as_answer()

        # The completion's finish reason is ground truth; never let a caller
        # quietly verify a truncated answer as if it were complete.
        if (
            context.finish_reason is not None
            and context.finish_reason is not initial.completion.finish_reason
        ):
            raise ValidationError(
                "verification context finish_reason disagrees with the completion"
            )
        verification_context = replace(context, finish_reason=initial.completion.finish_reason)
        return answer, verification_context

    def decision_stage(
        self,
        *,
        initial: ExecutionResult,
        accept_rate: RateEstimate,
        task_type: TaskType,
    ) -> AdaptiveDecision:
        """Stage 2: call the pure adaptive controller exactly once."""

        options = self.challenge_options(task_type)
        return decide_adaptive(
            AdaptiveRequest(
                accept_rate=accept_rate,
                state=initial.budget,
                challenge_options=options,
                evidence=(),
                challenges_used=0,
                policy=self._policy,
            )
        )

    def no_challenge_result(
        self,
        *,
        episode_id: str,
        context: VerificationContext,
        initial: ExecutionResult,
        decision: AdaptiveDecision,
        accept_rate: RateEstimate,
    ) -> AdaptiveEpisodeResult:
        """Build the terminal result when the controller chose accept/abstain."""

        action = (
            EpisodeAction.ACCEPT
            if decision.chosen_action is AdaptiveAction.ACCEPT
            else EpisodeAction.ABSTAIN
        )
        reason = (
            EpisodeReason.ACCEPT_NO_CHALLENGE
            if action is EpisodeAction.ACCEPT
            else EpisodeReason.ABSTAIN_NO_CHALLENGE
        )
        assert initial.completion is not None
        answer = initial.completion.as_answer()
        return AdaptiveEpisodeResult(
            episode_id=episode_id,
            task_type=context.task_type,
            action=action,
            reason=reason,
            initial=initial,
            budget=initial.budget,
            answer=answer if action is EpisodeAction.ACCEPT else None,
            decision=decision,
            challenges_used=0,
            open_reservation_ids=initial.budget.open_reservation_ids,
            controller_degraded=decision.degraded,
            provenance=self._provenance(
                initial=initial,
                decision=decision,
                challenge=None,
                post_challenge=None,
                accept_rate=accept_rate,
            ),
        )

    async def challenge_stage(
        self,
        *,
        decision: AdaptiveDecision,
        answer: Answer,
        verification_context: VerificationContext,
        initial: ExecutionResult,
    ) -> ChallengeExecutionResult:
        """Stage 3: resolve and run at most one challenger, exactly once."""

        registered = self._resolve_decision_challenger(decision, verification_context.task_type)
        return await self._executor.run(
            registered=registered,
            answer=answer,
            context=verification_context,
            state=initial.budget,
        )

    def challenge_result(
        self,
        *,
        episode_id: str,
        context: VerificationContext,
        initial: ExecutionResult,
        decision: AdaptiveDecision,
        challenge: ChallengeExecutionResult,
        accept_rate: RateEstimate,
    ) -> AdaptiveEpisodeResult:
        """Stage 4: apply the post-challenge policy and build the final result."""

        budget_violation = challenge.budget_status is ChallengeBudgetStatus.OVERSPEND
        verification_status = (
            challenge.evidence.status
            if challenge.evidence is not None
            else (
                challenge.failure.verification_status
                if challenge.failure is not None
                else EvidenceStatus.UNAVAILABLE
            )
        )

        post_challenge = apply_post_challenge(
            evidence=challenge.evidence,
            verification_status=verification_status,
            accept_rate=accept_rate,
            policy=self._policy,
            budget_violation=budget_violation,
            budget_violation_usd=challenge.overspend_usd,
            budget_violation_ms=challenge.overspend_ms,
        )

        degraded_reason: str | None = None
        if challenge.failure is not None:
            degraded_reason = f"challenge:{challenge.failure.code.value}"
        elif challenge.budget_status is ChallengeBudgetStatus.OPEN_UNKNOWN_COST:
            # Defensive: the registry admits only known-cost challengers.
            degraded_reason = "challenge:open_unknown_cost"

        action = (
            EpisodeAction.ACCEPT
            if post_challenge.action is PostChallengeAction.ACCEPT
            else EpisodeAction.ABSTAIN
        )

        assert initial.completion is not None
        answer = initial.completion.as_answer()
        return AdaptiveEpisodeResult(
            episode_id=episode_id,
            task_type=context.task_type,
            action=action,
            reason=_POST_CHALLENGE_REASONS[post_challenge.reason],
            initial=initial,
            budget=challenge.budget,
            answer=answer if action is EpisodeAction.ACCEPT else None,
            decision=decision,
            challenge=challenge,
            post_challenge=post_challenge,
            challenges_used=1,
            budget_violation=budget_violation,
            budget_violation_usd=challenge.overspend_usd,
            budget_violation_ms=challenge.overspend_ms,
            open_reservation_ids=challenge.budget.open_reservation_ids,
            degraded=degraded_reason is not None,
            degraded_reason=degraded_reason,
            controller_degraded=decision.degraded,
            verification_authoritative=post_challenge.verification_authoritative,
            provenance=self._provenance(
                initial=initial,
                decision=decision,
                challenge=challenge,
                post_challenge=post_challenge,
                accept_rate=accept_rate,
            ),
        )

    async def run(
        self,
        *,
        episode_id: str,
        request: InitialAnswerRequest,
        state: BudgetState,
        estimate: CostEstimate,
        accept_rate: RateEstimate,
        context: VerificationContext,
    ) -> AdaptiveEpisodeResult:
        """Execute one episode. Pure control flow over injected components.

        ``decide_adaptive`` is called exactly once, and only after a successful
        initial generation. At most one challenge is executed, and the challenge
        executor is awaited directly (no extra timeout wrapper here).
        """

        self.validate_inputs(
            episode_id=episode_id,
            request=request,
            state=state,
            estimate=estimate,
            accept_rate=accept_rate,
            context=context,
        )

        initial = await self.initial_stage(
            request=request,
            state=state,
            estimate=estimate,
        )
        if initial.status is not ExecutionStatus.SUCCESS:
            return self.initial_failure_result(
                episode_id=episode_id,
                context=context,
                initial=initial,
            )

        answer, verification_context = self.successful_initial(context=context, initial=initial)
        decision = self.decision_stage(
            initial=initial,
            accept_rate=accept_rate,
            task_type=context.task_type,
        )
        if decision.chosen_action is not AdaptiveAction.CHALLENGE:
            return self.no_challenge_result(
                episode_id=episode_id,
                context=context,
                initial=initial,
                decision=decision,
                accept_rate=accept_rate,
            )

        challenge = await self.challenge_stage(
            decision=decision,
            answer=answer,
            verification_context=verification_context,
            initial=initial,
        )
        return self.challenge_result(
            episode_id=episode_id,
            context=context,
            initial=initial,
            decision=decision,
            challenge=challenge,
            accept_rate=accept_rate,
        )

    def _resolve_decision_challenger(
        self,
        decision: AdaptiveDecision,
        task_type: TaskType,
    ) -> RegisteredChallenger:
        """Resolve the controller's choice in the static registry.

        The decision only names an identity. This method proves that the identity
        is registered, available, and offered for the task type before anything
        runs, so a tampered decision cannot reach an unregistered verifier.
        """

        assert decision.challenger is not None
        assert decision.challenger_version is not None
        registered = self._registry.resolve(decision.challenger, decision.challenger_version)
        _require(
            registered.offer.availability is ChallengeAvailability.AVAILABLE,
            "the controller selected an unavailable challenger",
        )
        _require(
            registered.offer.task_type is task_type,
            "the controller selected a challenger for a different task type",
        )
        offered = {option.identity for option in self.challenge_options(task_type)}
        _require(
            registered.identity in offered,
            "the controller selected a challenger that was not offered",
        )
        return registered

    def _initial_failure_result(
        self,
        *,
        episode_id: str,
        context: VerificationContext,
        initial: ExecutionResult,
    ) -> AdaptiveEpisodeResult:
        """No answer, so no decision and no challenge. Fail honestly."""

        overspent = initial.status is ExecutionStatus.COST_OVERSPEND
        answer = None
        overspend_usd = 0.0
        overspend_ms = 0
        if overspent and initial.completion is not None:
            # The work happened, so the answer is real; the ledger is not.
            answer = initial.completion.as_answer()
        if overspent and initial.actual is not None:
            overspend_usd = max(0.0, initial.actual.usd - initial.budget.budget.max_usd)
            overspend_ms = max(0, initial.actual.latency_ms - initial.budget.budget.max_ms)

        return AdaptiveEpisodeResult(
            episode_id=episode_id,
            task_type=context.task_type,
            action=EpisodeAction.ACCEPT if answer is not None else EpisodeAction.ABSTAIN,
            reason=(
                EpisodeReason.DEGRADED_INITIAL_OVERSPEND
                if overspent
                else EpisodeReason.DEGRADED_INITIAL_FAILURE
            ),
            initial=initial,
            budget=initial.budget,
            answer=answer,
            decision=None,
            challenges_used=0,
            budget_violation=overspent,
            budget_violation_usd=overspend_usd,
            budget_violation_ms=overspend_ms,
            open_reservation_ids=initial.budget.open_reservation_ids,
            degraded=True,
            degraded_reason=(DEGRADED_INITIAL_OVERSPEND if overspent else DEGRADED_INITIAL_FAILURE),
            controller_degraded=False,
            provenance={
                "coordinator_version": EPISODE_COORDINATOR_VERSION,
                "planning_estimate_version": PLANNING_ESTIMATE_VERSION,
                "initial_status": initial.status.value,
                "initial_failure_code": (
                    None if initial.failure is None else initial.failure.code.value
                ),
                "decision_skipped": "initial_generation_did_not_succeed",
                "claims_proof": False,
                "correctness_claim": None,
            },
        )

    def _provenance(
        self,
        *,
        initial: ExecutionResult,
        decision: AdaptiveDecision,
        challenge: ChallengeExecutionResult | None,
        post_challenge: PostChallengeOutcome | None,
        accept_rate: RateEstimate,
    ) -> Mapping[str, Any]:
        return {
            "coordinator_version": EPISODE_COORDINATOR_VERSION,
            "planning_estimate_version": PLANNING_ESTIMATE_VERSION,
            "policy_version": decision.policy_version,
            "accept_rate": {
                "success_rate": accept_rate.success_rate,
                "rate_type": accept_rate.rate_type.value,
                "calibration_status": accept_rate.calibration_status.value,
                "sample_size": accept_rate.sample_size,
                "note": accept_rate.note,
            },
            "initial_status": initial.status.value,
            "initial_actual_usd": None if initial.actual is None else initial.actual.usd,
            "initial_actual_ms": None if initial.actual is None else initial.actual.latency_ms,
            "decision": {
                "chosen_action": decision.chosen_action.value,
                "terminal_reason": decision.terminal_reason.value,
                "degraded": decision.degraded,
                "degraded_reasons": tuple(decision.provenance.get("degraded_reasons", ())),
                "challenger": decision.challenger,
                "challenger_version": decision.challenger_version,
            },
            "challenge": None
            if challenge is None
            else {
                "challenger": challenge.challenger,
                "challenger_version": challenge.challenger_version,
                "budget_status": challenge.budget_status.value,
                "deadline_exceeded": challenge.deadline_exceeded,
                "failure_code": None if challenge.failure is None else challenge.failure.code.value,
                "actual_usd": None if challenge.actual_cost is None else challenge.actual_cost.usd,
                "actual_ms": (
                    None if challenge.actual_cost is None else challenge.actual_cost.latency_ms
                ),
            },
            "post_challenge": None
            if post_challenge is None
            else {
                "action": post_challenge.action.value,
                "reason": post_challenge.reason.value,
                "acceptance_basis": post_challenge.acceptance_basis,
                "verification_status": post_challenge.verification_status.value,
                "verification_authoritative": post_challenge.verification_authoritative,
                "budget_violation": post_challenge.budget_violation,
                "notes": post_challenge.notes,
            },
            "evidence_authoritative": (
                post_challenge.verification_authoritative if post_challenge is not None else False
            ),
            "claims_proof": False,
            "correctness_claim": None,
        }


__all__ = [
    "DEGRADED_INITIAL_FAILURE",
    "DEGRADED_INITIAL_OVERSPEND",
    "EPISODE_COORDINATOR_VERSION",
    "MAX_CHALLENGES_PER_EPISODE",
    "AdaptiveEpisodeCoordinator",
    "AdaptiveEpisodeResult",
    "EpisodeAction",
    "EpisodeReason",
]
