"""Provider contracts for initial generation, repair and escalation.

The execution layer talks to three narrow async interfaces rather than one
generic ``generate(prompt)`` method. The split makes the intent of each call
explicit and lets tests inject one deterministic implementation per action.

All implementations must:

1. return a :class:`Completion` on success;
2. raise :class:`neuroroute.errors.ProviderError` for expected failures
   (timeout, unavailable endpoint, invalid output, rate limit);
3. never invent a model identity, token count, latency or price.

No adapter is implemented in Phase 2.1. Only deterministic mocks exist, and
they are structurally marked as mocks (see ``providers/fake.py``).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from neuroroute.domain.enums import AnswerStage, FinishReason, TaskType
from neuroroute.domain.models import Answer, ModelRef
from neuroroute.errors import ValidationError


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _require_text(value: str, name: str) -> None:
    _require(isinstance(value, str) and value.strip() != "", f"{name} must be a non-empty string")


def _non_negative_int(value: int, name: str) -> None:
    _require(
        isinstance(value, int) and not isinstance(value, bool),
        f"{name} must be int",
    )
    _require(value >= 0, f"{name} must be >= 0")


def _non_negative_float(value: float, name: str) -> None:
    _require(
        isinstance(value, (int, float)) and not isinstance(value, bool),
        f"{name} must be numeric",
    )
    _require(math.isfinite(float(value)), f"{name} must be finite")
    _require(float(value) >= 0.0, f"{name} must be >= 0")


@dataclass(frozen=True, slots=True)
class Completion:
    """One provider result with its measured accounting.

    ``text`` may be empty only so the execution layer can detect and classify
    an invalid provider output instead of failing at construction. A successful
    execution result never carries an empty completion.
    """

    text: str
    model: ModelRef
    stage: AnswerStage
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
    cost_usd: float = 0.0
    finish_reason: FinishReason = FinishReason.STOP

    def __post_init__(self) -> None:
        _require(isinstance(self.text, str), "completion text must be a string")
        _require(isinstance(self.model, ModelRef), "completion model must be a ModelRef")
        _require(isinstance(self.stage, AnswerStage), "completion stage must be an AnswerStage")
        _non_negative_int(self.tokens_in, "tokens_in")
        _non_negative_int(self.tokens_out, "tokens_out")
        _non_negative_int(self.latency_ms, "latency_ms")
        _non_negative_float(self.cost_usd, "cost_usd")
        _require(
            isinstance(self.finish_reason, FinishReason),
            "finish_reason must be a FinishReason",
        )

    def as_answer(self) -> Answer:
        """Project the completion onto the domain ``Answer`` record."""

        return Answer(
            text=self.text,
            model=self.model,
            stage=self.stage,
            tokens_in=self.tokens_in,
            tokens_out=self.tokens_out,
            latency_ms=self.latency_ms,
            cost_usd=self.cost_usd,
        )


@dataclass(frozen=True, slots=True)
class InitialAnswerRequest:
    """Request for the first answer to a task."""

    query: str
    task_type: TaskType

    def __post_init__(self) -> None:
        _require_text(self.query, "query")
        _require(isinstance(self.task_type, TaskType), "task_type must be a TaskType")


@dataclass(frozen=True, slots=True)
class RepairRequest:
    """Request to revise an existing answer using a specific critique.

    ``critique`` is the verifier evidence that motivated the repair (for
    example a failing assertion or a symbolic counterexample). A repair without
    a concrete critique is not a repair; it is a resample, so the field is
    required.
    """

    query: str
    task_type: TaskType
    prior: Answer
    critique: str

    def __post_init__(self) -> None:
        _require_text(self.query, "query")
        _require(isinstance(self.task_type, TaskType), "task_type must be a TaskType")
        _require(isinstance(self.prior, Answer), "prior must be an Answer")
        _require_text(self.critique, "critique")


@dataclass(frozen=True, slots=True)
class EscalationRequest:
    """Request to send a task to a stronger model.

    ``reason`` records why escalation was chosen; it is not model-facing prompt
    text and must not contain credentials or private user data.
    """

    query: str
    task_type: TaskType
    prior: Answer
    reason: str

    def __post_init__(self) -> None:
        _require_text(self.query, "query")
        _require(isinstance(self.task_type, TaskType), "task_type must be a TaskType")
        _require(isinstance(self.prior, Answer), "prior must be an Answer")
        _require_text(self.reason, "reason")


@runtime_checkable
class InitialAnswerProvider(Protocol):
    """Produces the first answer for a request."""

    async def generate(self, request: InitialAnswerRequest) -> Completion:
        """Return a completion or raise ``ProviderError``."""
        ...


@runtime_checkable
class RepairProvider(Protocol):
    """Revises an answer using an explicit critique."""

    async def repair(self, request: RepairRequest) -> Completion:
        """Return a completion or raise ``ProviderError``."""
        ...


@runtime_checkable
class EscalationProvider(Protocol):
    """Answers with a stronger model than the initial provider."""

    async def escalate(self, request: EscalationRequest) -> Completion:
        """Return a completion or raise ``ProviderError``."""
        ...
