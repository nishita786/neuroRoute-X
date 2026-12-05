"""Trace events emitted by the real LangGraph episode nodes.

A trace event is produced by the node that actually ran. It is not a fixture and
it is not reconstructed from the final result: node name, status, outgoing
route, duration and a small JSON-safe detail payload are captured at the point
the node returns.

The trace is audit metadata. It never turns checker evidence into proof, and it
never records a decision that the controller did not make.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from types import MappingProxyType
from typing import Any, Mapping

from neuroroute.domain.serialization import to_jsonable
from neuroroute.errors import ValidationError


class TraceStatus(StrEnum):
    """How a node finished, separate from where it routed next."""

    OK = "ok"
    DEGRADED = "degraded"
    ERROR = "error"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _text(value: str, name: str) -> str:
    _require(
        isinstance(value, str) and value.strip() != "",
        f"{name} must be a non-empty string",
    )
    return value


@dataclass(frozen=True, slots=True)
class TraceEvent:
    """One node execution, in graph order.

    ``route`` is the outgoing edge chosen by the node (``decision``,
    ``challenge``, ``finalize`` or ``end``). It is ``None`` only when a node has
    no outgoing route.
    """

    node: str
    status: TraceStatus
    route: str | None
    duration_ms: float
    summary: str
    detail: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))

    def __post_init__(self) -> None:
        _text(self.node, "node")
        _require(isinstance(self.status, TraceStatus), "status must be a TraceStatus")
        _require(
            self.route is None or (isinstance(self.route, str) and self.route.strip() != ""),
            "route must be a non-empty string or None",
        )
        _require(
            isinstance(self.duration_ms, (int, float))
            and not isinstance(self.duration_ms, bool)
            and math.isfinite(float(self.duration_ms))
            and float(self.duration_ms) >= 0.0,
            "duration_ms must be a finite, non-negative number",
        )
        _text(self.summary, "summary")
        _require(isinstance(self.detail, Mapping), "detail must be a mapping")
        object.__setattr__(
            self,
            "detail",
            MappingProxyType(dict(to_jsonable(self.detail))),
        )

    def to_dict(self) -> dict[str, Any]:
        """Return a JSON-safe projection for API and artifact payloads."""

        return {
            "node": self.node,
            "status": self.status.value,
            "route": self.route,
            "duration_ms": self.duration_ms,
            "summary": self.summary,
            "detail": to_jsonable(self.detail),
        }


__all__ = ["TraceEvent", "TraceStatus"]
