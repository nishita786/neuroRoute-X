"""JSON projection for persisted records.

The JSONL store (Phase 5) must be able to read records written today. Enums
become their string values and dataclasses become plain mappings; anything
unknown fails loudly rather than being silently stringified.
"""

from __future__ import annotations

import dataclasses
import json
from enum import Enum
from typing import Any, Mapping

from neuroroute.errors import ValidationError


def to_jsonable(value: Any) -> Any:
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        return {f.name: to_jsonable(getattr(value, f.name)) for f in dataclasses.fields(value)}
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise ValidationError(f"cannot serialize value of type {type(value).__name__}")


def dumps(value: Any) -> str:
    """Canonical JSON: sorted keys, no NaN/Infinity."""

    return json.dumps(to_jsonable(value), sort_keys=True, allow_nan=False)
