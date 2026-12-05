"""Deterministic extraction of a single Python fenced code block.

This module only locates candidate code. It never parses, imports, compiles,
evaluates, or executes the candidate. Raw candidate code must never be placed in
verification result details or error messages.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum

from neuroroute.domain.models import Answer
from neuroroute.errors import ValidationError

_FENCE_RE = re.compile(r"^(?P<indent>[ \t]*)(?P<fence>`{3,}|~{3,})(?P<info>[^\n]*)$")
_SUPPORTED_LANGS = {"python", "py"}


class CodeExtractionStatus(StrEnum):
    EXTRACTED = "extracted"
    AMBIGUOUS = "ambiguous"
    MALFORMED = "malformed"
    NO_CANDIDATE = "no_candidate"


class CodeExtractionReason(StrEnum):
    PYTHON_FENCE = "python_fence"
    NO_CODE_BLOCK = "no_code_block"
    EMPTY_TEXT = "empty_text"
    NON_TEXT_ANSWER = "non_text_answer"
    EMPTY_CODE_BLOCK = "empty_code_block"
    MULTIPLE_CODE_BLOCKS = "multiple_code_blocks"
    MALFORMED_FENCE = "malformed_fence"


_REASON_STATUS = {
    CodeExtractionReason.PYTHON_FENCE: CodeExtractionStatus.EXTRACTED,
    CodeExtractionReason.NO_CODE_BLOCK: CodeExtractionStatus.NO_CANDIDATE,
    CodeExtractionReason.EMPTY_TEXT: CodeExtractionStatus.NO_CANDIDATE,
    CodeExtractionReason.NON_TEXT_ANSWER: CodeExtractionStatus.NO_CANDIDATE,
    CodeExtractionReason.EMPTY_CODE_BLOCK: CodeExtractionStatus.NO_CANDIDATE,
    CodeExtractionReason.MULTIPLE_CODE_BLOCKS: CodeExtractionStatus.AMBIGUOUS,
    CodeExtractionReason.MALFORMED_FENCE: CodeExtractionStatus.MALFORMED,
}


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _normalise_text(text: str) -> str:
    return text.replace("\r\n", "\n").replace("\r", "\n")


def _info_lang(info: str) -> str | None:
    token = info.strip().split()
    if not token:
        return None
    return token[0].lower()


@dataclass(frozen=True, slots=True)
class CodeExtractionResult:
    """Structured outcome of code extraction.

    ``candidate`` contains raw code for internal pipeline use only. It must not
    be copied into :class:`~neuroroute.challengers.base.ChallengeResult` detail.
    """

    status: CodeExtractionStatus
    reason: CodeExtractionReason
    candidate: str | None = None
    candidates_considered: int = 0

    def __post_init__(self) -> None:
        _require(
            isinstance(self.status, CodeExtractionStatus),
            "status must be a CodeExtractionStatus",
        )
        _require(
            isinstance(self.reason, CodeExtractionReason),
            "reason must be a CodeExtractionReason",
        )
        _require(
            _REASON_STATUS[self.reason] is self.status,
            "reason is not valid for status",
        )
        if self.status is CodeExtractionStatus.EXTRACTED:
            _require(
                isinstance(self.candidate, str) and self.candidate.strip() != "",
                "EXTRACTED requires a non-empty candidate",
            )
        else:
            _require(self.candidate is None, "only EXTRACTED results carry a candidate")
        _require(
            isinstance(self.candidates_considered, int)
            and not isinstance(self.candidates_considered, bool)
            and self.candidates_considered >= 0,
            "candidates_considered must be a non-negative int",
        )


def _make(
    status: CodeExtractionStatus,
    reason: CodeExtractionReason,
    *,
    candidate: str | None = None,
    considered: int = 0,
) -> CodeExtractionResult:
    return CodeExtractionResult(
        status=status,
        reason=reason,
        candidate=candidate,
        candidates_considered=considered,
    )


def extract_code_candidate(answer: Answer | str) -> CodeExtractionResult:
    """Extract exactly one supported Python fenced code block.

    Supported fences are ```python or ```py (case-insensitive language tag).
    Ordinary prose is never extracted. Missing/unsupported fences do not count as
    candidates. Malformed fencing is reported as MALFORMED.
    """

    if isinstance(answer, Answer):
        text = answer.text
    elif isinstance(answer, str):
        text = answer
    else:
        return _make(CodeExtractionStatus.NO_CANDIDATE, CodeExtractionReason.NON_TEXT_ANSWER)

    normalised = _normalise_text(text)
    if normalised.strip() == "":
        return _make(CodeExtractionStatus.NO_CANDIDATE, CodeExtractionReason.EMPTY_TEXT)

    lines = normalised.split("\n")
    supported: list[str | None] = []
    malformed = False
    i = 0
    while i < len(lines):
        match = _FENCE_RE.match(lines[i])
        if match is None:
            i += 1
            continue

        fence = match.group("fence")
        info = match.group("info")
        lang = _info_lang(info)
        is_supported = lang in _SUPPORTED_LANGS
        i += 1
        block_lines: list[str] = []
        closed = False
        while i < len(lines):
            close = _FENCE_RE.match(lines[i])
            if close is not None and close.group("fence")[0] == fence[0] and len(
                close.group("fence")
            ) >= len(fence) and close.group("info").strip() == "":
                closed = True
                i += 1
                break
            block_lines.append(lines[i])
            i += 1

        if not closed:
            if is_supported:
                malformed = True
            # An unclosed fence prevents reliable scanning of the rest of the text.
            # Unsupported unclosed fences must not become malformed Python candidates.
            break

        if not is_supported:
            continue

        candidate = "\n".join(block_lines)
        supported.append(candidate if candidate.strip() != "" else None)

    if malformed:
        return _make(CodeExtractionStatus.MALFORMED, CodeExtractionReason.MALFORMED_FENCE)

    if len(supported) > 1:
        return _make(
            CodeExtractionStatus.AMBIGUOUS,
            CodeExtractionReason.MULTIPLE_CODE_BLOCKS,
            considered=len(supported),
        )

    if len(supported) == 1:
        candidate = supported[0]
        if candidate is None:
            return _make(
                CodeExtractionStatus.NO_CANDIDATE,
                CodeExtractionReason.EMPTY_CODE_BLOCK,
                considered=1,
            )
        return _make(
            CodeExtractionStatus.EXTRACTED,
            CodeExtractionReason.PYTHON_FENCE,
            candidate=candidate,
            considered=1,
        )

    return _make(CodeExtractionStatus.NO_CANDIDATE, CodeExtractionReason.NO_CODE_BLOCK)


__all__ = [
    "CodeExtractionReason",
    "CodeExtractionResult",
    "CodeExtractionStatus",
    "extract_code_candidate",
]
