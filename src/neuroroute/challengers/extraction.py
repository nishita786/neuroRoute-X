"""Strict extraction of a candidate arithmetic answer from model text.

This module finds *where* an answer is stated; it does not decide whether the
answer is correct. There is no arithmetic evaluation here, no parsing, and no
model call: grammar and value checking belong to the math checker in the next
step.

Three formats are recognised, in this order of collection:

1. the **last** line of the form ``Answer: <expression>`` (case-insensitive);
   earlier labelled lines are ignored, so they neither add candidates nor serve
   as a fallback when the final label is malformed;
2. balanced ``\\boxed{...}`` spans;
3. the whole trimmed text, when it is exactly one arithmetic-looking expression
   on a single line.

Extraction is deliberately conservative:

- a number embedded in ordinary prose is never extracted;
- two or more *distinct* candidate expressions make the answer ambiguous, and
  no candidate is returned;
- repeated candidates with identical content (whitespace-insensitive) collapse
  into one;
- a malformed marker is reported as such instead of being guessed around.

Precedence when several things are true at once: ambiguity beats extraction,
extraction beats malformed, and malformed beats "nothing found". So a valid
labelled answer is still usable when unrelated malformed markup also appears,
but a lone unbalanced ``\\boxed{`` is reported as malformed rather than as an
empty answer.

Privacy: the raw answer text is never stored on the result. Only the normalised
candidate expression (which is arithmetic, not prose) and the number of
candidate occurrences that were actually considered are exposed. Earlier
``Answer:`` lines are ignored by the final-line rule, so repeated labels count
once.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from enum import StrEnum
from typing import Mapping

from neuroroute.domain.models import Answer
from neuroroute.errors import ValidationError


class ExtractionStatus(StrEnum):
    """Outcome category of one extraction attempt.

    Extraction has no notion of correctness: ``EXTRACTED`` means "one candidate
    was found", not "the answer is right". The verdict is produced later and
    must never be inferred from this status.
    """

    EXTRACTED = "extracted"
    AMBIGUOUS = "ambiguous"
    MALFORMED = "malformed"
    NO_CANDIDATE = "no_candidate"


class ExtractionReason(StrEnum):
    """Stable machine-readable reason for an :class:`ExtractionStatus`."""

    ANSWER_LABEL = "answer_label"
    BOXED = "boxed"
    BARE_EXPRESSION = "bare_expression"
    MULTIPLE_CANDIDATES = "multiple_candidates"
    EMPTY_TEXT = "empty_text"
    NO_ANSWER_PRESENT = "no_answer_present"
    NON_TEXT_ANSWER = "non_text_answer"
    EMPTY_EXPRESSION = "empty_expression"
    UNSUPPORTED_EXPRESSION = "unsupported_expression"
    UNBALANCED_BOXED_BRACES = "unbalanced_boxed_braces"
    NESTED_BOXED_BRACES = "nested_boxed_braces"


_REASON_STATUS: Mapping[ExtractionReason, ExtractionStatus] = {
    ExtractionReason.ANSWER_LABEL: ExtractionStatus.EXTRACTED,
    ExtractionReason.BOXED: ExtractionStatus.EXTRACTED,
    ExtractionReason.BARE_EXPRESSION: ExtractionStatus.EXTRACTED,
    ExtractionReason.MULTIPLE_CANDIDATES: ExtractionStatus.AMBIGUOUS,
    ExtractionReason.EMPTY_EXPRESSION: ExtractionStatus.MALFORMED,
    ExtractionReason.UNSUPPORTED_EXPRESSION: ExtractionStatus.MALFORMED,
    ExtractionReason.UNBALANCED_BOXED_BRACES: ExtractionStatus.MALFORMED,
    ExtractionReason.NESTED_BOXED_BRACES: ExtractionStatus.MALFORMED,
    ExtractionReason.EMPTY_TEXT: ExtractionStatus.NO_CANDIDATE,
    ExtractionReason.NO_ANSWER_PRESENT: ExtractionStatus.NO_CANDIDATE,
    ExtractionReason.NON_TEXT_ANSWER: ExtractionStatus.NO_CANDIDATE,
}

# Deterministic order when several malformed markers are present.
_MALFORMED_PRIORITY: tuple[ExtractionReason, ...] = (
    ExtractionReason.UNBALANCED_BOXED_BRACES,
    ExtractionReason.NESTED_BOXED_BRACES,
    ExtractionReason.EMPTY_EXPRESSION,
    ExtractionReason.UNSUPPORTED_EXPRESSION,
)

# A deliberately shallow shape check. It only decides whether a span *looks*
# like one arithmetic expression; it does not validate grammar, and it never
# executes anything. Anything containing letters, ``=``, units, commas or other
# prose characters is left alone.
_ARITHMETIC_RE = re.compile(r"[0-9.+\-*/%() \t]+")
_LABEL_RE = re.compile(r"^[ \t]*answer[ \t]*:[ \t]*(?P<expr>.*)$", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")
_BOX_COMMAND = "\\boxed{"


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValidationError(message)


def _normalise_text(text: str) -> str:
    """Collapse platform line endings so line handling is identical everywhere."""

    return text.replace("\r\n", "\n").replace("\r", "\n")


def _normalise_expression(text: str) -> str:
    return _WHITESPACE_RE.sub(" ", text).strip()


def _comparison_key(expression: str) -> str:
    """Identity used for deduplication: whitespace is not content."""

    return _WHITESPACE_RE.sub("", expression)


def _looks_like_expression(expression: str) -> bool:
    return bool(_ARITHMETIC_RE.fullmatch(expression)) and any(
        "0" <= char <= "9" for char in expression
    )


def _collect_labelled(
    lines: list[str],
    candidates: list[tuple[str, ExtractionReason]],
    malformed: list[ExtractionReason],
) -> None:
    last_match: re.Match[str] | None = None
    for line in lines:
        match = _LABEL_RE.match(line)
        if match is not None:
            last_match = match
    if last_match is None:
        return

    # Only the final labelled line counts. Earlier labels are ignored entirely:
    # they must not create ambiguity, and a malformed final label must not fall
    # back to an earlier one.
    payload = _normalise_expression(last_match.group("expr"))
    if not payload:
        malformed.append(ExtractionReason.EMPTY_EXPRESSION)
    elif _looks_like_expression(payload):
        candidates.append((payload, ExtractionReason.ANSWER_LABEL))
    else:
        malformed.append(ExtractionReason.UNSUPPORTED_EXPRESSION)


def _collect_boxed(
    text: str,
    candidates: list[tuple[str, ExtractionReason]],
    malformed: list[ExtractionReason],
) -> None:
    search_from = 0
    while True:
        start = text.find(_BOX_COMMAND, search_from)
        if start == -1:
            return
        content_start = start + len(_BOX_COMMAND)
        depth = 1
        close = -1
        index = content_start
        while index < len(text):
            character = text[index]
            if character == "{":
                depth += 1
            elif character == "}":
                depth -= 1
                if depth == 0:
                    close = index
                    break
            index += 1

        if close == -1:
            # The rest of the text cannot be trusted to distinguish content from
            # markup, so scanning stops instead of guessing where the box ends.
            malformed.append(ExtractionReason.UNBALANCED_BOXED_BRACES)
            return

        raw = text[content_start:close]
        search_from = close + 1
        if "{" in raw or "}" in raw:
            malformed.append(ExtractionReason.NESTED_BOXED_BRACES)
            continue

        payload = _normalise_expression(raw)
        if not payload:
            malformed.append(ExtractionReason.EMPTY_EXPRESSION)
        elif _looks_like_expression(payload):
            candidates.append((payload, ExtractionReason.BOXED))
        else:
            malformed.append(ExtractionReason.UNSUPPORTED_EXPRESSION)


def _collect_bare(
    text: str,
    candidates: list[tuple[str, ExtractionReason]],
) -> None:
    trimmed = text.strip()
    if "\n" in trimmed:
        # More than one line is never "exactly one expression", even if every
        # character happens to be arithmetic.
        return
    payload = _normalise_expression(trimmed)
    if _looks_like_expression(payload):
        candidates.append((payload, ExtractionReason.BARE_EXPRESSION))


def _make(
    status: ExtractionStatus,
    reason: ExtractionReason,
    *,
    candidate: str | None = None,
    considered: int = 0,
) -> ExtractionResult:
    return ExtractionResult(
        status=status,
        reason=reason,
        candidate=candidate,
        candidates_considered=considered,
    )


@dataclass(frozen=True, slots=True)
class ExtractionResult:
    """Structured outcome of :func:`extract_candidate`.

    ``candidate`` is a normalised arithmetic expression, never the raw answer
    prose. It is populated only for ``EXTRACTED``; ambiguous and malformed
    outcomes carry no candidate so a caller cannot accidentally pick one.
    """

    status: ExtractionStatus
    reason: ExtractionReason
    candidate: str | None = None
    candidates_considered: int = 0

    def __post_init__(self) -> None:
        _require(
            isinstance(self.status, ExtractionStatus),
            "status must be an ExtractionStatus",
        )
        _require(
            isinstance(self.reason, ExtractionReason),
            "reason must be an ExtractionReason",
        )
        _require(
            _REASON_STATUS[self.reason] is self.status,
            f"reason {self.reason.value!r} is not valid for status {self.status.value!r}",
        )
        if self.status is ExtractionStatus.EXTRACTED:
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


def extract_candidate(answer: Answer | str) -> ExtractionResult:
    """Extract one arithmetic candidate from ``answer`` or its text.

    Accepts an :class:`Answer` (its ``text`` is used) or a plain string. Any
    other input yields ``NO_CANDIDATE`` with ``NON_TEXT_ANSWER``; this function
    does not raise for malformed answers, because a malformed answer is data,
    not a programmer error.

    The returned status never implies that the candidate is correct. Only the
    last ``Answer:`` line contributes a labelled candidate; distinct candidates
    from different formats produce ``AMBIGUOUS`` and no candidate, while
    identical candidates collapse into one.
    """

    text: str | None
    if isinstance(answer, Answer):
        text = answer.text
    elif isinstance(answer, str):
        text = answer
    else:
        text = None

    if text is None:
        return _make(ExtractionStatus.NO_CANDIDATE, ExtractionReason.NON_TEXT_ANSWER)

    normalised = _normalise_text(text)
    if normalised.strip() == "":
        return _make(ExtractionStatus.NO_CANDIDATE, ExtractionReason.EMPTY_TEXT)

    candidates: list[tuple[str, ExtractionReason]] = []
    malformed: list[ExtractionReason] = []
    _collect_labelled(normalised.split("\n"), candidates, malformed)
    _collect_boxed(normalised, candidates, malformed)
    _collect_bare(normalised, candidates)

    unique: dict[str, tuple[str, ExtractionReason]] = {}
    for expression, reason in candidates:
        unique.setdefault(_comparison_key(expression), (expression, reason))

    considered = len(candidates)
    if len(unique) > 1:
        return _make(
            ExtractionStatus.AMBIGUOUS,
            ExtractionReason.MULTIPLE_CANDIDATES,
            considered=considered,
        )

    if len(unique) == 1:
        expression, reason = next(iter(unique.values()))
        return _make(
            ExtractionStatus.EXTRACTED,
            reason,
            candidate=expression,
            considered=considered,
        )

    if malformed:
        reason = next(item for item in _MALFORMED_PRIORITY if item in malformed)
        return _make(ExtractionStatus.MALFORMED, reason)

    return _make(ExtractionStatus.NO_CANDIDATE, ExtractionReason.NO_ANSWER_PRESENT)


__all__ = [
    "ExtractionReason",
    "ExtractionResult",
    "ExtractionStatus",
    "extract_candidate",
]
