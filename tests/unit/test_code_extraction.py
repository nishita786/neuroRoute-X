"""Unit tests for deterministic code extraction (Phase 2.3, Step 5)."""

from __future__ import annotations

import pytest

from neuroroute.challengers.code_extraction import (
    CodeExtractionReason,
    CodeExtractionResult,
    CodeExtractionStatus,
    extract_code_candidate,
)
from neuroroute.domain.enums import AnswerStage, ModelTier
from neuroroute.domain.models import Answer, ModelRef


def make_answer(text: str) -> Answer:
    return Answer(
        text=text,
        model=ModelRef(name="mock-base-1", tier=ModelTier.BASE),
        stage=AnswerStage.INITIAL,
    )


def test_extracts_exactly_one_python_fenced_block() -> None:
    result = extract_code_candidate("Here:\n```python\ndef add(a,b):\n    return a+b\n```\n")

    assert result.status is CodeExtractionStatus.EXTRACTED
    assert result.reason is CodeExtractionReason.PYTHON_FENCE
    assert result.candidate == "def add(a,b):\n    return a+b"
    assert result.candidates_considered == 1


@pytest.mark.parametrize("fence", ["```py\nx=1\n```", "```PYTHON\nx=1\n```", "``` Py \nx=1\n```"])
def test_supported_python_fence_tags(fence: str) -> None:
    result = extract_code_candidate(fence)

    assert result.status is CodeExtractionStatus.EXTRACTED
    assert result.candidate == "x=1"


def test_no_code_block_is_no_candidate() -> None:
    result = extract_code_candidate("def add(a,b): return a+b")

    assert result.status is CodeExtractionStatus.NO_CANDIDATE
    assert result.reason is CodeExtractionReason.NO_CODE_BLOCK
    assert result.candidate is None


def test_empty_text_is_no_candidate() -> None:
    result = extract_code_candidate("  \n")

    assert result.status is CodeExtractionStatus.NO_CANDIDATE
    assert result.reason is CodeExtractionReason.EMPTY_TEXT


def test_non_text_answer_is_no_candidate() -> None:
    result = extract_code_candidate(None)  # type: ignore[arg-type]

    assert result.status is CodeExtractionStatus.NO_CANDIDATE
    assert result.reason is CodeExtractionReason.NON_TEXT_ANSWER


def test_empty_supported_code_block_is_no_candidate() -> None:
    result = extract_code_candidate("```python\n\n```")

    assert result.status is CodeExtractionStatus.NO_CANDIDATE
    assert result.reason is CodeExtractionReason.EMPTY_CODE_BLOCK
    assert result.candidate is None


@pytest.mark.parametrize(
    "text",
    [
        "```python\nx=1\n```\n```python\ny=2\n```",
        "```py\nx=1\n```\n```python\ny=2\n```",
    ],
)
def test_multiple_supported_code_blocks_are_ambiguous(text: str) -> None:
    result = extract_code_candidate(text)

    assert result.status is CodeExtractionStatus.AMBIGUOUS
    assert result.reason is CodeExtractionReason.MULTIPLE_CODE_BLOCKS
    assert result.candidate is None
    assert result.candidates_considered == 2


def test_malformed_unclosed_fence_is_malformed() -> None:
    result = extract_code_candidate("```python\ndef f():\n    pass\n")

    assert result.status is CodeExtractionStatus.MALFORMED
    assert result.reason is CodeExtractionReason.MALFORMED_FENCE
    assert result.candidate is None


def test_unsupported_language_fence_is_not_extracted() -> None:
    result = extract_code_candidate("```javascript\nconsole.log(1)\n```")

    assert result.status is CodeExtractionStatus.NO_CANDIDATE
    assert result.reason is CodeExtractionReason.NO_CODE_BLOCK


def test_unsupported_fence_does_not_make_supported_block_ambiguous() -> None:
    result = extract_code_candidate("```js\n1\n```\n```python\nx=1\n```")

    assert result.status is CodeExtractionStatus.EXTRACTED
    assert result.candidate == "x=1"


def test_empty_supported_block_plus_non_empty_is_ambiguous() -> None:
    result = extract_code_candidate("```python\n\n```\n```python\nx=1\n```")

    assert result.status is CodeExtractionStatus.AMBIGUOUS
    assert result.reason is CodeExtractionReason.MULTIPLE_CODE_BLOCKS


def test_answer_object_is_accepted() -> None:
    result = extract_code_candidate(make_answer("```python\nx=1\n```"))

    assert result.status is CodeExtractionStatus.EXTRACTED
    assert result.candidate == "x=1"


def test_result_contract_is_frozen() -> None:
    result = extract_code_candidate("```python\nx=1\n```")

    with pytest.raises(AttributeError):
        result.candidate = "y=2"  # type: ignore[misc]
    assert not hasattr(result, "__dict__")


def test_unclosed_supported_python_fence_is_malformed() -> None:
    result = extract_code_candidate("```python\ndef add(a, b):\n    return a + b\n")

    assert result.status is CodeExtractionStatus.MALFORMED
    assert result.reason is CodeExtractionReason.MALFORMED_FENCE
    assert result.candidate is None


def test_unclosed_unsupported_fence_is_not_malformed_python_candidate() -> None:
    result = extract_code_candidate("```javascript\nconsole.log(1)\n")

    assert result.status is CodeExtractionStatus.NO_CANDIDATE
    assert result.reason is CodeExtractionReason.NO_CODE_BLOCK
    assert result.candidate is None
