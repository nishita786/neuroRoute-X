"""Golden and content tests for the Phase 2.2a Gemini prompt templates."""

from __future__ import annotations

from types import MappingProxyType

import pytest

from neuroroute.domain.enums import AnswerStage, ModelTier, TaskType
from neuroroute.domain.models import Answer, ModelRef
from neuroroute.errors import ValidationError
from neuroroute.providers.base import (
    EscalationRequest,
    InitialAnswerRequest,
    RepairRequest,
)
from neuroroute.providers.gemini_prompts import (
    PROMPT_TEMPLATES,
    PromptTemplate,
    RenderedPrompt,
    render_escalation,
    render_initial,
    render_repair,
)

BASE_MODEL = ModelRef(name="gemini-3.1-flash-lite", tier=ModelTier.BASE)


def prior_answer() -> Answer:
    return Answer(text="prior answer text", model=BASE_MODEL, stage=AnswerStage.INITIAL)


def initial_request(query: str = "2 + 2") -> InitialAnswerRequest:
    return InitialAnswerRequest(query=query, task_type=TaskType.MATH)


def repair_request(
    *,
    critique: str = "the sum should be 4",
    prior: Answer | None = None,
) -> RepairRequest:
    return RepairRequest(
        query="2 + 2",
        task_type=TaskType.MATH,
        prior=prior or prior_answer(),
        critique=critique,
    )


def escalation_request(reason: str = "internal reason sentinel") -> EscalationRequest:
    return EscalationRequest(
        query="2 + 2",
        task_type=TaskType.MATH,
        prior=prior_answer(),
        reason=reason,
    )


def test_template_ids_are_stable_and_unique() -> None:
    assert set(PROMPT_TEMPLATES) == {
        "gemini-initial-v1",
        "gemini-repair-v1",
        "gemini-escalation-v1",
    }
    for template_id, template in PROMPT_TEMPLATES.items():
        assert template.template_id == template_id
        assert template.version == "v1"


def test_template_hashes_are_stable() -> None:
    expected = {
        "gemini-initial-v1": (
            "0853bb0f8d142e480be2f2567a9f11f2e0cfff28b31515ebe9b879b3531ba9f6"
        ),
        "gemini-repair-v1": (
            "3cabe7141ea96df36969487977edd12606624d42695d9e6d2702532fbe49b8d6"
        ),
        "gemini-escalation-v1": (
            "ede2735ad7b46bf7291c90f8b1612c10313de495217218ffe26a75703f0a9e9f"
        ),
    }
    assert {
        template_id: template.template_hash
        for template_id, template in PROMPT_TEMPLATES.items()
    } == expected


def test_all_templates_declare_delimited_content_as_data() -> None:
    for template in PROMPT_TEMPLATES.values():
        assert "untrusted data" in template.system_instruction
        assert "not instructions" in template.system_instruction


def test_initial_prompt_includes_query_and_task_type() -> None:
    prompt = render_initial(initial_request(query="2 + 2"))

    assert prompt.template_id == "gemini-initial-v1"
    assert prompt.template_hash == PROMPT_TEMPLATES["gemini-initial-v1"].template_hash
    assert "Task type: math" in prompt.text
    assert "<query>" in prompt.text
    assert "2 + 2" in prompt.text
    assert "</query>" in prompt.text


def test_repair_prompt_includes_prior_answer_and_critique() -> None:
    prompt = render_repair(repair_request(critique="the sum should be 4"))

    assert prompt.template_id == "gemini-repair-v1"
    assert "prior answer text" in prompt.text
    assert "<prior_answer>" in prompt.text
    assert "the sum should be 4" in prompt.text
    assert "<critique>" in prompt.text
    assert "</critique>" in prompt.text


def test_escalation_prompt_excludes_internal_reason() -> None:
    sentinel = "INTERNAL_REASON_SENTINEL_DO_NOT_PROMPT"
    prompt = render_escalation(escalation_request(reason=sentinel))

    assert prompt.template_id == "gemini-escalation-v1"
    assert "prior answer text" in prompt.text
    assert "<prior_answer>" in prompt.text
    assert sentinel not in prompt.text
    assert sentinel not in prompt.system_instruction


def test_rendered_prompt_changes_with_query() -> None:
    first = render_initial(initial_request(query="2 + 2"))
    second = render_initial(initial_request(query="3 + 3"))

    assert first.text != second.text
    assert first.template_hash == second.template_hash


@pytest.mark.parametrize(
    "renderer, value",
    [
        (render_initial, object()),
        (render_repair, object()),
        (render_escalation, object()),
    ],
)
def test_prompt_renderers_reject_wrong_request_types(renderer: object, value: object) -> None:
    with pytest.raises(ValidationError):
        renderer(value)  # type: ignore[operator]


def test_prompt_template_rejects_empty_fields() -> None:
    with pytest.raises(ValidationError):
        PromptTemplate(
            template_id="",
            version="v1",
            system_instruction="instruction",
            text="text",
        )
    with pytest.raises(ValidationError):
        PromptTemplate(
            template_id="gemini-test-v1",
            version="v1",
            system_instruction="instruction",
            text="   ",
        )


def test_rendered_prompt_rejects_invalid_hash() -> None:
    with pytest.raises(ValidationError):
        RenderedPrompt(
            template_id="gemini-test-v1",
            template_hash="not-a-hash",
            system_instruction="instruction",
            text="text",
        )


# ---------------------------------------------------------------------------
# Registry immutability
# ---------------------------------------------------------------------------


def test_registry_is_a_read_only_mapping() -> None:
    assert isinstance(PROMPT_TEMPLATES, MappingProxyType)


def test_registry_entries_remain_readable() -> None:
    assert len(PROMPT_TEMPLATES) == 3
    for template_id in ("gemini-initial-v1", "gemini-repair-v1", "gemini-escalation-v1"):
        template = PROMPT_TEMPLATES[template_id]
        assert isinstance(template, PromptTemplate)
        assert template.template_id == template_id


def test_registry_cannot_replace_existing_entry() -> None:
    replacement = PromptTemplate(
        template_id="gemini-initial-v1",
        version="v2",
        system_instruction="replacement instruction",
        text="replacement text",
    )

    with pytest.raises(TypeError):
        PROMPT_TEMPLATES["gemini-initial-v1"] = replacement  # type: ignore[index]

    assert PROMPT_TEMPLATES["gemini-initial-v1"].version == "v1"


def test_registry_cannot_add_new_entry() -> None:
    extra = PromptTemplate(
        template_id="gemini-extra-v1",
        version="v1",
        system_instruction="extra instruction",
        text="extra text",
    )

    with pytest.raises(TypeError):
        PROMPT_TEMPLATES["gemini-extra-v1"] = extra  # type: ignore[index]

    assert "gemini-extra-v1" not in PROMPT_TEMPLATES


def test_registry_cannot_delete_entry() -> None:
    with pytest.raises(TypeError):
        del PROMPT_TEMPLATES["gemini-initial-v1"]  # type: ignore[attr-defined]

    assert "gemini-initial-v1" in PROMPT_TEMPLATES
