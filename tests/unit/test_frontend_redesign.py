"""Source-level checks for the graph-first playground redesign.

The frontend has no JS test runner in this repo (pytest only), so these
checks pin the user-facing contract in the TSX sources: playground landing,
one question input + Run Inference, compact advanced settings, a real
payload-driven execution graph, and technical detail behind a disclosure.
Backend payload shapes the graph consumes are covered in
``test_playground_payloads.py``.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "frontend" / "src"


def _read(relative: str) -> str:
    return (FRONTEND / relative).read_text(encoding="utf-8")


def test_playground_is_default_landing_with_minimal_nav() -> None:
    routes = _read("lib/routes.ts")
    assert 'label: "Playground"' in routes
    assert ': "lab"' in routes  # parseView/useHashView fallback
    nav_block = routes.split("NAV_ITEMS")[1].split("];")[0]
    assert 'id: "lab"' in nav_block
    assert 'id: "evaluation"' in nav_block
    for removed in ('"overview"', '"graph"', '"decision"', '"budget"', '"evidence"'):
        assert f"id: {removed}" not in nav_block


def test_playground_has_one_question_input_and_run_inference() -> None:
    page = _read("pages/ScenarioLab.tsx")
    assert 'id="custom-question"' in page
    assert "Run Inference" in page
    assert "runCustomQuestion" in page
    assert "inferTaskType" in page
    assert "<InferenceGraph" in page


def test_no_scenario_cards_or_task_selector_in_main_experience() -> None:
    page = _read("pages/ScenarioLab.tsx")
    assert 'title="Scenarios"' not in page
    assert "scenario-card" not in page
    assert "customTaskType" not in page
    assert "Custom question task type" not in page
    assert "Run question" not in page
    assert "Run {selected" not in page


def test_advanced_settings_and_readonly_verification_profile() -> None:
    page = _read("pages/ScenarioLab.tsx")
    assert "Advanced settings" in page
    assert "deterministic demo mode" in page
    assert "live provider" in page
    assert "verificationProfile" in page


def test_result_surface_labels() -> None:
    page = _read("pages/ScenarioLab.tsx")
    for label in (
        "Initial AI answer",
        "Controller decision",
        "Verification",
        "Checks performed",
        "Cost (measured)",
        "Latency (measured)",
        "Tokens in / out",
    ):
        assert label in page


def test_technical_details_disclosure() -> None:
    page = _read("pages/ScenarioLab.tsx")
    assert "Technical Details" in page
    assert "technical-details" in page
    assert "View technical details" not in page
    assert 'viewHref("decision")' in page
    assert 'viewHref("graph")' in page
    assert 'viewHref("evidence")' in page


def test_inference_graph_derives_states_from_payload() -> None:
    graph = _read("components/InferenceGraph.tsx")
    assert "chosen_action" in graph
    assert "challenges_used" in graph
    assert "verification_authoritative" in graph
    assert "Post-Challenge Decision" in graph
    assert "Skipped" in graph
    assert "User Question" in graph
    assert "Initial AI Response" in graph
    assert "Adaptive Controller" in graph
    assert "Final Decision" in graph


def test_shell_no_longer_pushes_scenario_runs() -> None:
    shell = _read("components/AppShell.tsx")
    assert "Run scenario" not in shell
    assert 'viewHref("lab")' in shell


def test_runs_persist_in_session_storage_without_secrets() -> None:
    context = _read("state/DashboardContext.tsx")
    assert "sessionStorage" in context
    assert "RUNS_STORAGE_KEY" in context
    assert "sanitizeForStorage" in context
    assert "api_key" in context
    # Selection falls back to the latest run so deep links never go blank.
    assert "runs[0]" in context


def test_result_survives_scenario_lab_remount() -> None:
    page = _read("pages/ScenarioLab.tsx")
    # The preserved run is shown even when the remounted textarea is empty.
    assert 'trimmedQuestion === ""' in page
    # Selecting/navigating restores the run's question text locally.
    assert "setCustomQuestion(currentRun.customQuery)" in page


def test_recent_runs_history_restores_without_new_inference() -> None:
    page = _read("pages/ScenarioLab.tsx")
    assert "Recent runs" in page
    assert "Return to latest run" in page
    assert "selectRun(run.id)" in page
    assert "Selected" in page
