"""Source-level checks for the minimal playground redesign.

The frontend has no JS test runner in this repo (pytest only), so these
checks pin the user-facing contract in the TSX sources: playground landing,
one question input + Run inference, no scenario cards or task-type selector
in the main experience, and technical detail behind a disclosure. Backend
scenario/pipeline behavior is covered by the Python suites.
"""

from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
FRONTEND = ROOT / "frontend" / "src"


def _read(relative: str) -> str:
    return (FRONTEND / relative).read_text(encoding="utf-8")


def test_playground_is_the_default_landing_view() -> None:
    routes = _read("lib/routes.ts")
    assert 'label: "Playground"' in routes
    assert 'label: "Overview"' not in routes
    assert ': "lab"' in routes  # parseView/useHashView fallback


def test_primary_navigation_is_minimal() -> None:
    routes = _read("lib/routes.ts")
    nav_block = routes.split("NAV_ITEMS")[1].split("];")[0]
    assert 'id: "lab"' in nav_block
    assert 'id: "evaluation"' in nav_block
    for removed in ('"overview"', '"graph"', '"decision"', '"budget"', '"evidence"'):
        assert f"id: {removed}" not in nav_block


def test_scenario_lab_has_one_question_input_and_run_inference() -> None:
    page = _read("pages/ScenarioLab.tsx")
    assert 'id="custom-question"' in page
    assert "Run inference" in page
    assert "runCustomQuestion" in page
    assert "inferTaskType" in page


def test_scenario_lab_has_no_scenario_cards_or_task_selector() -> None:
    page = _read("pages/ScenarioLab.tsx")
    assert 'title="Scenarios"' not in page
    assert "scenario-card" not in page
    assert "scenario-list" not in page
    assert "customTaskType" not in page
    assert "Custom question task type" not in page
    assert "Run question" not in page
    assert "Run {selected" not in page


def test_result_surface_and_technical_disclosure() -> None:
    page = _read("pages/ScenarioLab.tsx")
    for label in (
        "Question",
        "Initial answer",
        "Controller decision",
        "Final decision",
        "Verification",
        "Checks performed",
        "Cost",
        "Latency",
    ):
        assert label in page
    assert "View technical details" in page
    assert "technical-details" in page
    # Technical pages stay reachable from the disclosure, not the main surface.
    assert 'viewHref("decision")' in page
    assert 'viewHref("graph")' in page
    assert 'viewHref("evidence")' in page


def test_shell_no_longer_pushes_scenario_runs() -> None:
    shell = _read("components/AppShell.tsx")
    assert "Run scenario" not in shell
    assert 'viewHref("lab")' in shell
