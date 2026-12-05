"""Import-purity checks for the decision core.

The controller must stay independent of web frameworks, orchestration
libraries, provider SDKs and numerical/ML stacks. This is enforced in a
subprocess so the test is not polluted by pytest's own imports.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"

FORBIDDEN = (
    "fastapi",
    "langgraph",
    "httpx",
    "openai",
    "anthropic",
    "pydantic",
    "numpy",
    "sklearn",
)


def _run(code: str) -> dict[str, object]:
    env = dict(os.environ)
    env["PYTHONPATH"] = str(SRC)
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    return json.loads(result.stdout.strip().splitlines()[-1])


def test_domain_imports_nothing_from_the_controller_or_frameworks() -> None:
    code = """
import json, sys
import neuroroute.domain.models
import neuroroute.domain.scoring
import neuroroute.domain.serialization
forbidden = sorted(m for m in %r if m in sys.modules)
print(json.dumps({
    "forbidden": forbidden,
    "controller_loaded": "neuroroute.controller.decision" in sys.modules,
}))
""" % (FORBIDDEN,)
    payload = _run(code)
    assert payload["forbidden"] == []
    assert payload["controller_loaded"] is False


def test_controller_imports_no_infrastructure() -> None:
    code = """
import json, sys
import neuroroute.controller.decision
import neuroroute.controller.budget
forbidden = sorted(m for m in %r if m in sys.modules)
print(json.dumps({"forbidden": forbidden}))
""" % (FORBIDDEN,)
    payload = _run(code)
    assert payload["forbidden"] == []


def test_providers_and_execution_import_no_infrastructure() -> None:
    code = """
import json, sys
import neuroroute.providers.base
import neuroroute.providers.fake
import neuroroute.execution.results
import neuroroute.execution.orchestrator
forbidden = sorted(m for m in %r if m in sys.modules)
print(json.dumps({"forbidden": forbidden}))
""" % (FORBIDDEN,)
    payload = _run(code)
    assert payload["forbidden"] == []


def test_episode_coordinator_imports_no_orchestration_library() -> None:
    code = """
import json, sys
import neuroroute.execution.episode
forbidden = sorted(m for m in %r if m in sys.modules)
print(json.dumps({"forbidden": forbidden}))
""" % (FORBIDDEN,)
    payload = _run(code)
    assert payload["forbidden"] == []


def test_workflow_package_is_the_only_langgraph_importer() -> None:
    pytest.importorskip("langgraph")
    code = """
import json, sys
import neuroroute.workflow
print(json.dumps({"langgraph_loaded": "langgraph" in sys.modules}))
"""
    payload = _run(code)
    assert payload["langgraph_loaded"] is True
