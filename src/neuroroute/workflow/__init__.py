"""Optional LangGraph orchestration for NeuroRoute-X.

The package is intentionally optional. Importing the core
(``neuroroute.domain``, ``neuroroute.controller``, ``neuroroute.execution`` or
``neuroroute.providers``) never imports LangGraph. Importing this package does,
because the graph adapter requires the ``graph`` extra.
"""

from __future__ import annotations

try:
    from neuroroute.workflow.graph import (
        EpisodeGraph,
        run_episode_graph,
        run_workflow_episode,
    )
except ModuleNotFoundError as exc:  # pragma: no cover - depends on environment
    if exc.name == "langgraph" or (exc.name or "").startswith("langgraph."):
        raise ImportError(
            "LangGraph is required for neuroroute.workflow; install the optional "
            "extra with: python3 -m pip install -e '.[graph]'"
        ) from exc
    raise

from neuroroute.workflow.state import EpisodeGraphState, WorkflowResult
from neuroroute.workflow.trace import TraceEvent, TraceStatus

__all__ = [
    "EpisodeGraph",
    "EpisodeGraphState",
    "TraceEvent",
    "TraceStatus",
    "WorkflowResult",
    "run_episode_graph",
    "run_workflow_episode",
]
