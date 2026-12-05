# Phase 6 report — real LangGraph workflow integration

**Status:** implemented and unit-tested offline. No live provider call, network
request, candidate-code execution, checkpoint, database, or billing path was
added. The existing decision engine, budget ledger and post-challenge policy are
unchanged in behaviour.

---

## 1. What this phase adds

An optional `neuroroute.workflow` package that executes one episode through a
compiled LangGraph `StateGraph`. The graph is real orchestration, not a diagram:

| Node | Calls | Outgoing route |
| --- | --- | --- |
| `initial` | `AdaptiveEpisodeCoordinator.initial_stage` → existing `ExecutionOrchestrator.generate_initial` | `decision` on success, `finalize` on failure/overspend |
| `decision` | `AdaptiveEpisodeCoordinator.decision_stage` → existing `decide_adaptive` exactly once | `challenge` when the controller chose CHALLENGE, otherwise `finalize` |
| `challenge` | `AdaptiveEpisodeCoordinator.challenge_stage` → existing registry resolution and `ChallengeExecutor.run` once | `finalize` |
| `finalize` | Existing `initial_failure_result`, `no_challenge_result` or `challenge_result` | `END` |

There is no edge from `challenge` back to `decision` or to another challenge.
The graph has no checkpointer, retry policy, loop, repair, escalation, or
persistence.

## 2. Files added or changed

### Added

| File | Purpose |
| --- | --- |
| `src/neuroroute/workflow/__init__.py` | Optional package exports and a clear error when the `graph` extra is missing |
| `src/neuroroute/workflow/state.py` | `EpisodeGraphState` and `WorkflowResult` |
| `src/neuroroute/workflow/trace.py` | `TraceEvent`, `TraceStatus`, JSON-safe projection |
| `src/neuroroute/workflow/nodes.py` | Four real nodes and the two conditional-route functions |
| `src/neuroroute/workflow/graph.py` | `StateGraph` construction, `ainvoke` runner, `run_episode_graph` |
| `tests/unit/test_workflow_parity.py` | Graph/coordinator parity, routing, trace, one-decision, one-challenge and no-loop tests |
| `docs/PHASE6_REPORT.md` | This report |

### Changed

| File | Change |
| --- | --- |
| `src/neuroroute/execution/episode.py` | Extracted the existing `run()` body into `validate_inputs`, `initial_stage`, `initial_failure_result`, `successful_initial`, `decision_stage`, `no_challenge_result`, `challenge_stage` and `challenge_result`. `run()` now composes those stages; behaviour is unchanged. |
| `pyproject.toml` | Added the optional `graph = ["langgraph>=1.0.10,<2"]` extra. |
| `tests/unit/test_purity.py` | Added checks that `execution.episode` imports no orchestration library and that `neuroroute.workflow` is the package that loads LangGraph. Existing assertions were not modified. |
| `AGENTS.md` | Phase gate updated to Phase 6 and its approved scope. |

`README.md` was not modified. No frontend, FastAPI, LangChain, database,
checkpointer or code-execution work was started.

## 3. Dependency

`pyproject.toml` now declares:

```toml
[project.optional-dependencies]
graph = ["langgraph>=1.0.10,<2"]
```

Install with:

```bash
python3 -m pip install -e ".[dev,graph]"
```

The base package still declares `dependencies = []`. Importing
`neuroroute.domain`, `neuroroute.controller`, `neuroroute.execution` or
`neuroroute.providers` does not import LangGraph. Only
`neuroroute.workflow` requires the extra.

## 4. Validation

Commands run offline:

```bash
PYTHONDONTWRITEBYTECODE=1 PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -p no:cacheprovider -o addopts="" -q
```

Result: **1337 passed** (baseline was 1320; 17 new tests).

The new tests cover:

- graph/coordinator parity for all four shipped demo scenarios;
- parity for initial provider failure, initial overspend and challenge
  overspend;
- different node sequences for the challenge path and the no-challenge path;
- trace events with node, status, route and non-negative duration;
- exactly one adaptive decision per episode;
- at most one challenge execution per episode;
- a compiled graph with no back-edge to `decision` or `challenge` and no
  `initial → challenge` shortcut;
- import purity for the core and the optional workflow package.

## 5. Honest limitations

- The demo still uses deterministic mock inference. No real model performance,
  cost or latency is measured.
- The trace duration is wall-clock node duration on the local machine. It is
  diagnostic metadata, not a benchmark.
- The graph has no checkpointer, so it cannot resume or replay a partial
  episode. A failed process loses the in-flight trace unless the caller
  persisted it.
- The graph is an orchestration adapter over the existing coordinator stages;
  it does not add new decision semantics.
- Phase 6 itself did not wire the graph into the demo. Phase 6.1 adds that
  integration; see `docs/PHASE6_1_REPORT.md`.
- `TRUSTED_CHECKERS` remains empty. A math PASS is still non-authoritative and
  is not proof of correctness.
- STRONG Gemini inference remains unverified. This phase makes no live Gemini
  call and does not enable billing.
- No candidate code is executed. The code challenger remains unavailable with
  `code_execution_not_enabled`.
- No React, FastAPI, LangChain or frontend work is included.
