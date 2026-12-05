# Phase 6.1 report — LangGraph workflow in the demo

**Status:** implemented and unit-tested offline. The demo can now execute the
compiled LangGraph workflow and return its actual node trace. The coordinator
remains the explicit fallback. No live provider, network, Gemini, billing, or
candidate-code path was added.

## 1. Orchestration settings

`DemoService` accepts:

```python
DemoService(orchestration="langgraph")   # compiled graph, coordinator fallback
DemoService(orchestration="coordinator")  # reference coordinator
```

Default selection order:

1. explicit `orchestration=` argument;
2. `NEUROROUTE_ORCHESTRATION` environment variable;
3. `NEUROROUTE_ORCHESTRATOR` environment variable;
4. `langgraph` with coordinator fallback if the extra is unavailable.

Per-request override is supported by the service and the HTTP endpoint:

```json
{"scenario_id": "math_correct", "orchestration": "langgraph"}
```

## 2. Response fields added

Every `/api/run` payload now includes:

| Field | Meaning |
| --- | --- |
| `orchestration` | Effective mode: `coordinator` or `langgraph` |
| `orchestration_requested` | Requested mode before fallback |
| `orchestration_effective` | Same as `orchestration` |
| `orchestration_fallback` | Whether a fallback occurred |
| `orchestration_fallback_reason` | `langgraph_unavailable`, `coordinator_not_graph_compatible`, or `null` |
| `orchestration_graph_available` | Whether the service has a compiled graph |
| `orchestration_status` | Object form of the requested/effective/fallback status |
| `graph_executed` | Whether this episode actually ran through the graph |
| `trace` | Actual node trace events, or `[]` for coordinator execution |
| `node_sequence` | Node names in actual execution order, or `[]` |

Existing fields (`initial`, `decision`, `challenge`, `post_challenge`, `final`,
`budget`, `cost`, `latency`, `checkers`, `limitations`, etc.) are unchanged.
`/api/health` and `/api/scenarios` now also expose the service's orchestration
status.

## 3. Fallback behaviour

The service falls back to the coordinator when:

- the optional `neuroroute.workflow` / LangGraph import is unavailable;
- the injected coordinator is not an `AdaptiveEpisodeCoordinator` (for example,
  a test double used to exercise timeout/error handling).

A fallback is always reported explicitly. The payload never claims
`graph_executed=true` and never contains fabricated `trace` nodes.

## 4. Files changed

| File | Change |
| --- | --- |
| `src/neuroroute/demo/service.py` | Added `OrchestrationMode`, `OrchestrationStatus`, lazy graph loading, per-run mode selection, real graph execution, coordinator fallback, trace/status serialization |
| `src/neuroroute/demo/app.py` | Passes request-level `orchestration`; exposes orchestration status on health/catalog; adds `--orchestration` CLI option |
| `tests/unit/test_demo_orchestration.py` | New tests for both modes, parity, actual traces, overrides, fallback, and HTTP contracts |
| `AGENTS.md` | Phase gate updated to Phase 6.1 |
| `docs/PHASE6_1_REPORT.md` | This report |

`README.md` was not modified. No frontend, FastAPI, LangChain, database,
checkpointer, retry, repair, escalation, or code-execution work was added.

## 5. Demo commands

Run with the graph:

```bash
PYTHONPATH=src python3 -m neuroroute.demo.app --orchestration langgraph
```

Run with the reference coordinator:

```bash
PYTHONPATH=src python3 -m neuroroute.demo.app --orchestration coordinator
```

Use the environment variable:

```bash
NEUROROUTE_ORCHESTRATION=coordinator PYTHONPATH=src python3 -m neuroroute.demo.app
```

Request a mode per episode:

```bash
curl -s http://127.0.0.1:8000/api/run \
  -H 'Content-Type: application/json' \
  -d '{"scenario_id":"math_correct","orchestration":"langgraph"}'
```

## 6. Validation

```text
1355 passed in 4.59s
```

Baseline before Phase 6.1 was 1337; **18 new tests** were added. The full suite
includes the existing import-purity checks. `mypy` passed for the modified demo
service and application.

New tests cover:

- all four demo scenarios in both orchestration modes with identical result
  semantics;
- actual graph node sequences for the challenge and no-challenge paths;
- empty traces for coordinator execution;
- request-level mode override;
- coordinator fallback when LangGraph is unavailable;
- fallback for non-graph-compatible coordinators;
- invalid orchestration rejection;
- HTTP orchestration selection, trace exposure, and health/catalog fields.

## 7. Limitations

- All inference remains deterministic mock inference. No real model cost,
  latency, or accuracy is measured.
- Graph trace `duration_ms` is local wall-clock node duration, not a benchmark.
- The graph still has no checkpointer, persistence, retry, loop, repair,
  escalation, or second challenge.
- The static demo UI has not been updated to visualize the trace. This phase is
  backend demo integration only.
- STRONG Gemini inference remains unverified. Billing is disabled and no live
  Gemini/API call is made.
- `TRUSTED_CHECKERS` remains empty; a math PASS is still non-authoritative and
  is not proof.
- No candidate code is executed.
