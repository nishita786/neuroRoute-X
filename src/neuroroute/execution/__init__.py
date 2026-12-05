"""Execution layer: typed results, provider actions, challenges and episodes.

Phase 3.2 adds :mod:`neuroroute.execution.challenge` (one verifier under a
cooperative deadline and a hard ledger) and :mod:`neuroroute.execution.episode`
(one initial answer, one adaptive decision, at most one challenge). There are
deliberately no eager re-exports: importing ``neuroroute.execution`` must not
construct providers, challengers or registries.
"""
