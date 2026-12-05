"""Controller package: pure decision logic and budget accounting.

Phase 3.2 adds :mod:`neuroroute.controller.post_challenge`, the pure
post-challenge outcome policy. There are deliberately no eager re-exports here:
importing a controller module must not pull in the execution layer or a provider
adapter.
"""
