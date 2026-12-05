"""Local Phase 5 demo package.

The demo uses the real adaptive episode pipeline with deterministic scripted
mock providers. It never calls Gemini, an external API, or candidate code.
"""

from __future__ import annotations

from neuroroute.demo.service import DemoError, DemoService, demo_scenarios

__all__ = ["DemoError", "DemoService", "demo_scenarios"]
