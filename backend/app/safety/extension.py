"""EXTENSION POINT: a deterministic safety layer (OFF by default).

Today the LLM is the only responder to drowsiness: there is no scripted alarm, no deterministic
escalation and nothing preempts or bypasses the LLM. The deterministic Safety Agent
(app/agents/safety.py) is kept in the tree but disabled in app/runtime.py.

To add a deterministic layer later without restructuring:
  1. implement SafetyLayer (below), e.g. by wrapping the old SafetyAgent;
  2. register it in make_safety_layer();
  3. set  [safety_layer] enabled = true  (and  impl = "<name>") in config/companion.toml.
The runtime already hands every drowsiness event to the configured layer (Runtime._vision_events)
before the Wake Agent sees it, so nothing else has to change.
"""
from __future__ import annotations

from typing import Protocol


class SafetyLayer(Protocol):
    async def on_drowsiness(self, event: dict) -> None:
        """Called for every episode event (started / escalated / update / confirmed / ended)."""

    async def on_telemetry(self, telemetry: dict) -> None:
        """Called for every vision telemetry message (15 Hz)."""


class DisabledSafetyLayer:
    """The default: does nothing."""
    enabled = False

    async def on_drowsiness(self, event: dict) -> None:
        return None

    async def on_telemetry(self, telemetry: dict) -> None:
        return None


REGISTRY: dict[str, type] = {}


def make_safety_layer(cfg: dict) -> SafetyLayer:
    sec = cfg.get("safety_layer", {})
    if not sec.get("enabled", False):
        return DisabledSafetyLayer()
    impl = sec.get("impl", "")
    if impl not in REGISTRY:
        raise ValueError(f"[safety_layer] enabled but no implementation named '{impl}' is registered "
                         "(see app/safety/extension.py)")
    return REGISTRY[impl](cfg)
