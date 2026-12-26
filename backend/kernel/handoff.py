"""Once a proposal is refused, finish locally on the same evidence and budget."""

from typing import Any
from .attachments import Call
from .model_policy import JsonPolicy
from .planner import AdaptivePlanner, View

REFUSALS = frozenset({"premature", "invalid_json", "unbound", "loop_blocked"})


ALL = frozenset({"empty", "many", "exception", "page", "other"})


def category(view: View) -> str:
    """Classify the decision context from the last visible page, never the target."""
    if not view.receipts:
        return "other"
    hop, key, start, count, total, supported = view.receipts[-1]
    if not supported:
        return "other"
    if start + count < total:
        return "page"
    if total > 1:
        return "many"
    if hop in ("routing", "alias"):
        if total == 0:
            return "empty"
        if view.facts:
            name, entity, values = view.facts[-1]
            if (name, entity) == (hop, key) and len(values) == 2 and values[1] != "-":
                return "exception"
    return "other"


class Handoff:
    repair = True
    mode = "first_refusal_handoff"

    def __init__(self, source: JsonPolicy, enabled: frozenset[str] = ALL):
        self.source = source
        self.enabled = enabled
        self.kind = ""
        self.fallback = AdaptivePlanner()
        self.trigger = ""
        self.local: list[Call] = []

    @property
    def turns(self) -> list[dict[str, Any]]:
        return self.source.turns

    async def choose(self, obs: View) -> Call:
        if (
            not self.trigger
            and obs.feedback in REFUSALS
            and category(obs) in self.enabled
        ):
            self.trigger = obs.feedback
            self.kind = category(obs)
        if not self.trigger:
            return await self.source.choose(obs)
        action = await self.fallback.choose(obs)
        self.local.append(action)
        return action
