"""Offline bounded loop. A scripted action is not a model observation."""

from collections.abc import Iterable
from typing import Any, Protocol
from dataclasses import dataclass
from .audit import Catalog, Decision, Receipt, RuntimeVerifier, Task
from .ledger import EvidenceLedger


@dataclass(frozen=True)
class Observation:
    context: str
    next_query: tuple[str, str, int] | None
    last_event: str


class Policy(Protocol):
    async def choose(self, observation: Observation) -> str: ...


class Replay:
    def __init__(self, script: Iterable[str]):
        self.actions = iter(script)

    async def choose(self, observation: Observation) -> str:
        return next(self.actions, "stop")


class Program:
    async def choose(self, observation: Observation) -> str:
        return "query" if observation.next_query else "finish"


async def run(
    task: Task,
    catalog: Catalog,
    policy: Policy,
    *,
    limit: int = 4,
    budget: int = 16,
    window: int | None = 2,
    max_bytes: int = 65536,
) -> dict[str, Any]:
    if window is not None and window < 0:
        raise ValueError("窗口不能小于零")
    verifier = RuntimeVerifier(task)
    ledger = EvidenceLedger()
    pages: list[Receipt] = []
    events: list[dict[str, Any]] = []
    sizes: list[int] = []
    loops = 0

    def output(result: Decision) -> dict[str, Any]:
        return {
            **result.export(pages),
            "events": events,
            "facts": ledger.facts,
            "context_bytes": sizes,
            "mode": "offline",
        }

    def stopped(code: str) -> dict[str, Any]:
        events.append({"event": code})
        return output(
            Decision(
                "inconclusive",
                "调查已停止，不能据此推断材料缺失",
                verifier.evaluate(pages).evidence,
            )
        )

    for _ in range(budget):
        obs = verifier.evaluate(pages)
        context = ledger.context(task, obs.next_query, window)
        size = len(context.encode("utf-8"))
        if size > max_bytes:
            return stopped("context_limit")
        sizes.append(size)
        action = await policy.choose(
            Observation(
                context, obs.next_query, events[-1]["event"] if events else "start"
            )
        )
        if action == "finish":
            if obs.next_query:
                events.append({"event": "premature", "hop": obs.broken})
                continue
            events.append({"event": "finish", "state": obs.state})
            return output(obs)
        if action == "repeat" and pages:
            loops += 1
            events.append({"event": "loop_blocked"})
            if loops >= 2:
                return stopped("loop_stop")
            continue
        if action != "query" or not obs.next_query:
            return stopped("invalid_action")
        loops = 0
        receipt = catalog.query(*obs.next_query, limit=limit)
        try:
            ledger.append(receipt)
        except ValueError:
            return stopped("anchor_mismatch")
        pages.append(receipt)
        events.append({"event": "lookup", **receipt.summary()})
    return stopped("budget")
