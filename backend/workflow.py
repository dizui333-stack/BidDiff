"""Single execution path for streaming, synchronous runs and offline comparisons."""

import asyncio
from collections.abc import Iterator
from typing import Any
from backend.kernel.audit import load_task
from backend.kernel.batch import Graph
from backend.kernel.planner import investigate, Planner
from backend.kernel.pricing import Invoice, PricePlan, Query, Tariffs, invoice_for
from backend.kernel.runtime import Program, run
from engine import check


from backend.kernel.dispatch import Replay, receipts, direct, Proposer
from backend.kernel.rule_proposer import RuleProposer
from pathlib import Path
import json

ENGINE = "3.7"


def expose(row):
    stock = row["stock"]
    if "solution" not in stock:
        mapping = [s for s in stock.get("steps", []) if s["tool"] == "mapping"]
        target = next(
            (
                t["key"]
                for t in stock.get("trace", [])
                if t["hop"] in ("routing", "stock", "reference")
            ),
            "",
        )
        stock.update(
            proposal=dict(source="direct", refs=[s["ref"] for s in mapping]),
            verdict=dict(code="direct", accepted=bool(target)),
            solution=dict(code="bound" if target else "inactive", target=target),
        )
    for name in ("proposal", "verdict", "solution"):
        row[name] = stock[name]


def has_pricing(docs: dict[str, Any]) -> bool:
    return "terms" in docs or (
        "quote" in docs and any("pricing" in r for r in docs["quote"].parsed["records"])
    )


def needs_proposal(broken, solution, code):
    return (
        broken == "mapping"
        and solution["code"] in {"inactive", "origin"}
        and code not in {"pending", "revoke_modal", "withdrawn", "conflict"}
        and solution.get("reason") != "conditional subject"
    )


def execute(
    active: list[Any],
    docs: dict[str, Any],
    notices: dict[int, Any],
    items: list[dict[str, Any]],
    policy: str = "adaptive",
    *,
    focus: bool = True,
    adaptive_routes: bool = True,
    budget: int = 24,
    reused: int = 0,
    proposer: str = "rule",
    replay: Path | dict[str, str] | None = None,
    arm: str = "A3",
    live_proposer: Proposer | None = None,
) -> Iterator[tuple[str, dict[str, Any]]]:
    if proposer == "live":
        raise PermissionError("在线调用未授权")
    if proposer == "hybrid_live" and (
        live_proposer is None or arm != "A3" or replay is not None
    ):
        raise PermissionError("混合闭环缺少已授权提议器")
    if proposer not in ("rule", "replay", "hybrid_live") or arm not in (
        "A1",
        "A2",
        "A3",
        "A4",
        "A5",
    ):
        raise ValueError("未知评测模式")
    replies = json.loads(replay.read_bytes()) if isinstance(replay, Path) else replay
    if (proposer == "replay") != (replies is not None) or (
        arm in ("A2", "A5") and replies is None
    ):
        raise ValueError("回放缺少冻结文件或模式不符")
    graph = Graph()
    prices: dict[int, PricePlan] = {}
    queries: dict[str, Query] = {}
    pricing = has_pricing(docs)
    tools = Tariffs(docs.get("terms"))
    for i, c in enumerate(active):
        items.append(
            dict(
                change_id=c.id,
                item=c.item,
                expected=c.payload["fields"],
                dag=[],
                engine=ENGINE,
            )
        )
        prefix = f"{c.id}/"
        graph.add(prefix + "tech", i, "tech")
        graph.add(prefix + "quote", i, "quote")
        graph.add(prefix + "stock", i, "stock", (prefix + "tech",))
        if pricing:
            graph.add(prefix + "price", i, "price", (prefix + "quote",))
        else:
            graph.add(
                prefix + "finish", i, "finish", (prefix + "stock", prefix + "quote")
            )
    yield (
        "plan",
        dict(
            count=len(active) + reused,
            reused=reused,
            tasks=len(graph) + (len(active) if pricing else 0),
            pricing=pricing,
        ),
    )
    preferred = None
    reason = ""
    while graph:
        node = graph.pop(preferred)
        preferred = None
        i = node.index
        c = active[i]
        row = items[i]
        kind = node.kind
        prefix = f"{c.id}/"
        event = dict(id=node.id, kind=kind, deps=list(node.deps), item=c.item)
        if reason:
            event["priority"] = reason
            reason = ""
        addition = None
        if kind in ("tech", "quote"):
            row[kind] = (
                check(c.item, row["expected"], docs[kind].parsed)
                if kind in docs
                else None
            )
        elif kind == "stock":
            authorized = {**docs, "notice": notices[c.id]}
            task, catalog = load_task(c, authorized)
            ev = receipts(catalog, c.item, authorized)
            hybrid = proposer == "hybrid_live"
            if (
                "routing" in docs
                or "deviation" in docs
                or not direct(c.item, ev)
                or replies is not None
                or arm != "A3"
            ):
                row["stock"] = asyncio.run(
                    investigate(
                        c,
                        authorized,
                        proposer=Replay(replies[c.item])
                        if replies is not None and arm != "A4"
                        else RuleProposer(),
                        arm="A3" if arm == "A4" else arm,
                        page_size=1,
                        budget=budget,
                        policy=None if adaptive_routes else Planner(),
                    )
                )
            else:
                row["stock"] = asyncio.run(run(task, catalog, Program()))
            stock = row["stock"]
            if hybrid:
                expose(row)
                rule = stock["verdict"]
                wake = needs_proposal(
                    stock.get("broken"), stock["solution"], rule["code"]
                )
                if wake:
                    stock = row["stock"] = asyncio.run(
                        investigate(
                            c,
                            authorized,
                            proposer=live_proposer,
                            arm="A3",
                            page_size=1,
                            budget=budget,
                        )
                    )
                usage = dict(getattr(live_proposer, "last_usage", {})) if wake else {}
                stock.update(
                    rule_verdict=rule,
                    llm_invoked=wake,
                    llm_repaired=usage.get("repaired", False),
                    llm_usage=usage,
                )
            stock["replayed"] = replies is not None and arm != "A4"
            if (
                arm == "A4"
                and stock.get("broken") == "mapping"
                and stock.get("solution", {}).get("code") in {"inactive", "origin"}
            ):
                if replies is None:
                    raise ValueError("长尾提议缺少冻结答复")
                row["stock"] = asyncio.run(
                    investigate(
                        c,
                        authorized,
                        proposer=Replay(replies[c.item]),
                        arm="A4",
                        page_size=1,
                        budget=budget,
                    )
                )
                row["stock"].update(replayed=True, rule_verdict=stock["verdict"])
            expose(row)
        elif kind in ("price", "clause"):
            if kind == "price":
                invoice = invoice_for(c.item, row["quote"])
                if isinstance(invoice, Invoice):
                    prices[i] = PricePlan(invoice, policy)
                else:
                    row["price"] = invoice
            else:
                query = queries.pop(node.id)
                page = tools.query(query.key, c.item, query.offset)
                prices[i].pages.append(page)
                event.update(key=query.key, offset=query.offset, total=page.total)
            if i in prices:
                step = prices[i].next_step()
                if isinstance(step, Query):
                    new_id = prefix + "clause/" + str(len(prices[i].pages) + 1)
                    graph.add(new_id, i, "clause", (node.id,))
                    queries[new_id] = step
                    addition = dict(
                        id=new_id,
                        item=c.item,
                        key=step.key,
                        offset=step.offset,
                        cause="page"
                        if step.offset
                        else "link"
                        if kind == "clause"
                        else "basis",
                        deps=[node.id],
                    )
                else:
                    row["price"] = step
            if "price" in row:
                graph.add(prefix + "finish", i, "finish", (prefix + "stock", node.id))
        elif kind == "finish":
            if (
                "stock" not in row
                or "quote" not in row
                or (pricing and "price" not in row)
            ):
                raise ValueError("尚有未核验的任务")
        else:
            raise ValueError("未识别的任务")
        graph.done(node.id)
        # Prefer a newly actionable issue over unrelated queued tasks. Only completed
        # observations drive the choice. Graph.pop independently checks readiness.
        if focus:
            if addition:
                preferred = addition["id"]
                reason = {"link": "追查转引", "page": "核实余页", "basis": "核对条款"}[
                    addition["cause"]
                ]
            elif kind == "quote" and pricing and row["quote"]:
                lines = row["quote"]["rows"]
                if any(r.get("pricing", ["", "", "-"])[2] != "-" for r in lines):
                    preferred = prefix + "price"
                    reason = "报价引用条款"
            elif kind == "tech" and row["tech"] and row["tech"]["status"] != "MATCHED":
                preferred = prefix + "stock"
                reason = "技术字段待核"
        row["dag"].append(event)
        yield "task", event
        if addition:
            yield "expand", addition
