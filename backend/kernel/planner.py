"""A replaceable offline planner and an independent proof checker for attachment paths."""

from collections.abc import Iterable
from dataclasses import dataclass, asdict, replace
import json
import re
from typing import Any, Protocol
from .attachments import Call, ExceptionReceipt, RoutedTools, binding
from .audit import Decision, Hit, Receipt, Span, Task, compare_actual, load_task, norm
from .ledger import EvidenceLedger
from .scoped import explicit
from .relations import Evidence, resolve
from .proposals import Claim
from .bindings import Plan, assess
from .dispatch import (
    Proposer,
    Proof,
    evaluate,
    receipts as technical,
    direct,
    tentative,
    trace,
    Replay,
)
from .local_plan import local_plan
from .rule_proposer import RuleProposer
from .audit import TableSpan


@dataclass(frozen=True)
class View:
    item: str
    receipts: tuple[tuple[str, str, int, int, int, bool], ...]
    facts: tuple[tuple[str, str, tuple[str, ...]], ...]
    context: str
    feedback: str
    resolved_target: str = ""


class Policy(Protocol):
    async def choose(self, obs: View) -> Call: ...


class Script:
    def __init__(self, actions: Iterable[Call]):
        self.actions = iter(actions)

    async def choose(self, obs: View) -> Call:
        return next(self.actions, Call("stop", ""))


class Planner:
    """Choose explicit tool names and arguments. No access to the verifier's pending call."""

    async def choose(self, obs: View) -> Call:
        end = Call("finish", "")
        if obs.resolved_target:
            return Call("routing", obs.resolved_target)
        if not obs.receipts:
            return Call("mapping", obs.item)
        hop, key, start, count, total, supported = obs.receipts[-1]
        if not supported:
            return Call("alias", key) if hop == "routing" else end
        if start + count < total:
            return Call(hop, key, start + count)
        if total == 0 and hop in ("routing", "alias"):
            return Call("stock", key)
        if total != 1:
            return end
        values = obs.facts[-1][2]
        if hop == "mapping" and len(values) > 1:
            return Call("reference", values[0])
        if hop in ("routing", "alias") and values[1] != "-":
            return Call("deviation", values[1] + "@" + obs.item)
        if hop == "stock":
            return Call("legend", values[0])
        if hop == "legend":
            return end
        return Call("routing", values[0])


class AdaptivePlanner(Planner):
    """Prefer the canonical index after a literal lookup failed on this path."""

    async def choose(self, obs: View) -> Call:
        choice = await super().choose(obs)
        if (
            choice.tool == "routing"
            and not choice.offset
            and any(
                hop == "alias" and supported
                for hop, _, _, _, _, supported in obs.receipts
            )
        ):
            return Call("alias", choice.key)
        return choice


def restore(raw: list[dict[str, Any]]) -> list[Receipt]:
    pages = []
    for p in raw:
        hits = []
        for h in p["hits"]:
            span = {**h["span"], "columns": tuple(h["span"]["columns"])}
            if "cells" in span:
                span["cells"] = tuple(tuple(c) for c in span["cells"])
                hits.append(Hit(TableSpan(**span), tuple(h["values"])))
            else:
                hits.append(Hit(Span(**span), tuple(h["values"])))
        pages.append(Receipt(**{**p, "hits": tuple(hits)}))
    return pages


def verify(
    task: Task,
    pages: list[Receipt],
    selected: tuple[str, ...] = (),
    *,
    scoped_mapping: bool = False,
    relations: tuple[Evidence, ...] | None = None,
    exhaustive: bool = False,
    claim: Claim | None = None,
    plan: Plan | None = None,
    proof: Proof | None = None,
    routed: bool = True,
) -> Decision:
    """A proof must start at the confirmed item and justify every change of key."""
    path: list[tuple[str, Span]] = [("notice", task.notice)]
    default_key = ""
    if proof is not None:
        if not relations or not pages or claim or plan or scoped_mapping or exhaustive:
            return Decision("inconclusive", "事件证据不完整", tuple(path), "mapping")
        mapping = evaluate(task.item, relations, proof).mapping
        if mapping.state != "bound" or pages[0] != mapping.page(task.item):
            return Decision("inconclusive", "映射复核失败", tuple(path), "mapping")
    elif plan is not None:
        if not relations or not pages or claim or exhaustive or scoped_mapping:
            return Decision(
                "inconclusive", "分句核验缺少回执或模式不匹配", tuple(path), "mapping"
            )
        mapping = assess(task.item, relations, plan).mapping
        if mapping.state != "bound" or pages[0] != mapping.page(task.item):
            return Decision(
                "inconclusive", "分句核验与首张回执不一致", tuple(path), "mapping"
            )
    elif claim is not None:
        if not relations or not pages:
            return Decision("inconclusive", "提议缺少来源回执", tuple(path), "mapping")
        try:
            expected_page = claim.page(task.item, relations)
        except ValueError as exc:
            return Decision("inconclusive", str(exc), tuple(path), "mapping")
        if pages[0] != expected_page:
            return Decision(
                "inconclusive", "提议与映射回执不一致", tuple(path), "mapping"
            )
    elif relations is not None:
        mapping = resolve(task.item, relations)
        if mapping.state != "bound" or not pages or pages[0] != mapping.page(task.item):
            return Decision(
                "inconclusive", "映射与技术响应回执不一致", tuple(path), "mapping"
            )
    hop, key = "mapping", task.item
    seen: set[str] = set()
    stock: tuple[str, ...] = ()
    cursor = 0

    def result(state: str, why: str) -> Decision:
        return Decision(state, why, tuple(path), hop)

    while True:
        if hop == "routing" and proof and not routed:
            hop = "stock"
        if hop == "routing":
            if norm(key) in seen:
                return Decision(
                    "inconclusive",
                    "柜位沿用关系形成循环，需人工确认",
                    tuple(path),
                    hop,
                    stop_code="cycle",
                )
            seen.add(norm(key))
            # Canonical lookup covers literal rows as well. It still needs the same bound key.
            if cursor < len(pages) and pages[cursor].hop == "alias":
                hop = "alias"
        hits: list[Hit] = []
        total = None
        while True:
            offset = len(hits)
            if cursor == len(pages):
                return Decision(
                    "inconclusive", "仍有待查证据", tuple(path), hop, (hop, key, offset)
                )
            page = pages[cursor]
            cursor += 1
            if (page.hop, page.key, page.offset) != (hop, key, offset):
                return result("inconclusive", "回执次序或实体不匹配")
            if not page.supported:
                if hop == "routing" and offset == 0:
                    hop = "alias"
                    continue
                return result("inconclusive", "缺少授权附件或表格格式无法确认")
            if total is not None and total != page.total:
                return result("inconclusive", "分页范围发生变化")
            total = page.total
            for hit in page.hits:
                valid = binding(hop, key, hit.span)
                if relations is not None and hop == "mapping":
                    valid = [(claim.cabinet if claim is not None else mapping.key,)]
                if scoped_mapping and hop == "mapping" and not valid:
                    cabinet = explicit(key, hit.span)
                    if cabinet:
                        valid = [(cabinet,)]
                if not all(hit.values) or hit.values not in valid:
                    return result("inconclusive", "引用与实体字段不匹配")
                hits.append(hit)
            if (
                len(hits) > total
                or page.complete != (len(hits) == total)
                or (not page.complete and not page.hits)
            ):
                return result("inconclusive", "分页数量异常")
            if page.complete:
                break
        if not hits:
            if (
                exhaustive
                and hop == "deviation"
                and default_key
                and page.complete
                and page.supported
                and page.total == 0
                and isinstance(page, ExceptionReceipt)
                and page.confirms_clause()
            ):
                hop, key = "routing", default_key
                default_key = ""
                continue
            if hop in ("routing", "alias"):
                hop = "stock"
                continue
            return result("missing", f"已查完授权范围，未找到 {key} 的对应记录")
        first = hits[0]
        evidence_role = "routing" if hop == "alias" else hop
        path.append((evidence_role, first.span))
        if (
            selected
            and hop == "deviation"
            and len(hits) == 2
            and selected[0] in {h.span.uid for h in hits}
            and norm(hits[0].values[0]) != norm(hits[1].values[0])
        ):
            path.append((hop, hits[1].span))
            hop, key = (
                "routing",
                next(h.values[0] for h in hits if h.span.uid == selected[0]),
            )
            selected = selected[1:]
            continue
        if len(hits) > 1:
            for other in hits[1:]:
                if tuple(map(norm, other.values)) != tuple(map(norm, first.values)):
                    path.append((evidence_role, other.span))
                    return result(
                        "ambiguous", f"{key} 的关联记录存在冲突，请对照两处原文"
                    )
            return result("inconclusive", f"{key} 存在重复记录，无法确认唯一性")
        values = first.values
        if hop == "legend":
            if cursor != len(pages) or not re.fullmatch(
                r"[0-9]+(?:\.[0-9]+)?", stock[1]
            ):
                return result("inconclusive", "额外回执或备料数量异常")
            return compare_actual(task, values + stock[1:], tuple(path))
        if hop == "stock":
            stock = values
            hop, key = "legend", stock[0]
        elif hop == "mapping" and len(values) == 2:
            hop, key = "reference", values[0]
        elif hop in ("alias", "routing") and values[1] != "-":
            default_key = values[0]
            hop, key = "deviation", values[1] + "@" + task.item
        else:
            hop, key = "routing", values[0]


async def investigate(
    change: Any,
    docs: dict[str, Any],
    *,
    policy: Policy | None = None,
    page_size: int = 4,
    budget: int = 24,
    recover: bool = True,
    paginate: bool = True,
    aliases: bool = True,
    max_bytes: int = 65536,
    previous: dict[str, Any] | None = None,
    selected: str = "",
    proposer: Proposer | None = None,
    arm: str = "A3",
) -> dict[str, Any]:
    task, catalog = load_task(change, docs)
    if previous and previous.get("mode") == "events":
        proposer = RuleProposer()
    if proposer is not None:
        if arm == "A1":
            return await investigate(
                change,
                docs,
                policy=policy,
                page_size=page_size,
                budget=budget,
                recover=recover,
                paginate=paginate,
                aliases=aliases,
                max_bytes=max_bytes,
                previous=previous,
                selected=selected,
                proposer=None,
                arm=arm,
            )
        ev = technical(catalog, task.item, docs)
        if (
            type(proposer) is not RuleProposer
            or arm != "A3"
            or not direct(task.item, ev)
        ):
            return investigate_graph(
                task,
                ev,
                docs,
                proposer,
                arm,
                page_size,
                budget,
                previous,
                selected,
                max_bytes,
            )
    tools = RoutedTools(docs)
    policy = policy or AdaptivePlanner()
    ledger = EvidenceLedger()
    pages: list[Receipt] = []
    actions: set[Call] = set()
    events: list[dict[str, Any]] = []
    sizes: list[int] = []
    target = ""
    choices: tuple[str, ...] = ()
    if previous is not None:
        pages = restore(previous["checkpoint"])
        budget = min(budget, previous.get("budget", budget))
        choices = tuple(e["ref"] for e in previous["events"] if e["event"] == "human")
        before = verify(task, pages, choices)
        if (
            before.state != "ambiguous"
            or before.broken != "deviation"
            or pages[-1].total != 2
            or selected
            not in {s.uid for hop, s in before.evidence[-2:] if hop == "deviation"}
        ):
            raise ValueError("只能确认本次例外冲突中的一条记录")
        choices = (*choices, selected)
        target = next(
            h.values[0]
            for p in pages
            if p.key == pages[-1].key
            for h in p.hits
            if h.span.uid == selected
        )
        sizes.extend(previous["context_bytes"])
        events.extend(previous["events"])
        for p in pages:
            actions.add(Call(p.hop, p.key, p.offset))
            if p.supported:
                ledger.append(p)
        events.append({"event": "human", "ref": selected, "target": target})
    elif selected:
        raise ValueError("缺少有效断点")
    refusals = 0

    def output(d: Decision, event: str) -> dict[str, Any]:
        events.append({"event": event, "state": d.state})
        saved = {
            **d.export(pages),
            "mode": getattr(policy, "mode", "attachment_program"),
            "events": events,
            "context_bytes": sizes,
            "facts": ledger.facts,
        }
        if (
            d.state == "ambiguous"
            and d.broken == "deviation"
            and pages[-1].total == 2
            and len(sizes) < budget
        ):
            saved.update(
                checkpoint=[asdict(p) for p in pages], can_resume=True, budget=budget
            )
        return saved

    def stop(event: str, reason: str) -> dict[str, Any]:
        d = verify(task, pages, choices)
        return output(Decision("inconclusive", reason, d.evidence, d.broken), event)

    for _ in range(budget - len(sizes)):
        d = verify(task, pages, choices)
        if d.stop_code == "cycle":
            return output(d, "cycle")
        receipts = tuple(
            (p.hop, p.key, p.offset, len(p.hits), p.total, p.supported) for p in pages
        )
        facts = tuple((f["hop"], f["key"], f["values"]) for f in ledger.facts)
        feedback = events[-1]["event"] if events else "start"
        context = json.dumps(
            {
                "ledger": json.loads(ledger.context(task, None, 2)),
                "receipts": receipts,
                "feedback": feedback,
            },
            ensure_ascii=False,
            separators=(",", ":"),
        )
        size = len(context.encode("utf-8"))
        if size > max_bytes:
            return stop("context_limit", "上下文预算不足")
        sizes.append(size)
        call = await policy.choose(
            View(task.item, receipts, facts, context, feedback, target)
        )
        target = ""
        if call.tool == "finish" and not d.next_query:
            return output(d, "finish")
        if call.tool == "input_limit":
            return stop("input_limit", "请求超过单轮输入上限")
        if call.tool == "stop":
            return stop("stop", "策略未提交可验证的结论")
        if call.tool == "finish" or call in actions:
            refusals += 1
            events.append(
                {"event": "premature" if call.tool == "finish" else "loop_blocked"}
            )
            if refusals >= 2 or not recover:
                return stop("loop_stop", "重复请求或过早结束，已停止调查")
            continue
        alternate = (
            call.tool == "alias"
            and not call.offset
            and d.next_query == ("routing", call.key, 0)
        )
        if not alternate and (call.tool, call.key, call.offset) != d.next_query:
            code = "invalid_json" if call.tool == "invalid_json" else "unbound"
            refusals += 1
            if recover and getattr(policy, "repair", False) and refusals < 2:
                events.append({"event": code})
                continue
            return stop(code, "输出格式错误或工具参数缺少前序证据支持")
        if call.tool == "alias" or call.offset:
            if (
                not recover
                or (call.offset and not paginate)
                or (call.tool == "alias" and not aliases)
            ):
                return stop("no_recovery", "当前模式不执行别名拓宽或翻页")
            events.append(
                {
                    "event": "next_page"
                    if call.offset
                    else "replan"
                    if alternate
                    else "alias_retry",
                    "key": call.key,
                }
            )
        refusals = 0
        actions.add(call)
        page = tools.execute(call, page_size)
        if page.supported:
            try:
                ledger.append(page)
            except ValueError:
                return stop("anchor_mismatch", "原文锚点校验失败")
        pages.append(page)
        events.append({"event": "lookup", **page.summary()})
        if call.tool == "deviation" and page.supported and page.total == 1:
            events.append(
                {"event": "override", "key": call.key, "target": page.hits[0].values[0]}
            )
    return stop("budget", "步数预算已用完，现有材料不足以结案")


def investigate_graph(
    task: Task,
    ev: tuple[Evidence, ...],
    docs: dict[str, Any],
    proposer: Proposer,
    arm: str,
    page_size: int,
    budget: int,
    previous: dict[str, Any] | None,
    selected: str,
    max_bytes: int,
) -> dict[str, Any]:
    item = task.item
    events: list[dict[str, Any]] = []
    pages: list[Receipt] = []
    choices: tuple[str, ...] = ()
    human = ""
    if previous:
        if previous.get("mode") != "events" or not selected:
            raise ValueError("断点类型不符")
        events = list(previous["events"])
        budget = min(budget, previous["budget"])
        if previous.get("mapping_choices"):
            human = selected
        else:
            human = previous.get("mapping_ref", "")
            pages = restore(previous["checkpoint"])
            choices = tuple(e["ref"] for e in events if e.get("stage") == "deviation")
    elif selected:
        raise ValueError("缺少断点")
    local = type(proposer) is RuleProposer
    if arm == "A1":
        proof = Proof(None, legacy=local_plan(item, ev))
    elif arm == "A2" and isinstance(proposer, Replay):
        proof = Proof(proposer.propose(item, ev))
    else:
        g = proposer.propose(item, ev)
        if local and g:
            g = tentative(item, ev, g)
        proof = Proof(g, human, local=local)
    result = evaluate(item, ev, proof)
    mapping = result.mapping
    original = [dict(ref=e.span.uid, loc=e.span.loc, text=e.span.text) for e in ev]
    if previous and previous["original"] != original:
        raise ValueError("原始证据已变化")
    if result.human and selected == human:
        events.append(
            dict(event="human", stage="mapping", ref=human, **asdict(result.human))
        )
    if previous and not previous.get("mapping_choices"):
        prior = verify(task, pages, choices, relations=ev, proof=proof)
        if (
            prior.state != "ambiguous"
            or prior.broken != "deviation"
            or pages[-1].total != 2
            or selected
            not in {s.uid for hop, s in prior.evidence[-2:] if hop == "deviation"}
        ):
            raise ValueError("无效例外选择")
        choices = (*choices, selected)
        events.append(dict(event="human", stage="deviation", ref=selected))
    if mapping.state != "bound":
        evidence = (("notice", task.notice),) + tuple(
            ("mapping", s) for s in mapping.sources
        )
        d = Decision(
            "ambiguous" if mapping.state == "ambiguous" else "inconclusive",
            mapping.reason,
            evidence,
            "mapping",
        )
    else:
        if not pages:
            pages.append(mapping.page(item))
        tools = RoutedTools(docs)
        while True:
            d = verify(
                task,
                pages,
                choices,
                relations=ev,
                proof=proof,
                routed="routing" in docs or "deviation" in docs,
            )
            if not d.next_query:
                break
            if (
                len(pages) >= budget
                or sum(len(s.text.encode()) for _, s in d.evidence) > max_bytes
            ):
                d = Decision(
                    "inconclusive",
                    "调查预算不足",
                    d.evidence,
                    d.broken,
                    stop_code="budget",
                )
                break
            assert d.next_query is not None
            page = tools.execute(Call(*d.next_query), page_size)
            pages.append(page)
            events.append(dict(event="lookup", **page.summary()))
    saved: dict[str, Any] = dict(
        **d.export(pages),
        mode="events",
        events=events,
        original=original,
        mapping_ref=human,
        **trace(proof, result),
    )
    saved["reason_code"] = (
        d.stop_code
        or (
            result.verdict
            if result.solution.code == "inactive"
            else result.solution.code
        )
        if d.broken == "mapping"
        else d.stop_code or d.broken or d.state
    )
    if result.solution.code == "conflict" and len(result.choices) < 2:
        result = replace(result, choices=())
    if result.choices:
        saved.update(mapping_choices=result.choices)
    if (
        result.choices
        or (d.state == "ambiguous" and d.broken == "deviation" and pages[-1].total == 2)
    ) and len(pages) < budget:
        saved.update(
            checkpoint=[asdict(p) for p in pages], can_resume=True, budget=budget
        )
    return saved
