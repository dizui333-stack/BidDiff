"""Frozen receipt-only rule selection, shared by offline and batch investigation."""

import json
import re
from typing import Any
from .bindings import VERB, Plan, Policy, assess
from .positions import ENTITY, parts, tokens
from . import subjects, columns, actions
from .relations import Evidence, probe
from .proposals import MAX_BYTES

Row = dict[str, Any]

# Lexical hints only. These do not decide whether the action actually applies.
ACTION = re.compile(
    r"正式生效执行|正式执行|执行备料|执行供货|承担该项备料|确定采用|正式负责|"
    r"正式承担|负责承接|正式分配至(?=.{1,80}并即时执行)|起始(?:领用|出库|发运|调拨|供货)|"
    + VERB
)
STATUS = re.compile(r"已完成全部审批|已通过全部审批|已正式投运|立即生效|即时执行")
CONFIRM = re.compile(r".*(?:会签生效|批准执行|核准执行|即时生效|正式生效)")


def locate(q: Row, cabinet: str) -> Row:
    """Annotate one choice, without correcting or replacing the selected code."""
    spans: dict[str, list[int]] = {}
    result = dict(
        request_id=q["request_id"],
        row=0 if cabinet else -1,
        cabinet=cabinet,
        spans=spans,
    )
    if not cabinet:
        return result
    text = q["evidence"][0]["text"]
    if m := ENTITY.search(text):
        spans["item"] = list(m.span(1))
    segments = parts(text)
    cabinets = tokens(text)
    for code, bounds in cabinets:
        target = code == cabinet
        spans["target" if target else "other"] = list(bounds)
        for part in segments:
            if not part.contains(bounds):
                continue
            spans["clause" if target else "exclusion"] = [part.start, part.end]
            if target:
                for role, pattern in (("action", ACTION), ("status", STATUS)):
                    if match := pattern.search(part.text):
                        spans[role] = [
                            part.start + match.start(),
                            part.start + match.end(),
                        ]
    if (
        segments
        and CONFIRM.fullmatch(segments[-1].text)
        and not any(segments[-1].contains(pair) for _, pair in cabinets)
    ):
        spans["confirmation"] = [segments[-1].start, segments[-1].end]
    return result


def local_plan(item: str, ev: tuple[Evidence, ...]) -> Plan:
    scope = subjects.inspect(item, ev)
    cross = any(
        len(r.mentions) > 1 or (r.role == "unknown" and r.mentions) for r in scope.rows
    )
    rows = scope.selected if cross else ev
    base = Plan(Policy(subjects=cross))
    if len(rows) > 1:
        if scope.route == "chain":
            return Plan(Policy(subjects=cross, chain=True))
        conflict = Plan(Policy(subjects=cross, conflict=True))
        if assess(item, ev, conflict).code == "conflict":
            return conflict
        return base
    if not rows:
        return base
    if rows[0].header:
        q = columns.request(item, rows)
        table = Plan(
            Policy(subjects=cross, columns=True), json.dumps(columns.propose(q))
        )
        if assess(item, ev, table).mapping.key or len(ev) != 1:
            return table
        return Plan(Policy(joint=True))
    if assess(item, ev, base).mapping.state != "review":
        return base
    req = probe(item, rows)
    keys = list(dict.fromkeys(k for k, _ in tokens(rows[0].span.text)))
    if (
        len(keys) <= 4
        and len(json.dumps(req, ensure_ascii=False).encode()) <= MAX_BYTES
    ):
        candidates = [
            Plan(Policy(subjects=cross, positioned=True), json.dumps(locate(req, k)))
            for k in keys
        ]
        good = [p for p in candidates if assess(item, ev, p).code == "accepted"]
        if len(good) == 1:
            return good[0]
    owner = actions.owner(scope)
    if owner and actions.multiple(owner.body()):
        return Plan(Policy(subjects=True, actions=True))
    return base
