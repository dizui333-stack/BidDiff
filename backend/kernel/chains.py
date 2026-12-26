"""Derive and join replacement edges from the current technical receipts only."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from . import columns
from .audit import norm
from .relations import CODE, Evidence

Ranges = dict[str, tuple[int, int]]


@dataclass(frozen=True)
class Step:
    kind: str
    target: str = ""
    old: str = ""
    marks: Ranges = field(default_factory=dict)
    columns: tuple[columns.Column, ...] = ()
    number: str = ""
    reference: str = ""


@dataclass(frozen=True)
class Chain:
    code: str
    reason: str
    steps: tuple[Step, ...]
    path: tuple[int, ...] = ()


def _marks(match: re.Match[str], offset: int = 0) -> Ranges:
    return {
        name.removesuffix("_prefix"): (
            offset + match.start(name),
            offset + match.end(name),
        )
        for name, value in match.groupdict().items()
        if value
    }


NOTE = re.compile(
    rf"(?:正式|现)?(?P<revoke>撤销|取消)原[ \t]*(?P<old>{CODE})[ \t]*(?:柜位)?安排"
    rf"(?:并|[，,；;])(?P<action>变更为|改由|调整至)[ \t]*(?P<target>{CODE})[ \t]*(?:柜位)?(?:立即|正式)?生效[。.]?"
)


def table_step(item: str, e: Evidence) -> Step:
    check = columns.inspect_row(item, e, chain=True)
    cells = check.columns
    unknown = Step("unknown", columns=cells)
    if check.code not in ("table", "prior", "revision"):
        return unknown
    marks = {
        c.role: c.value_span for c in cells if c.role in ("item", "target", "status")
    }
    if check.code != "revision":
        return Step(
            "prior" if check.code == "prior" else "assign",
            check.key,
            marks=marks,
            columns=cells,
        )
    notes = [c for c in cells if c.role == "note"]
    if len(notes) != 1 or not (m := NOTE.fullmatch(notes[0].value)):
        return unknown
    a, b = marks.pop("target")
    if m["target"] != e.span.text[a:b]:
        return unknown
    marks["cell"] = (a, b)
    marks.update(_marks(m, notes[0].value_span[0]))
    return Step("replace", m["target"], m["old"], marks, cells)


# Recognize the authority and reason separately. Never discard arbitrary
# text before a revocation (e.g. a conditional or hypothetical heading).
ORDINALS = "一二三四五六七八九十"
HEAD = (
    rf"(?:【(?:最新)?(?:变更通告|撤销公告|变更纪要(?P<minutes>[{ORDINALS}])|第(?P<number>[1-9][0-9]{{0,3}})号(?:最终)?变更令)】"
    rf"|第(?P<stage>[{ORDINALS}])阶段调整纪要[：:]|最新工艺变更令通知[：:]|运维部补充通告[：:]|冷库工程处变更单明确)?"
)
REASON = (
    rf"(?:鉴于第(?P<reference>[1-9][0-9]{{0,3}})号变更令指定的[ \t]*(?P<cited>{CODE})[ \t]*柜位(?P<detail>[一-龥]{{1,20}})空间冲突[，,]"
    r"|(?:鉴于|因)(?P<reason>[一-龥]{1,22})(?:空间调整|通道避让|重新分配|风压重算|方案待定)[，,]"
    r"|经项目例会决议[，,])?"
)
WHO = r"采购项[ \t]*(?P<item>[0-9]{1,10})(?![A-Za-z0-9_-])[ \t]*"


def _cab(role: str) -> str:
    return rf"(?:(?P<{role}>{CODE})[ \t]*(?:柜位|柜号)|(?:柜位|柜号)[ \t]*(?P<{role}_prefix>{CODE}))[ \t]*"


OLD = (
    r"(?:(?P<original>原在供货台账中登记的|原台账登记的|原台账中的|初始登记的)|(?P<previous>原变更后的|原调整后的)|"
    r"原先登记的|原表所列的|原指定的|原定的|原在|的|原)?[ \t]*"
    + _cab("old")
    + r"(?:的配置安排|安排)?"
)
CHANGE = (
    r"(?:将其|最终|正式|现)?(?P<action>改由|变更为|调整至|确定由|确定采用|改至|改接)[ \t]*"
    + _cab("target")
    + r"(?P<effect>(?:(?:正式)?(?:承接|执行供货|供货|出库|备料))?(?:(?:并)?(?:自本通告下发之日起|立即|正式)(?:执行|生效))?)"
)
WITHDRAW = (
    r"(?P<withdraw>替代柜位(?:待后续工艺确认后另行下发[，,]目前暂未指定新柜位|尚待后续另行下发|待定)"
    r"|新柜位暂未指定)"
)
NOTICE = re.compile(
    HEAD
    + REASON
    + r"(?:现)?(?:正式)?(?P<revoke>撤销|取消)"
    + WHO
    + OLD
    + r"[，,；;](?:"
    + CHANGE
    + "|"
    + WITHDRAW
    + r")[。.]?"
)
PRIOR = re.compile(
    r"(?:前期工艺备忘录曾记载|原物流集成部登记备忘[：:]|前期调度纪要记载[，,]|前期工程联系单曾安排)?"
    + WHO
    + r"(?P<action>暂分配至|暂定交由|暂定使用|由|原由)[ \t]*"
    + _cab("target")
    + r"(?:执行装配|开展组件暂存与核对|负责备料|供货|出库)?[。.]?"
)
LEGACY_BASE = re.compile(
    r"(?:物资排程记录|备料清册摘录|备料清册|原清单|分拣耗材备货单)[：:]"
    + WHO
    + rf"(?P<action>拟定从柜位|按柜位|对应柜位为)[ \t]*(?P<target>{CODE})[ \t]*(?:领料|办理出库)?[。.]?"
)


def parse(item: str, e: Evidence) -> Step:
    if e.header or columns.SEP.search(e.span.text):
        return table_step(item, e)
    text = e.span.text
    base = PRIOR.fullmatch(text) or LEGACY_BASE.fullmatch(text)
    if base and base["item"] == item:
        return Step(
            "prior", base["target"] or base["target_prefix"], marks=_marks(base)
        )
    m = NOTICE.fullmatch(text)
    if not m or m["item"] != item:
        return Step("unknown")
    detail = m["reason"] or m["detail"] or ""
    if re.search(
        r"拟|不|未|待|暂|若|仅|可能|撤|批准|条件|采购项|柜位|禁止|取消|拒绝|审批|假|无效|计划|尚|建议|否决|作废|过期|应当|须|考虑|或|如|无须|延期|视情况|可",
        detail,
    ):
        return Step("unknown")
    old = m["old"] or m["old_prefix"]
    if m["cited"] and m["cited"] != old:
        return Step("unknown")
    ordinal = m["minutes"] or m["stage"]
    number = str(ORDINALS.index(ordinal) + 1) if ordinal else m["number"] or ""
    if m["withdraw"]:
        return Step(
            "withdraw",
            old=old,
            marks=_marks(m),
            number=number,
            reference=m["reference"] or "",
        )
    # A bare intermediate reassignment can connect two notices but cannot
    # establish an effective terminal cabinet on its own.
    return Step(
        "replace" if m["effect"] else "intermediate",
        m["target"] or m["target_prefix"],
        old,
        _marks(m),
        number=number,
        reference=m["reference"] or "",
    )


def resolve(steps: tuple[Step, ...]) -> Chain:
    """Only a unique origin and a single connected, fully consumed path can bind."""
    if any(s.kind == "unknown" for s in steps):
        return Chain("unresolved", "存在未核实的原记录、表头、条件或变更动作", steps)
    roots = [i for i, s in enumerate(steps) if s.kind in ("assign", "prior")]
    if len(roots) != 1 or len(steps) < 2:
        return Chain("origin", "缺少唯一原始记录或替代通知", steps)
    edges: dict[str, int] = {}
    for i, s in enumerate(steps):
        if s.old:
            if s.old in edges:
                return Chain("branch", "同一旧柜出现重复或分叉通知", steps)
            edges[s.old] = i
    path = [roots[0]]
    key = steps[path[0]].target
    seen = {norm(key)}
    while key in edges:
        i = edges.pop(key)
        step = steps[i]
        prev = steps[path[-1]]
        if (
            (step.number and int(step.number) != len(path))
            or (step.reference and step.reference != prev.number)
            or ("original" in step.marks and len(path) != 1)
            or ("previous" in step.marks and len(path) == 1)
        ):
            return Chain(
                "reference", "通知序号或引用与实际前一步不一致", steps, tuple(path)
            )
        path.append(i)
        if step.kind == "withdraw":
            return Chain("withdrawn", "旧柜已撤销，未确认替代柜位", steps, tuple(path))
        key = step.target
        if norm(key) in seen:
            return Chain("cycle", "替代链回到已出现的柜号", steps, tuple(path))
        seen.add(norm(key))
    if edges or len(path) != len(steps):
        return Chain(
            "disconnected", "变更端点不相连或有记录未接入主链", steps, tuple(path)
        )
    if steps[path[-1]].kind != "replace":
        return Chain("inactive", "末条变更缺少执行或生效证明", steps, tuple(path))
    return Chain(
        "change", "已核实唯一原始记录及每次撤销、替代和末次生效", steps, tuple(path)
    )
