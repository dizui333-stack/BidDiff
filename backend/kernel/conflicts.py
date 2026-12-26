"""Independent active-assignment conflict detection."""

from __future__ import annotations

from dataclasses import dataclass, field
import re

from . import chains, columns
from .audit import norm
from .audit import Span
from .relations import CODE, NONCURRENT, Evidence

Ranges = dict[str, tuple[int, int]]


@dataclass(frozen=True)
class Assignment:
    target: str
    marks: Ranges = field(default_factory=dict)
    columns: tuple[columns.Column, ...] = ()
    source_kind: str = "text"


@dataclass(frozen=True)
class Report:
    code: str
    reason: str
    assignments: tuple[Assignment, ...] = ()
    sources: tuple[Span, ...] = ()


RISK = re.compile(
    r"不|禁|否|停|撤|拒|或|当|需|须|前提|可|验收|满足|申请|驳回|疑问|举例|原方案|"
    r"撤销|作废|废止|取消|替代|变更|改由|改接|改至|拟|暂|待|未|若|如|可能|条件|建议|计划|备选|备用|尚|假设|预案|历史|原定|过期|无效|停用|不采用|不适用|仅"
)
ITEM = r"采购项[ \t]*(?P<item>[0-9]{1,10})(?![A-Za-z0-9_-])"
CAB = rf"(?:(?P<target>{CODE})[ \t]*(?:柜位|柜号)|(?:柜位|柜号)[ \t]*(?P<target_prefix>{CODE}))"


# Only a heading may precede the subject. Never borrow an action from
# another sentence or a second cabinet in the same record.
HEADING = r"[\u4e00-\u9fff]{1,80}(?:确认|明确|指明|写明|配置单)[，,：:]?(?:确定)?"
SUBJECT = rf"(?:{HEADING})?{ITEM}[ \t]*(?:的)?(?:正式)?"
EFFECT = r"[，,]?(?:自印发日起|即日|立即|正式|即时)?生效"
ACTION = (
    r"(?:并按此|按此|并)?(?:开展|实施|执行|负责)?(?:现场)?(?:供货|备料|领料|出库|领用|执行)"
    rf"(?:{EFFECT})?|作为起始执行柜位[，,]相关领料按此执行|{EFFECT}"
)
PATTERNS = tuple(
    re.compile(pattern)
    for pattern in (
        rf"{SUBJECT}起始(?:执行)?柜位[ \t]*为[ \t]*(?P<target_eq>{CODE})[ \t]*(?:{ACTION})。?",
        rf"{SUBJECT}(?:对应|启用|使用|由|归属|分配至|配置至)[ \t]*{CAB}[ \t]*(?:{ACTION})。?",
    )
)


def _ranges(match: re.Match[str]) -> Ranges:
    result: Ranges = {}
    for name in ("item", "target", "target_prefix", "target_eq"):
        if name in match.groupdict() and match.groupdict().get(name):
            result[name.removesuffix("_prefix")] = match.span(name)
    return result


def _text(item: str, evidence: Evidence) -> Assignment | None:
    text = evidence.span.text
    if text.count("采购项") != 1 or RISK.search(text) or NONCURRENT.search(text):
        return None
    for pattern in PATTERNS:
        match = pattern.fullmatch(text)
        if not match or match["item"] != item:
            continue
        groups = match.groupdict()
        target = groups.get("target") or groups.get("target_prefix") or groups.get("target_eq")
        if target:
            return Assignment(target, _ranges(match), source_kind="text")
    return None


def _table(item: str, evidence: Evidence) -> Assignment | None:
    if evidence.header is None:
        return None
    checked = columns.inspect_row(item, evidence, chain=False)
    if checked.code != "table":
        return None
    target = checked.key
    if not target:
        return None
    return Assignment(target, {c.role: c.value_span for c in checked.columns}, checked.columns, "table")


def inspect(item: str, evidence: tuple[Evidence, ...], *, enabled: bool = True) -> Report:
    if not enabled:
        return Report("disabled", "冲突报告未启用")
    if len(evidence) != 2:
        return Report("unresolved", "当前冲突核验仅处理恰好两条相关技术记录")
    assignments: list[Assignment] = []
    sources: list[Span] = []
    for e in evidence:
        if e.header or columns.SEP.search(e.span.text):
            found = _table(item, e)
        else:
            # A replacement or withdrawal belongs to the chain verifier.
            step = chains.parse(item, e)
            found = None if step.kind in ("replace", "withdraw", "intermediate", "prior") else _text(item, e)
        if found is not None:
            assignments.append(found)
            sources.append(e.span)
    if len(assignments) < 2:
        return Report("unresolved", "未找到两条独立且已生效的指派")
    keys = {norm(a.target) for a in assignments}
    if len(keys) != len(assignments):
        return Report("duplicate", "多条指派实际指向同一柜位，不能报告冲突", tuple(assignments))
    return Report("conflict", "两条独立有效指派指向不同柜位", tuple(assignments), tuple(sources))
