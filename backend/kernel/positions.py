"""Reconstruct a single technical assignment from all original clauses."""

from __future__ import annotations

import re
from dataclasses import dataclass
from .audit import norm
from .relations import CODE

Range = tuple[int, int]
Ranges = dict[str, Range]
TOKEN = re.compile(
    rf"(?:柜位|柜号)[ \t]*({CODE})(?![A-Za-z0-9_-])|"
    rf"(?<![A-Za-z0-9_-])({CODE})[ \t]*(?:柜位|柜号)"
)
ENTITY = re.compile(r"采购项[ \t]*([0-9]{1,10})(?![A-Za-z0-9_-])")


@dataclass(frozen=True)
class Part:
    start: int
    end: int
    text: str

    def contains(self, span: Range) -> bool:
        return self.start <= span[0] < span[1] <= self.end


def parts(text: str) -> list[Part]:
    result = []
    for m in re.finditer(r"[^，,；;。.:：]+", text):
        raw = m[0]
        if body := raw.strip(" \t"):
            start = m.start() + len(raw) - len(raw.lstrip(" \t"))
            result.append(Part(start, start + len(body), body))
    return result


def tokens(text: str) -> list[tuple[str, Range]]:
    return [(m[g], m.span(g)) for m in TOKEN.finditer(text) for g in (1, 2) if m[g]]


# A cabinet marker must consume exactly one complete, labelled identifier.
CAB = rf"(?:(?:柜位|柜号)[ \t]*{CODE}|{CODE}[ \t]*(?:柜位|柜号))"
WHO = r"采购项[ \t]*[0-9]{1,10}[ \t]*"
# Descriptions cannot introduce an instruction, an unparsed actor or a condition.
DETAIL = r"[\u4e00-\u9fff、]{1,80}"
GUARD = re.compile(
    r"若|假|如|待|需|须|拟|暂|未|仅|可|或|撤|禁|除|停|改|取消|无效|失效|"
    r"生效|负责|执行|启用|指派|供货|出库|分配|审批|批准|条件|采购项|柜位|柜号|"
    r"否|拒|建议|计划|前提|之后|通过|备选|备用|历史|放弃|方能|方才|避免|视情况|不(?!锈钢)|"
    r"中止|终止|搁置|审查|核准|验收|满足|合格|签字|生效|作废|废止|禁止|变更|另行|失效|推迟"
)
# Match a clause's role, never remove a negative word from the whole paragraph.
CONTEXT = re.compile(
    rf"(?:(?:针对)?{WHO}|关于{WHO}的柜位配置说明|据现场装配规程|"
    r"经(?P<detail>[\u4e00-\u9fff]{1,12}(?:组|处|科|办))(?:现场核定|最终批复))"
)
EXCLUDED = re.compile(
    rf"(?:(?:此前曾提出的备选|此前曾列入备选的|原拟选用的)?[ \t]*{CAB}[ \t]*"
    rf"(?:因待复核(?P<pending>{DETAIL})已被正式放弃|因(?P<failed>{DETAIL})检测未达(?P<level>{DETAIL})标准已予明确排除|"
    rf"因尚需等待(?P<waiting>{DETAIL})复核而暂不启用|已被正式放弃|已(?:明确)?排除|仅用于存储(?P<storage>{DETAIL}))"
    rf"|前期方案会曾将[ \t]*{CAB}[ \t]*列为备选方案讨论但未获采纳"
    rf"|排除存在(?P<reason>{DETAIL})的[ \t]*{CAB}"
    rf"|{WHO}不采用尚未完成(?P<test>{DETAIL})的[ \t]*{CAB})"
)
CONFIRM = re.compile(
    r"该安排已经设计院会签生效|批复文件即时生效|已批准执行|现已核准执行|即时生效|现已正式生效"
)
# Action and status are captured separately so a proposed action cannot point
# at a mention in the old cabinet's explanation.
ACTIVE = tuple(
    re.compile(pattern)
    for pattern in (
        rf"(?:{WHO})?(?:现由|正式由|由)[ \t]*{CAB}[ \t]*(?P<action>(?:直接|统一)?(?:供货|出库|领用|调拨)|执行备料|执行供货)",
        rf"(?:现由|故本项目直接采用|而是确定由)(?P<status>已完成全部审批|已通过全部审批|已正式投运)的[ \t]*{CAB}[ \t]*(?P<action>正式生效执行|正式执行|执行备料)",
        rf"该采购项现正式改由[ \t]*{CAB}[ \t]*(?P<action>执行供货)并(?P<status>立即生效)",
        rf"(?:而)?{WHO}(?:所需设备则)?正式分配至[ \t]*{CAB}[ \t]*(?P<action>执行备料)",
        rf"正式启用[ \t]*{CAB}[ \t]*(?P<action>承担该项备料)",
        rf"{WHO}(?P<action>确定采用)[ \t]*{CAB}",
        rf"(?:而[ \t]*)?{CAB}[ \t]*则(?P<action>正式负责){WHO}的全部供货与备料",
        rf"{CAB}[ \t]*根据(?P<detail>{DETAIL})施工图(?P<action>正式承担){WHO}的备料供应工作",
        rf"{CAB}[ \t]*(?P<action>负责承接)包含(?P<detail>{DETAIL})在内的{WHO}全部现场装配与供货任务",
        rf"{WHO}（(?:包含|含)(?P<detail>{DETAIL})）经核定(?P<action>正式分配至)[ \t]*{CAB}[ \t]*并(?P<status>即时执行)",
        rf"{WHO}（(?:包含|含)(?P<detail>{DETAIL})）经总包方审定由[ \t]*{CAB}[ \t]*(?P<action>执行备料)",
    )
)


def _safe(m: re.Match[str]) -> bool:
    return not any(
        GUARD.search(v)
        for k, v in m.groupdict().items()
        if v and k not in ("action", "status")
    )


def reconstruct(text: str, item: str, cabinet: str) -> tuple[str, Ranges]:
    """Use the receipt alone for semantics. Supplied offsets are checked later."""
    ids = list(ENTITY.finditer(text))
    if len(ids) != 1 or ids[0][1] != item:
        return "entity", {}
    codes = tokens(text)
    if not codes:
        return "anchor", {}
    if len(codes) > 2 or len({norm(c) for c, _ in codes}) != len(codes):
        return "multiple", {}
    bounds = dict(codes)
    if cabinet not in bounds:
        return "mismatch", {}
    spans = {"item": ids[0].span(1), "target": bounds[cabinet]}
    segments = parts(text)
    if (
        not segments
        or len(segments) > 6
        or re.search(r"[。.]\s*\S|[，,；;:：]\s*$", text)
    ):
        return "unproven", {}
    other = next((s for c, s in codes if c != cabinet), None)
    subject = False
    for i, part in enumerate(segments):
        s = part.text
        if part.contains(bounds[cabinet]):
            if not (subject or part.contains(spans["item"])):
                return "entity", {}
            if "该采购项" in s and "exclusion" not in spans:
                return "unproven", {}
            for pattern in ACTIVE:
                m = pattern.fullmatch(s)
                if m and _safe(m):
                    break
            else:
                return ("inactive" if GUARD.search(s) else "unproven"), {}
            spans["clause"] = (part.start, part.end)
            for role in ("action", "status"):
                if m.groupdict().get(role):
                    spans[role] = (part.start + m.start(role), part.start + m.end(role))
        elif other and part.contains(other):
            exclusion = EXCLUDED.fullmatch(s)
            if not exclusion or not _safe(exclusion):
                return "multiple", {}
            spans.update(other=other, exclusion=(part.start, part.end))
        elif CONFIRM.fullmatch(s) and i == len(segments) - 1 and "clause" in spans:
            spans["confirmation"] = (part.start, part.end)
        elif (
            (context := CONTEXT.fullmatch(s))
            and _safe(context)
            and "clause" not in spans
        ):
            pass
        else:
            return ("inactive" if GUARD.search(s) else "unproven"), {}
        subject |= part.contains(spans["item"])
    if "action" not in spans or (other and "exclusion" not in spans):
        return "unproven", {}
    if (
        text[spans["action"][0] : spans["action"][1]] == "确定采用"
        and "confirmation" not in spans
    ):
        return "unproven", {}
    return "accepted", spans
