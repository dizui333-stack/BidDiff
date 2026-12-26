"""Independent checks for proposed bindings in a single technical statement.

The proposer supplies the row and cabinet. The checker never searches for a
different answer, consults the old resolver, or trusts a provider's verdict.
"""

from __future__ import annotations
from dataclasses import asdict, dataclass
import json
import re
from .audit import Receipt
from .relations import CODE, Evidence, Mapping, probe

MAX_BYTES = 2048
# Closed vocabulary on both sides of the *proposed* identifier. Unknown
# modifiers are not discarded. Preserve whitespace inside codes and IDs.
SUBJECT = (
    r"(?:兹核定|经核定[,，]?|经确认[,，]?|凡|现核准|兹确认|经批准[,，]?)?采购项[ \t]*"
)
OBJECT = (
    r"(?:(?:所需|所涉|所列|所属|的)(?:物资|物料|器具|备件|设备|材料|配件|货物|部件))?"
)
LINK = r"(?:统一|悉数|全部|一律|概|均|直接)?(?:着落于|归于|依照|依|由|从|按|自)(?:柜位|柜号)"
ACTION = r"(?:项下|径行|直接|统一|办理|集中)?(?:核拨|支取|配发|领取|领用|出库|供货|发放|调拨)"
CLOSE = r"(?:[,，](?:余者免议|无须另行请示|无需另行请示|无须转仓))?[。.]?"
RISK = re.compile(
    r"撤销|作废|废止|取消|停用|变更|替换|改由|改用|改接|失效|过期|原计划|曾经|历史"
)
CONDITION = re.compile(
    r"不|未|拟|若|暂|仅|待|严禁|禁止|避免|条件|备选|尚|假设|除非|建议|预案|可能|视情况|方可|忽略"
)


@dataclass(frozen=True)
class Claim:
    request_id: str
    row: int
    cabinet: str

    def page(self, item: str, ev: tuple[Evidence, ...]) -> Receipt:
        check = certify(item, ev, asdict(self))
        if not check.claim:
            raise ValueError(check.reason)
        return Mapping("bound", check.reason, (ev[self.row].span,), self.cabinet).page(
            item
        )


@dataclass(frozen=True)
class Check:
    code: str
    reason: str
    claim: Claim | None = None
    anchor: tuple[int, int] | None = None


def certify(item: str, ev: tuple[Evidence, ...], reply: object) -> Check:
    if len(ev) != 1:
        return Check("scope", "需唯一候选，不能跳过缺失、冲突或变更记录")
    span = ev[0].span
    if span.role != "tech" or ev[0].header or "|" in span.text or "｜" in span.text:
        return Check("source", "仅核验技术响应中的独立段落")
    req = probe(item, ev)
    if len(json.dumps(req, ensure_ascii=False).encode()) > MAX_BYTES:
        return Check("budget", "候选超过预算，不截断原文")
    if (
        not isinstance(reply, dict)
        or set(reply) != {"request_id", "row", "cabinet"}
        or type(reply["row"]) is not int
        or type(reply["cabinet"]) is not str
    ):
        return Check("format", "字段或类型不合法")
    if reply["request_id"] != req["request_id"]:
        return Check("stale", "请求与当前原文不一致")
    c = Claim(reply["request_id"], reply["row"], reply["cabinet"])
    if c.row == -1 and not c.cabinet:
        return Check("abstain", "提议方没有指定柜位")
    if c.row != 0 or not re.fullmatch(CODE, c.cabinet):
        return Check("format", "候选行或柜位格式错误")
    text = span.text
    if RISK.search(text):
        return Check("revision", "撤销、时效或变更信息需核对")
    if CONDITION.search(text):
        return Check("conditional", "存在否定、限制或未决条件")
    entity = re.escape(item)
    if not re.fullmatch("[0-9]{1,10}", item) or not re.search(
        rf"采购项[ \t]*{entity}(?![a-zA-Z0-9_-])", text
    ):
        return Check("entity", "采购项编号不匹配")
    match = re.search(
        rf"(?:柜位|柜号)[ \t]*({re.escape(c.cabinet)})(?![a-zA-Z0-9_-])|"
        rf"(?<![a-zA-Z0-9_-])({re.escape(c.cabinet)})[ \t]*(?:柜位|柜号)", text
    )
    if not match:
        return Check("anchor", "原文中没有提议的完整柜号")
    group = 1 if match.group(1) is not None else 2
    start, end = match.span(group)
    left = text[:start].strip(" \t")
    right = text[end:].strip(" \t")
    left_ok = re.fullmatch(rf"{SUBJECT}{entity}[ \t]*{OBJECT}[,，]?{LINK}", left)
    right_ok = re.fullmatch(ACTION + CLOSE, right)
    reverse_left = re.fullmatch(
        r"(?:由)?(?:柜位|柜号)?[ \t]*", left
    ) and re.fullmatch(
        rf"(?:负责|承接){entity}(?:所需|全部|所列)?{OBJECT}(?:的)?", right
    )
    post_left = re.fullmatch(rf"{SUBJECT}{entity}[ \t]*(?:由|从|按)", left) and right_ok
    if not ((left_ok and right_ok) or reverse_left or post_left):
        return Check(
            "unproven",
            "柜号存在，但整句无法证明其为生效的起始柜位",
            anchor=(start, end),
        )
    return Check("accepted", "编号、唯一候选和整句领用关系均已核实", c, (start, end))
