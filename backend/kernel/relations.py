"""V3.2 scoped relation receipts. Neither labels nor other attachments are inputs."""

from __future__ import annotations
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from typing import Any
from unicodedata import normalize
from .audit import Catalog, Hit, Receipt, Span, extract, norm
from .scoped import explicit

ITEM = {"采购项", "采购项编号", "采购编号", "清单项", "项目号", "条目编号"}
CAB = {
    "柜位",
    "安装位置",
    "柜号",
    "分配柜位",
    "拟定柜位",
    "对应柜位",
    "起始柜位",
    "领用柜位",
}
CODE = r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}"
# Scope exclusions apply equally to headings, row annotations and revisions.
NONCURRENT = re.compile(
    r"过期|失效|历史|样例|曾|以往|原先|此前已|一度|旧版|旧设备|旧安排说明|原定|原来|原由|原按|原配|原使用|原分配|原应|原从|原本|原始方案|改前"
    r"|避免|防止|切勿|严禁|禁止|拒绝|无效|无须由|无需|无意|不应|暂缓|预案|草案|设想|假如|假设|疑问|有条件|未经|须经|除非|可能|建议|提议|考虑|取消撤销"
)
RISK = re.compile(
    r"不|未|待|停|暂|拟|若|仅|无效|失效|取消|停止|备选|备用|备查|禁|撤|作废|取代|替换|变更|改用|另|除|条件|否|忽略|通过|待定|预案|提议|建议|可能|原方案|计划|假设|试用|参考|示例|历史|过期|样例|样本号|尚|需确认|需审批|原定|视情况|驳回|拒绝|延期|废止|疑问"
)


@dataclass(frozen=True)
class Evidence:
    span: Span
    header: Span | None = None


def cells(span: Span) -> list[str]:
    return [x.strip() for x in normalize("NFKC", span.text).split("|")]


def read(
    catalog: Catalog, item: str, header_labels: set[str] | None = None
) -> tuple[Evidence, ...]:
    token = re.compile(r"(?<![A-Za-z0-9_-])" + re.escape(item) + r"(?![A-Za-z0-9_-])")
    headers: dict[tuple[int, str], Span] = {}
    result = []
    for s in catalog.spans:
        if s.role != "tech":
            continue
        scope = (s.doc, s.loc.rsplit(" · ", 1)[0])
        text = normalize("NFKC", s.text)
        if "|" in text:
            fields = {norm(x) for x in cells(s)}
            labels = ITEM | CAB if header_labels is None else ITEM | CAB | header_labels
            if fields & labels and not token.search(text):
                headers[scope] = s
                continue
        else:
            headers.pop(scope, None)
        if token.search(text):
            result.append(Evidence(s, headers.get(scope)))
    return tuple(result)


@dataclass(frozen=True)
class Fact:
    kind: str
    target: str = ""
    old: str = ""


UNKNOWN = Fact("uncertain")


def table(item: str, e: Evidence, *, auxiliary: bool = False) -> Fact:
    h = e.header
    if (
        h is None
        or h.doc != e.span.doc
        or h.role != "tech"
        or h.idx >= e.span.idx
        or h.loc.rsplit(" · ", 1)[0] != e.span.loc.rsplit(" · ", 1)[0]
    ):
        return UNKNOWN
    labels = [norm(x) for x in cells(h)]
    values = cells(e.span)
    if auxiliary and len(set(labels)) != len(labels):
        return UNKNOWN
    keys = [i for i, x in enumerate(labels) if x in ITEM]
    targets = [i for i, x in enumerate(labels) if x in CAB]
    if (
        len(keys) != 1
        or len(targets) != 1
        or len(labels) != len(values)
        or not all(values)
    ):
        return UNKNOWN
    code = values[targets[0]]
    if values[keys[0]] != item or not re.fullmatch(CODE, code):
        return UNKNOWN
    for i, (label, value) in enumerate(zip(labels, values, strict=True)):
        if i in (keys[0], targets[0]):
            continue
        if label in ("状态", "生效状态"):
            if value not in ("批准", "已生效", "生效", "已确认", "有效"):
                return UNKNOWN
        elif auxiliary and label == "编号":
            if not re.fullmatch(r"[A-Za-z]{0,3}[0-9]{1,6}", value):
                return UNKNOWN
        elif auxiliary and label == "登记班组":
            if (
                not re.fullmatch(r"[\u4e00-\u9fff]{1,16}(?:班|组)", value)
                or RISK.search(value)
                or NONCURRENT.search(value)
            ):
                return UNKNOWN
        elif label not in (
            "序号",
            "责任班组",
            "班组",
            "登记说明",
            "备注",
            "物料名称",
            "名称",
            "数量",
            "型号",
            "单位",
            "部门",
            "负责人",
            "说明",
        ):
            return UNKNOWN
        elif (
            NONCURRENT.search(value)
            or RISK.search(value)
            or re.search(r"柜位|柜号|[A-Za-z]+[-_]\d+", value)
        ):
            return UNKNOWN
    return Fact("table", code)


# A signed change identifies both endpoints. Order in the file does not decide precedence.
PREFIX = r"(?:[\u4e00-\u9fff()]{0,20}(?:说明|核查意见|意见|通知|纪要|通报|确认函|备忘|核对单|备货单|联络单|反馈|确认)(?:第[0-9一二三四五六七八九十]{1,5}条|\([\u4e00-\u9fff]{1,15}\))?[:,])?"
CHANGE = re.compile(r"撤销|作废|取消|废止")


def interpret(item: str, e: Evidence, *, tables: bool = True) -> Fact:
    s = e.span
    if s.role != "tech" or len(s.text) > 1200:
        return UNKNOWN
    t = re.sub(r"\s+", "", normalize("NFKC", s.text))
    key = re.escape(item)
    if "|" in t and e.header:
        return table(item, e) if tables else UNKNOWN
    if NONCURRENT.search(t) or re.search(r"[。\n].", t) or "忽略" in t:
        return UNKNOWN
    if CHANGE.search(t):
        withdrawn = re.fullmatch(
            rf"{PREFIX}(?:因[\u4e00-\u9fff]{{1,12}},)?现撤销采购项{key}(?:占用|使用)?柜位({CODE})(?:的既有安排|的安排)?[,;]替代(?:备料)?柜位(?:尚未确定|未定|待定)(?:,待另行复核)?。?",
            t,
        )
        if withdrawn:
            return Fact("withdraw", "", withdrawn[1])
        if re.search(
            r"未|拟|若|暂|仅|不|禁止|条件|建议|预案|是否|待批|可能|无效|尚需|提议|计划|假设|勿|否认|取消撤销",
            t.replace("尚未确定", "").replace("未定", ""),
        ):
            return UNKNOWN
        lead = rf"{PREFIX}(?:因[\u4e00-\u9fff]{{1,12}},)?(?:现|兹)?(?:撤销|取消)?(?:此前表格中为|关于)?采购项{key}"
        before = rf"{lead}[:,]?(?:此前配货表所列|指定的|占用|原)?(?:柜位|柜号|柜)({CODE})(?:之安排|安排|的既有安排)?"
        m = re.fullmatch(
            before
            + r"(?:业已|已)?(?:撤销作废|作废|撤销|取消|废止)?[,;](?:经[\u4e00-\u9fff]{1,12}审定,)?(?:该项)?(?:现)?(?:统一)?(?:改由|改接|改至)(?:柜位|柜号)?("
            + CODE
            + r")(?:柜|承接供货|供货|备料|出库)?。?",
            t,
        )
        if m and norm(m[1]) != norm(m[2]):
            return Fact("replace", m[2], m[1])
        m = re.fullmatch(
            before
            + r"(?:已)?(?:撤销|取消|作废)?[,;](?:替代|新)(?:备料)?柜位(?:尚未确定|未定|待定)(?:,待另行复核)?。?",
            t,
        )
        if m:
            return Fact("withdraw", "", m[1])
        return UNKNOWN
    if RISK.search(t.replace("无须转仓", "")) or re.search("此前|原柜位", t):
        return UNKNOWN
    legacy = extract("mapping", item, s)
    if len(legacy) == 1 and len(legacy[0]) == 1 and not re.search("[;。].", t):
        return Fact("assign", legacy[0][0])
    if cabinet := explicit(item, s):
        return Fact("assign", cabinet)
    # Recognize a constrained subject, binding predicate, cabinet and fulfilment verb.
    subject = rf"{PREFIX}(?:经[\u4e00-\u9fff]{{1,10}}核实,)?采购项{key}(?:\(型号{CODE}\))?(?:(?:所需|所列|的)[\u4e00-\u9fff]{{1,10}})?"
    route = r"(?:统一)?(?:先|直接|应|按既定方案)?(?:从|由|按|自|归入|分配至)"
    action = r"(?:直接|统一|组织|安排|办理|启动)?(?:配发|出库|出库装配|领用|建账调配|登记流转|调拨流程|备料|供货|提货|调配|配货|支取)"
    tail = r"(?:,无须转仓|,后续依(?:沿用表流转|沿用与例外规则执行))?。?"
    for pattern in (
        rf"{subject}{route}(?:柜位|柜号)({CODE}){action}{tail}",
        rf"{subject}的?(?:起始|初始)?(?:对应|配货|安装)?(?:柜位|柜号|安装位置)(?:定为|为|:)({CODE}){tail}",
    ):
        match = re.fullmatch(pattern, t)
        if match:
            return Fact("assign", match[1])
    return UNKNOWN


@dataclass(frozen=True)
class Mapping:
    state: str
    reason: str
    sources: tuple[Span, ...]
    key: str = ""

    def page(self, item: str) -> Receipt:
        if self.state != "bound" or len(self.sources) != 1 or not self.key:
            raise ValueError("没有唯一有效映射")
        return Receipt(
            "mapping", item, 0, 1, (Hit(self.sources[0], (self.key,)),), True
        )


def resolve(
    item: str,
    evidence: tuple[Evidence, ...],
    *,
    tables: bool = True,
    changes: bool = True,
) -> Mapping:
    spans = tuple(e.span for e in evidence)
    if not spans:
        return Mapping("review", "未找到完整编号", ())
    facts = [interpret(item, e, tables=tables) for e in evidence]
    if UNKNOWN in facts:
        return Mapping("review", "条件、否定、表头或措辞无法确认", spans)
    revisions = [f for f in facts if f.old]
    if revisions and (not changes or len(revisions) > 1):
        return Mapping("review", "多次变更或未启用变更处理，需确认先后", spans)
    if revisions and not revisions[0].target:
        return Mapping("review", "旧安排已撤销，替代柜位未定", spans)
    retired = {norm(f.old) for f in revisions}
    active = [
        (s, f.target)
        for s, f in zip(spans, facts, strict=True)
        if norm(f.target) not in retired
    ]
    if len({norm(x) for _, x in active}) > 1:
        return Mapping("ambiguous", "有效记录指向不同柜位", tuple(s for s, _ in active))
    if len(active) != 1:
        return Mapping("review", "重复记录或未找到生效版本", spans)
    span, key = active[0]
    return Mapping(
        "bound", "核实撤销及替代关系" if revisions else "唯一有效柜位", (span,), key
    )


def probe(item: str, evidence: tuple[Evidence, ...]) -> dict[str, Any]:
    body = dict(
        item=item,
        evidence=[
            dict(row=i, text=e.span.text, header=e.header.text if e.header else None)
            for i, e in enumerate(evidence)
        ],
    )
    digest = sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    return dict(**body, request_id=digest)


def verified(
    req: dict[str, Any], reply: object, evidence: tuple[Evidence, ...]
) -> bool:
    if (
        not isinstance(reply, dict)
        or set(reply) != {"request_id", "row", "cabinet"}
        or type(reply["row"]) is not int
    ):
        return False
    i = reply["row"]
    if (
        req != probe(req["item"], evidence)
        or req["request_id"] != reply["request_id"]
        or not 0 <= i < len(evidence)
    ):
        return False
    decision = resolve(req["item"], evidence)
    return (
        decision.state == "bound"
        and decision.sources == (evidence[i].span,)
        and decision.key == reply["cabinet"]
    )
