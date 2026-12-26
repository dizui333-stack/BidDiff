"""Single-row table receipts. Column proposals never supply a cabinet value."""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import re
from typing import Any

from .audit import Catalog, Span, TableSpan, norm
from .proposals import MAX_BYTES
from .relations import CAB, CODE, ITEM, NONCURRENT, RISK, Evidence, read
from .scoped import _unique

KEYS = ITEM | {"对应采购项", "标的编号", "物料采购项", "物料项"}
TARGETS = CAB | {
    "柜位号",
    "启用柜位",
    "适用柜位",
    "执行柜位",
    "核定柜位",
    "配属柜位",
    "指派柜位",
    "柜号指派",
    "配属机柜",
}
LABELS = {
    "item": KEYS,
    "target": TARGETS | {"配属机柜"},
    "status": {
        "状态",
        "生效状态",
        "核准状态",
        "生效标记",
        "核定状态",
        "批复结论",
        "生效判别",
        "生效结论",
        "审批结论",
        "核批结果",
        "审批意见",
        "登记状态",
        "登记结论",
        "核定结果",
        "审批状态",
    },
    "note": {"备注", "备注信息", "变更说明", "审核说明", "登记说明", "备考"},
    "index": {"序号", "编号", "登记编号", "记录号", "行次", "单号"},
    "team": {"班组", "责任班组", "登记班组", "核医学班组", "归属班组"},
    "medium": {"气体介质"},
    "reviewer": {"复核人", "核准人", "登记人", "经办人"},
    "area": {"库区编号", "工艺区段", "防护分区", "分厂", "所属工段", "归属配电区"},
    "shield": {"屏蔽等级"},
    "temperature": {"温区等级"},
}
ROLES = {name: role for role, labels in LABELS.items() for name in labels}
ACTIVE = {
    "批准",
    "已生效",
    "生效",
    "已确认",
    "有效",
    "正式启用",
    "核准执行",
    "有效记录",
    "准予生效",
    "核准有效",
    "批准生效",
    "准予执行",
    "已核准生效",
}
NUMBER = re.compile(r"[0-9]{1,10}")
SEP = re.compile(r"[|｜]")


@dataclass(frozen=True)
class Column:
    index: int
    role: str
    label: str
    value: str
    header_span: tuple[int, int]
    value_span: tuple[int, int]


@dataclass(frozen=True)
class Check:
    code: str
    reason: str
    columns: tuple[Column, ...] = ()
    key: str = ""


def _scope(s: Span) -> tuple[int, str]:
    return s.doc, s.loc.rsplit(" · ", 1)[0]


def _header(catalog: Catalog, row: Span) -> Span | None:
    # Do not cross a paragraph, an unrelated header or a malformed intervening row.
    block: Span | None = None
    key = -1
    width = 0
    previous = -1
    for s in catalog.spans:
        if s is row:
            return block if s.idx == previous + 1 else None
        if s.role != "tech" or _scope(s) != _scope(row) or not SEP.search(s.text):
            block = None
            continue
        fields = SEP.split(s.text)
        labels = [norm(x) for x in fields]
        if any(label in ROLES for label in labels):
            block = s
            key = next((i for i, label in enumerate(labels) if label in KEYS), -1)
            width = len(fields)
        elif (
            s.idx != previous + 1
            or key < 0
            or len(fields) != width
            or not NUMBER.fullmatch(fields[key].strip())
        ):
            block = None
        previous = s.idx
    return None


def read_columns(catalog: Catalog, item: str) -> tuple[Evidence, ...]:
    return tuple(
        Evidence(e.span, _header(catalog, e.span)) if SEP.search(e.span.text) else e
        for e in read(catalog, item, set(ROLES))
    )


def request(item: str, ev: tuple[Evidence, ...]) -> dict[str, Any]:
    if len(ev) != 1 or ev[0].header is None:
        raise ValueError("需要唯一技术行及表头")
    header, row = ev[0].header, ev[0].span
    body = dict(
        item=item,
        doc=row.doc,
        header_row=header.idx,
        header_loc=header.loc,
        header=header.text,
        row=row.idx,
        loc=row.loc,
        text=row.text,
    )
    digest = sha256(
        json.dumps(body, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()
    return dict(**body, request_id=digest)


def propose(q: dict[str, Any]) -> dict[str, Any]:
    """Local proposer sees just one header/row pair and returns roles in column order."""
    return dict(
        request_id=q["request_id"],
        header_row=q["header_row"],
        row=q["row"],
        roles=[ROLES.get(norm(x), "unknown") for x in SEP.split(q["header"])],
    )


def ranges(row: Span) -> list[tuple[int, int]]:
    if not isinstance(row, TableSpan):
        return _ranges(row.text)
    if not row.cells or " | ".join(c[1] for c in row.cells).strip() != row.text:
        return []
    result = []
    end = 0
    for i, (col, value, a, b) in enumerate(row.cells, 1):
        if (
            i != col
            or not 0 <= a <= b <= len(row.text)
            or row.text[a:b] != value
            or a != end
        ):
            return []
        result.append((a, b))
        end = b + 3
    return result


def _ranges(text: str) -> list[tuple[int, int]]:
    result = []
    start = 0
    for value in SEP.split(text):
        left = start + len(value) - len(value.lstrip())
        result.append((left, left + len(value.strip())))
        start += len(value) + 1
    return result


def _auxiliary(label: str, role: str, value: str) -> bool:
    if (
        value in ACTIVE
        or NONCURRENT.search(value)
        or RISK.search(value)
        or re.search(
            r"柜位|柜号|审批|生效|改由|改为|暂缓|签发|核准|作废|取消|暂停|中止|放弃|替代|登记|分配|启用|执行|复核",
            value,
        )
    ):
        return False
    patterns = {
        "序号": r"[A-Za-z]|[0-9]{1,6}",
        "行次": r"[A-Za-z0-9-]{1,8}",
        "单号": r"[A-Za-z0-9-]{1,8}",
        "编号": r"[A-Za-z]{0,3}[0-9]{1,6}",
        "登记编号": r"REG[-_][0-9]{1,8}",
        "记录号": r"R[-_][0-9]{1,8}",
        "库区编号": r"[A-Za-z]{1,3}[0-9]{1,4}[-_][一-龥]{1,16}(?:区|间|库)",
        "工艺区段": r"[一-龥]{1,20}(?:区|间|站|段|窑)",
        "防护分区": r"[一-龥]{1,20}区",
        "气体介质": r"[一-龥]{1,20}",
        "复核人": r"[一-龥]{1,4}(?:工|工程师)",
        "核准人": r"[一-龥]{1,4}(?:工|工程师)",
        "登记人": r"[一-龥]{1,4}(?:工|工程师)",
        "经办人": r"[一-龥]{1,4}(?:工|工程师)",
        "屏蔽等级": r"[0-9]{1,3}(?:\.[0-9]{1,2})?mmPb",
        "温区等级": r"-?[0-9]{1,3}(?:℃|°C)(?:冷冻|深冷|冷藏)",
        "备注": r"[一-龥A-Za-z0-9]{1,24}",
        "备注信息": r"[一-龥A-Za-z0-9]{1,24}",
        "备考": r"[一-龥A-Za-z0-9]{1,24}",
        "分厂": r"[一-龥]{1,16}(?:区|厂|部)",
        "归属配电区": r"[一-龥]{1,16}(?:区|段|站|线)",
        "所属工段": r"[一-龥]{1,20}(?:区|间|站|段|窑)",
    }
    pattern = r"[一-龥]{1,16}(?:班|组)" if role == "team" else patterns.get(label)
    return bool(pattern and re.fullmatch(pattern, value))


def check(item: str, ev: tuple[Evidence, ...], reply: str | None) -> Check:
    if len(ev) != 1 or ev[0].header is None:
        return Check("scope", "只允许唯一技术行与同表表头")
    q = request(item, ev)
    if (
        not reply
        or len(reply.encode()) > 1024
        or len(json.dumps(q, ensure_ascii=False).encode()) > MAX_BYTES
    ):
        return Check("budget", "缺少列提议或表格超出单次预算")
    try:
        proposed = json.loads(reply, object_pairs_hook=_unique)
    except (ValueError, RecursionError):
        return Check("format", "列提议无法解析")
    if (
        not isinstance(proposed, dict)
        or set(proposed) != {"request_id", "row", "header_row", "roles"}
        or type(proposed["row"]) is not int
        or type(proposed["header_row"]) is not int
        or not isinstance(proposed["roles"], list)
    ):
        return Check("format", "列提议只允许请求摘要、两处行号及有序角色")
    if any(q[k] != proposed[k] for k in ("request_id", "row", "header_row")):
        return Check("stale", "行号或原文已变化")
    return inspect_row(item, ev[0], proposed["roles"])


def inspect_row(
    item: str,
    evidence: Evidence,
    proposed: list[str] | None = None,
    *,
    chain: bool = False,
    joint: bool = False,
) -> Check:
    """Validate every column before exposing a historical row or a revision."""
    h, r = evidence.header, evidence.span
    if (
        not h
        or h.role != "tech"
        or r.role != "tech"
        or _scope(h) != _scope(r)
        or not 0 <= h.idx < r.idx
        or h.loc == r.loc
        or len(h.text) > 1200
    ):
        return Check("scope", "表头须在同一技术附件和表内，且早于数据行")
    if isinstance(r, TableSpan) and r.header_loc != h.loc:
        return Check("scope", "表头位置不一致")
    heads, values = ranges(h), ranges(r)
    if (
        len(heads) < 2
        or len(heads) != len(values)
        or any(a == b for a, b in heads + values)
    ):
        return Check("width", "表头和数据行宽度不符或存在空单元格")
    labels = [norm(h.text[a:b]) for a, b in heads]
    if len(set(labels)) != len(labels) or any(k not in ROLES for k in labels):
        return Check("header", "存在重名或未知列，不能跳过审批或备注")
    roles = [ROLES[k] for k in labels]
    if (
        (proposed is not None and roles != proposed)
        or roles.count("item") != 1
        or roles.count("target") != 1
        or roles.count("status") > 1
    ):
        return Check("roles", "角色错位或主键、柜位、状态列不唯一")
    cols = tuple(
        Column(i, roles[i], h.text[a:b], r.text[c:d], (a, b), (c, d))
        for i, ((a, b), (c, d)) in enumerate(zip(heads, values, strict=True))
    )
    target = cols[roles.index("target")].value
    if cols[roles.index("item")].value != item:
        return Check("entity", "主键与完整采购项编号不符", cols)
    if not re.fullmatch(CODE, target) or any(
        norm(c.value) == norm(target) for c in cols if c.role != "target"
    ):
        return Check("target", "柜号格式错误或与其他列混用", cols)
    revision = prior = False
    for col, label in zip(cols, labels, strict=True):
        if col.role in ("item", "target"):
            continue
        if (
            col.role == "index"
            and not joint
            and (col.value == item or _auxiliary(label, col.role, target))
        ):
            return Check(
                "index", "索引与采购项重复或柜号也符合索引格式，无法排除错列", cols
            )
        if col.role == "note":
            if chain and col.value in ("已登记", "已分配", "初始备料方案"):
                prior = True
                continue
            if re.search(r"撤|变更|替代|改由|改为|作废|取消", col.value):
                if revision:
                    return Check("inactive", "重复变更或状态列含变更", cols)
                revision = True
                continue
            if re.search(
                r"待|未|暂缓|条件|仅登记|已登记|已分配|仅供参考",
                col.value,
            ):
                return Check("inactive", "备注含未决或变更语", cols)
            continue
        if col.role == "status":
            if re.search(r"撤|变更|替代|改由|改为|作废|取消", col.value):
                if revision or col.role != "note":
                    return Check("inactive", "重复变更或状态列含变更", cols)
                revision = True
                continue
            if chain and col.value in ("已登记", "已分配", "初始备料方案"):
                prior = True
                continue
            if col.value in ACTIVE:
                continue
            if (
                label == "登记说明"
                and re.fullmatch(r"[一-龥]{1,12}(?:组提报|班常规配置)", col.value)
                and not RISK.search(col.value)
                and not NONCURRENT.search(col.value)
            ):
                continue
            return Check("inactive", "状态或备注无法确认当前生效", cols)
        if not _auxiliary(label, col.role, col.value):
            return Check("auxiliary", "辅助列内容与表头不符或含限制语", cols)
    if prior:
        if revision or any(c.value in ACTIVE for c in cols):
            return Check("inactive", "原始登记与生效或变更状态混杂", cols)
        return Check("prior", "仅可用作被撤销的原始记录", cols, target)
    if revision:
        return Check("revision", "存在撤销或变更，须核对完整变更链", cols)
    return Check("table", "逐列核对表头、采购项、柜号及生效信息", cols, target)
