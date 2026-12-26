"""Bounded quote verification. Only Tariffs sees the authorized terms document."""

from dataclasses import asdict, dataclass
from decimal import Decimal, localcontext
import re
from typing import Any


def money(value: str) -> Decimal:
    if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,2})?", value):
        raise ValueError("金额应为非负数，最多两位小数")
    return Decimal(value)


@dataclass(frozen=True)
class Invoice:
    item: str
    quantity: str
    unit: str
    total: str
    key: str
    loc: str


@dataclass(frozen=True)
class Clause:
    doc: int
    loc: str
    text: str


@dataclass(frozen=True)
class Page:
    key: str
    item: str
    offset: int
    hit: Clause | None
    total: int
    supported: bool


KEY = r"[A-Za-z0-9_-]{1,64}"
PREFIX = re.compile(rf"【({KEY})】\s*第\s*([0-9A-Za-z.-]+)\s*项\s*[:：]\s*")
LABELS = {
    "consistent": "金额相符",
    "inconsistent": "金额不符",
    "inconclusive": "未完成",
    "ambiguous": "条款冲突",
    "missing": "缺少证据",
}


class Tariffs:
    """Index one document once. Unparsed lines preclude a completeness claim."""

    def __init__(self, doc: Any) -> None:
        self._index: dict[tuple[str, str], list[Clause]] = {}
        self._supported = bool(doc and doc.parsed["blocks"])
        if doc:
            for block in doc.parsed["blocks"]:
                text = block["text"].strip()
                m = PREFIX.match(text)
                if not m or len(PREFIX.findall(text)) != 1:
                    self._supported = False
                    continue
                self._index.setdefault((m[1], m[2]), []).append(
                    Clause(doc.id, block["loc"], text)
                )

    def dependency(
        self, key: str, item: str
    ) -> tuple[bool, tuple[tuple[str, str], ...]]:
        """Compare the complete indexed bucket, including absence and duplicates."""
        return self._supported, tuple(
            (r.loc, r.text) for r in self._index.get((key, item), [])
        )

    def query(self, key: str, item: str, offset: int) -> Page:
        hits = self._index.get((key, item), [])
        if offset < 0 or (offset and offset >= len(hits)):
            raise ValueError("无效条款页")
        return Page(
            key,
            item,
            offset,
            hits[offset] if hits else None,
            len(hits),
            self._supported,
        )


def verdict(state: str, reason: str) -> dict[str, Any]:
    return dict(state=state, status=LABELS[state], reason=reason, proof=[], trace=[])


def invoice_for(item: str, quote: dict[str, Any] | None) -> Invoice | dict[str, Any]:
    if not quote or not quote["rows"]:
        return verdict("missing", "未找到报价行")
    if len(quote["rows"]) != 1:
        return verdict("inconclusive", "同一采购项存在多条报价，需人工核对")
    row = quote["rows"][0]
    if not row.get("pricing") or row["item"] != item:
        return verdict("inconclusive", "报价项号或计价表头不明确")
    unit, total, key = row["pricing"]
    return Invoice(item, row["fields"][2], unit, total, key, row["loc"])


@dataclass(frozen=True)
class Query:
    key: str
    offset: int = 0


def _check(row: Invoice, pages: list[Page]) -> Query | dict[str, Any]:
    """Replay only received pages, requiring a unique complete match at each hop."""
    try:
        if not re.fullmatch(r"[0-9]{1,16}(?:\.[0-9]{1,6})?", row.quantity):
            raise ValueError
        unit, total = money(row.unit), money(row.total)
        with localcontext() as ctx:
            ctx.prec = 48
            computed = Decimal(row.quantity) * unit
    except ValueError:
        return verdict("inconclusive", "数量、单价或小计缺失，含公式或精度不受支持")
    if computed != total:
        return verdict(
            "inconsistent",
            f"{row.quantity} × {row.unit} = {computed} 元，报价小计为 {row.total} 元",
        )
    key = row.key
    if key == "-":
        return verdict(
            "consistent",
            f"{row.quantity} × {row.unit} = {row.total} 元，已核对行内小计",
        )
    seen: set[str] = set()
    index = 0
    while True:
        if not re.fullmatch(KEY, key):
            return verdict("inconclusive", "单价依据缺失或编号不受支持")
        if key in seen:
            return verdict("inconclusive", f"发现循环转引，已查过 {key}")
        seen.add(key)
        if index == len(pages):
            return Query(key)
        total_hits = pages[index].total
        hits = []
        for offset in range(max(1, total_hits)):
            if index == len(pages):
                return Query(key, offset)
            page = pages[index]
            index += 1
            if (page.key, page.item, page.offset, page.total) != (
                key,
                row.item,
                offset,
                total_hits,
            ):
                raise ValueError("条款回执与上一步不符")
            if not page.supported:
                return verdict("inconclusive", "未提供可完整解析的单价条款文件")
            if not total_hits:
                return verdict("missing", f"未找到 {key} 中第 {row.item} 项的条款")
            m = PREFIX.match(page.hit.text) if page.hit else None
            if not page.hit or not m or (m[1], m[2]) != (key, row.item):
                raise ValueError("条款原文与回执不符")
            hits.append(page.hit.text[m.end() :])
        if len(hits) > 1:
            if len(set(hits)) == 1:
                return verdict("inconclusive", f"{key} 存在重复记录，无法确认唯一来源")
            return verdict(
                "ambiguous", f"{key} 存在 {len(hits)} 条适用记录，需人工核对"
            )
        link = re.fullmatch(rf"转引【({KEY})】。", hits[0])
        if link:
            key = link[1]
            continue
        price = re.fullmatch(
            r"执行单价\s*([0-9]{1,16}(?:\.[0-9]{1,2})?)\s*元。", hits[0]
        )
        if not price:
            return verdict("inconclusive", f"{key} 包含条件或未支持的表述，请人工确认")
        if money(price[1]) != unit:
            return verdict(
                "inconsistent", f"{key} 要求单价 {price[1]} 元，报价为 {row.unit} 元"
            )
        return verdict(
            "consistent",
            f"{key} 单价相符，{row.quantity} × {row.unit} = {row.total} 元",
        )


class PricePlan:
    """The scheduler can execute one page at a time, interleaved with other items."""

    def __init__(
        self, row: Invoice, policy: str = "adaptive", budget: int = 12
    ) -> None:
        if policy not in ("adaptive", "fixed", "first_page"):
            raise ValueError("未知策略")
        self.row = row
        self.policy = policy
        self.budget = budget
        self.pages: list[Page] = []

    def next_step(self) -> Query | dict[str, Any]:
        result = _check(self.row, self.pages)
        if isinstance(result, Query):
            if len(self.pages) >= self.budget:
                result = verdict("inconclusive", "已用完条款查询预算")
            elif self.policy == "fixed" and result.key != self.row.key:
                result = verdict("inconclusive", "固定查询只核对初始条款")
            elif self.policy == "first_page" and result.offset:
                result = verdict("inconclusive", "未读取后续条款页")
            else:
                return result
        result.update(
            invoice=asdict(self.row),
            proof=[asdict(p.hit) for p in self.pages if p.hit],
            trace=[
                dict(key=p.key, offset=p.offset, total=p.total, supported=p.supported)
                for p in self.pages
            ],
        )
        return result


def assess(
    row: Invoice, tools: Tariffs, policy: str, budget: int = 12
) -> dict[str, Any]:
    plan = PricePlan(row, policy, budget)
    while isinstance(step := plan.next_step(), Query):
        plan.pages.append(tools.query(step.key, row.item, step.offset))
    return step
