"""Explicit local lookups. Only receipts cross the tool/verifier boundary."""

from dataclasses import dataclass, asdict
from decimal import Decimal
import re
from time import perf_counter
from typing import Any
from unicodedata import normalize

ROLES = {"mapping": "tech", "reference": "tech", "stock": "stock", "legend": "stock"}
NAMES = {
    "mapping": "采购项与柜位",
    "reference": "区域附注与柜位",
    "stock": "柜位与备料",
    "legend": "物料代号释义",
}
STATUS = {
    "consistent": "候选匹配",
    "inconsistent": "候选不一致",
    "missing": "缺少证据",
    "ambiguous": "待确认",
    "inconclusive": "未完成",
}


def norm(x: str) -> str:
    return re.sub(r"\s+", "", normalize("NFKC", x)).casefold()


@dataclass(frozen=True)
class Span:
    doc: int
    role: str
    loc: str
    text: str
    idx: int
    columns: tuple[int, ...] = ()

    @property
    def uid(self) -> str:
        return f"{self.doc}/{self.idx}"


@dataclass(frozen=True)
class TableSpan(Span):
    cells: tuple[tuple[int, str, int, int], ...] = ()
    header_loc: str = ""


@dataclass(frozen=True)
class Task:
    item: str
    fields: tuple[str, ...]
    notice: Span


@dataclass(frozen=True)
class Hit:
    span: Span
    values: tuple[str, ...]


@dataclass(frozen=True)
class Receipt:
    hop: str
    key: str
    offset: int
    total: int
    hits: tuple[Hit, ...]
    complete: bool
    supported: bool = True

    def summary(self) -> dict[str, Any]:
        return {
            "hop": self.hop,
            "key": self.key,
            "offset": self.offset,
            "total": self.total,
            "refs": [h.span.uid for h in self.hits],
            "complete": self.complete,
            "supported": self.supported,
        }


def extract(hop: str, key: str, span: Span) -> list[tuple[str, ...]]:
    """Bind exact entity keys to one clause or row. No cross-row substring search."""
    if span.role != ROLES[hop]:
        return []
    t = normalize("NFKC", span.text)
    if hop == "stock":
        cells = tuple(x.strip() for x in t.split("|"))
        if span.columns and max(span.columns) < len(cells):
            cells = tuple(cells[i] for i in span.columns)
        if len(cells) == 4 and span.columns and norm(cells[0]) == norm(key):
            return [cells[1:]]
        return []
    clauses = re.split(r"[。;\n]", t)
    ident = re.escape(normalize("NFKC", key))
    if hop == "reference":
        refpattern = rf"(?:附注\s*:\s*)?分区\s*{ident}\s*(?:最终)?(?:安装位置|对应柜位|柜号)\s*(?:是|为|:)?\s*([a-z0-9_-]+)"
        return [
            m.groups()
            for part in clauses
            if (m := re.fullmatch(refpattern, part.strip(), re.I))
        ]
    if hop == "mapping":
        # Only a fully labelled three-cell relation is equivalent to prose.
        clauses = [
            " ".join(part.split("|"))
            if part.count("|") == 2
            and re.fullmatch(
                r"\s*(?:对应|安装|对应安装|使用)?(?:柜位|柜号|柜体|柜箱|安装柜)\s*",
                part.split("|")[1],
            )
            else part
            for part in clauses
        ]
    pattern = (
        rf"(?:采购项|清单项|第|项目号|条目)\s*[:#]?\s*{ident}\s*项?\s*(?:对应|安装|对应安装|使用)?\s*(?:柜位|柜号|柜体|柜箱|安装柜)\s*[:为]?\s*([a-z0-9_-]+)"
        if hop == "mapping"
        else rf"{ident}\s*(?:指|代表|表示|对应|[=:])\s*([^,]+?)\s*,\s*(?:型号|规格)\s*[:为]?\s*(.+)"
    )
    values = [
        m.groups()
        for part in clauses
        if (m := re.fullmatch(pattern, part.strip(), re.I))
    ]
    if hop == "mapping":
        link = rf"(?:采购项|清单项|第)\s*{ident}\s*项?\s*(?:参见|沿用|参考)\s*分区\s*([a-z0-9_-]+)\s*(?:的(?:布置|配置))?(?:,\s*以附注为准)?"
        values.extend(
            (m[1], "reference")
            for part in clauses
            if (m := re.fullmatch(link, part.strip(), re.I))
        )
    return values


class Catalog:
    """Only this component can inspect the authorized corpus. Page metadata is tool-generated."""

    def __init__(self, spans: tuple[Span, ...]):
        self.spans = spans

    def query(self, hop: str, key: str, offset: int = 0, limit: int = 32) -> Receipt:
        if hop not in ROLES or not key.strip() or offset < 0 or not 1 <= limit <= 100:
            raise ValueError("查询参数无效")
        scope = [s for s in self.spans if s.role == ROLES[hop]]
        hits: list[Hit] = []
        supported = bool(scope) and (hop != "stock" or any(s.columns for s in scope))
        for span in scope:
            values = extract(hop, key, span)
            hits.extend(Hit(span, v) for v in values)
            # Refuse to certify absence/uniqueness if a plausible binding is unparseable.
            t = normalize("NFKC", span.text)
            if hop == "stock" and not values:
                token = (
                    r"(?<![a-z0-9_-])"
                    + re.escape(normalize("NFKC", key))
                    + r"(?![a-z0-9_-])"
                )
                if re.search(token, t, re.I) or norm(key) in [
                    norm(x) for x in t.split("|")
                ]:
                    supported = False
            # A reordered stock row may begin with a material code, not a legend.
            if hop == "legend" and span.columns and "|" in t:
                continue
            if hop != "stock":
                k = re.escape(normalize("NFKC", key))
                prefix = (
                    rf"(?:采购项|清单项|第|项目号|条目)\s*[:#]?\s*{k}(?![a-z0-9_-])"
                    if hop == "mapping"
                    else rf"^{k}(?![a-z0-9_-])"
                )
                if hop == "reference":
                    prefix = rf"^(?:附注\s*:\s*)?分区\s*{k}(?![a-z0-9_-])"
                for clause in re.split(r"[。;\n]", t):
                    if (
                        hop == "mapping"
                        and "|" in clause
                        and "柜" in clause
                        and any(norm(cell) == norm(key) for cell in clause.split("|"))
                    ):
                        supported = False
                    if not re.search(prefix, clause.strip(), re.I):
                        continue
                    if not extract(
                        hop, key, Span(span.doc, span.role, span.loc, clause, span.idx)
                    ):
                        supported = False
        page = tuple(hits[offset : offset + limit])
        return Receipt(
            hop,
            key,
            offset,
            len(hits),
            page,
            offset + len(page) == len(hits),
            supported,
        )


@dataclass(frozen=True)
class Decision:
    state: str
    reason: str
    evidence: tuple[tuple[str, Span], ...]
    broken: str = ""
    next_query: tuple[str, str, int] | None = None
    actual: tuple[str, ...] = ()
    stop_code: str = ""

    def export(self, pages: list[Receipt]) -> dict[str, Any]:
        return {
            "state": self.state,
            "status": STATUS[self.state],
            "reason": self.reason,
            "broken": self.broken,
            "actual": self.actual,
            "trace": [p.summary() for p in pages],
            "steps": [
                {**asdict(s), "tool": hop, "ref": s.uid} for hop, s in self.evidence
            ],
        }


class RuntimeVerifier:
    """Input is a task and immutable receipts, never a document index or labels."""

    def __init__(self, task: Task):
        self.task = task

    def evaluate(self, pages: list[Receipt]) -> Decision:
        path = [("notice", self.task.notice)]
        key = self.task.item
        cursor = 0
        stock: tuple[str, ...] = ()
        actual: tuple[str, ...] = ()
        indirect = False
        for hop in ROLES:
            if hop == "reference" and not indirect:
                continue
            offset = 0
            total = None
            found: list[Hit] = []
            while True:
                if cursor == len(pages):
                    return Decision(
                        "inconclusive",
                        "尚未完整检查" + NAMES[hop],
                        tuple(path),
                        hop,
                        (hop, key, offset),
                    )
                page = pages[cursor]
                cursor += 1
                end = offset + len(page.hits)
                if (
                    page.hop != hop
                    or page.key != key
                    or page.offset != offset
                    or not page.supported
                    or (total is not None and total != page.total)
                    or end > page.total
                    or page.complete != (end == page.total)
                    or (not page.complete and not page.hits)
                ):
                    return Decision(
                        "inconclusive", "查询范围、格式或分页不完整", tuple(path), hop
                    )
                for hit in page.hits:
                    if hit.values not in extract(hop, key, hit.span) or not all(
                        hit.values
                    ):
                        return Decision(
                            "inconclusive",
                            "提取字段与当前实体原文不符",
                            tuple(path),
                            hop,
                        )
                found.extend(page.hits)
                total = page.total
                offset = end
                if page.complete:
                    break
            if not found:
                return Decision(
                    "missing",
                    f"{NAMES[hop]}中未找到 {key}，仅限已解析的受支持格式",
                    tuple(path),
                    hop,
                )
            first = found[0]
            path.append((hop, first.span))
            if len(found) > 1:
                other = next(
                    (
                        h
                        for h in found[1:]
                        if tuple(map(norm, h.values)) != tuple(map(norm, first.values))
                    ),
                    None,
                )
                if other:
                    path.append((hop, other.span))
                    return Decision(
                        "ambiguous",
                        f"{key} 关联了互相矛盾的{NAMES[hop]}记录",
                        tuple(path),
                        hop,
                    )
                return Decision(
                    "inconclusive",
                    "发现相同记录重复出现，需核对是否分批备料",
                    tuple(path),
                    hop,
                )
            if hop == "mapping":
                indirect = len(first.values) == 2
            if hop == "stock":
                stock = first.values
            if hop == "legend":
                actual = first.values + stock[1:]
            key = first.values[0]
        if cursor != len(pages) or not re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", stock[1]):
            return Decision("inconclusive", "数量字段或查询顺序异常", tuple(path))
        return compare_actual(self.task, actual, tuple(path))


def compare_actual(
    task: Task, actual: tuple[str, ...], path: tuple[tuple[str, Span], ...]
) -> Decision:
    expected = task.fields
    diff = [
        label
        for i, (label, a, b) in enumerate(
            zip(("名称", "型号", "数量", "单位"), actual, expected)
        )
        if not (
            Decimal(a) == Decimal(b)
            if i == 2 and re.fullmatch(r"[0-9]+(?:\.[0-9]+)?", b)
            else norm(a) == norm(b)
        )
    ]
    return Decision(
        "inconsistent" if diff else "consistent",
        "实际备料 "
        + " · ".join(actual)
        + ("。差异项为" + "、".join(diff) if diff else "。四项均与要求相符"),
        tuple(path),
        actual=actual,
    )


COLUMNS = (
    {"柜位", "安装位置", "柜号", "柜体编号"},
    {"物料代号", "物料编码", "仓库编码"},
    {"数量", "用量", "备料数量"},
    {"单位", "计量单位"},
)


def indexed(d: Any, role: str) -> list[Span]:
    schemas: dict[str, tuple[int, ...]] = {}
    spans: list[Span] = []
    for i, b in enumerate(d.parsed["blocks"]):
        loc = b["loc"]
        title = loc.rsplit(" · ", 1)[0]
        columns: tuple[int, ...] = ()
        if role == "stock" and "|" in b["text"]:
            cells = [norm(x) for x in b["text"].split("|")]
            matches = [
                [i for i, x in enumerate(cells) if x in options] for options in COLUMNS
            ]
            if all(len(m) == 1 for m in matches):
                schemas[title] = tuple(m[0] for m in matches)
            elif sum(bool(m) for m in matches) >= 2:
                schemas.pop(title, None)
            columns = schemas.get(title, ())
        if role == "tech" and "cells" in b:
            spans.append(
                TableSpan(
                    d.id,
                    role,
                    loc,
                    b["text"],
                    i,
                    columns,
                    tuple(
                        (c["col"], c["text"], c["start"], c["end"]) for c in b["cells"]
                    ),
                    b["header_loc"],
                )
            )
        else:
            spans.append(Span(d.id, role, loc, b["text"], i, columns))
    return spans


def load_task(change: Any, docs: dict[str, Any]) -> tuple[Task, Catalog]:
    p = change.payload
    if (
        "notice" not in docs
        or docs["notice"].id != change.source
        or len(p["fields"]) != 4
    ):
        raise ValueError("变更要求或授权公告无效")
    block = next(
        (
            i
            for i, b in enumerate(docs["notice"].parsed["blocks"])
            if b["loc"] == p["loc"] and b["text"] == p["quote"]
        ),
        None,
    )
    if block is None:
        raise ValueError("公告原文与确认记录不一致")
    notice = Span(change.source, "notice", p["loc"], p["quote"], block)
    spans = tuple(
        span
        for r, d in docs.items()
        if r in {"tech", "stock"}
        for span in indexed(d, r)
    )
    return Task(change.item, tuple(p["fields"]), notice), Catalog(spans)


class ProgramOnlyMultiHopSolver:
    def collect(self, task: Task, catalog: Catalog) -> list[Receipt]:
        pages: list[Receipt] = []
        verifier = RuntimeVerifier(task)
        for _ in range(64):
            query = verifier.evaluate(pages).next_query
            if not query:
                break
            pages.append(catalog.query(*query))
        return pages


def solve(change: Any, docs: dict[str, Any]) -> dict[str, Any]:
    start = perf_counter()
    task, catalog = load_task(change, docs)
    pages = ProgramOnlyMultiHopSolver().collect(task, catalog)
    result = RuntimeVerifier(task).evaluate(pages).export(pages)
    result["elapsed"] = perf_counter() - start
    return result
