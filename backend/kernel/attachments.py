"""Read-only scoped lookups. The policy cannot create receipts or enumerate documents."""

from dataclasses import dataclass
import re
from typing import Any
from .audit import Catalog, Hit, Receipt, Span, extract, indexed, norm

HEADERS = {
    "routing": ("原柜位", "沿用柜位", "例外条款"),
    "deviation": ("条款", "采购项", "指定柜位"),
}
KEY = re.compile(r"[a-zA-Z0-9_-]{1,64}")
TOOLS = {"mapping", "reference", "routing", "alias", "deviation", "stock", "legend"}


@dataclass(frozen=True)
class Call:
    tool: str
    key: str
    offset: int = 0


def canonical(value: str) -> str:
    # This demo domain explicitly treats separators as interchangeable in the routing index.
    return norm(value).replace("_", "-")


def index_table(doc: Any, role: str) -> tuple[list[Span], bool]:
    if doc is None:
        return [], False
    fields = HEADERS[role]
    schemas: dict[str, tuple[int, ...]] = {}
    rows = []
    valid = True
    for i, b in enumerate(doc.parsed["blocks"]):
        title = b["loc"].rsplit(" · ", 1)[0]
        cells = [x.strip() for x in b["text"].split("|")]
        if len(cells) != 3 or not all(cells):
            valid = False
            continue
        if set(cells) == set(fields):
            schemas[title] = tuple(cells.index(x) for x in fields)
            continue
        if title not in schemas or not all(KEY.fullmatch(x) for x in cells):
            valid = False
            continue
        rows.append(Span(doc.id, role, b["loc"], b["text"], i, schemas[title]))
    return rows, valid and bool(schemas)


def binding(hop: str, key: str, span: Span) -> list[tuple[str, ...]]:
    if hop not in ("routing", "alias", "deviation"):
        return extract(hop, key, span)
    role = "routing" if hop == "alias" else hop
    if span.role != role or tuple(sorted(span.columns)) != (0, 1, 2):
        return []
    cells = [x.strip() for x in span.text.split("|")]
    if len(cells) != 3:
        return []
    a, b, c = (cells[j] for j in span.columns)
    if role == "deviation":
        return [(c,)] if norm(a + "@" + b) == norm(key) else []
    if hop == "alias":
        return [(b, c)] if canonical(a) == canonical(key) else []
    return [(b, c)] if norm(a) == norm(key) else []


@dataclass(frozen=True)
class ExceptionReceipt(Receipt):
    witness: Span | None = None

    def confirms_clause(self) -> bool:
        if (
            self.witness is None
            or self.witness.role != "deviation"
            or tuple(sorted(self.witness.columns)) != (0, 1, 2)
        ):
            return False
        cells = [x.strip() for x in self.witness.text.split("|")]
        if len(cells) != 3:
            return False
        clause, other, _ = (cells[i] for i in self.witness.columns)
        requested, item = self.key.split("@", 1)
        return norm(clause) == norm(requested) and norm(other) != norm(item)


class RoutedTools:
    def __init__(self, docs: dict[str, Any]):
        self.catalog = Catalog(
            tuple(
                s
                for role in ("tech", "stock")
                if role in docs
                for s in indexed(docs[role], role)
            )
        )
        self.tables = {role: index_table(docs.get(role), role) for role in HEADERS}

    def query_with_scope(self, call: Call, limit: int) -> Receipt:
        page = self.execute(call, limit)
        if call.tool == "deviation" and page.supported and page.total == 0:
            clause = call.key.partition("@")[0]
            for s in self.tables["deviation"][0]:
                if norm(s.text.split("|")[s.columns[0]]) == norm(clause):
                    return ExceptionReceipt(
                        page.hop, page.key, page.offset, 0, (), True, True, s
                    )
        return page

    def execute(self, call: Call, limit: int) -> Receipt:
        hop, key = call.tool, call.key
        if (
            hop not in TOOLS
            or not key.strip()
            or len(key) > 140
            or not 1 <= limit <= 100
            or call.offset < 0
        ):
            raise ValueError("拒绝越界工具调用")
        if hop not in ("routing", "deviation", "alias"):
            return self.catalog.query(hop, key, call.offset, limit)
        rows, valid = self.tables["deviation" if hop == "deviation" else "routing"]
        hits: list[Hit] = []
        for span in rows:
            values = binding(hop, key, span)
            if hop == "routing" and not values and binding("alias", key, span):
                # A separator variant exists. A literal match alone cannot certify uniqueness.
                valid = False
            hits.extend(Hit(span, v) for v in values)
        start = call.offset
        page = tuple(hits[start : start + limit])
        return Receipt(
            hop, key, start, len(hits), page, start + len(page) == len(hits), valid
        )
