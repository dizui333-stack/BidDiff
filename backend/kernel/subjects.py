"""V3.6: attribute complete technical receipts before choosing a verifier."""

from __future__ import annotations

from dataclasses import dataclass
import re

from .positions import ENTITY
from .relations import Evidence


@dataclass(frozen=True)
class Mention:
    item: str
    role: str
    start: int
    end: int


@dataclass(frozen=True)
class Attribution:
    source: Evidence
    role: str
    mentions: tuple[Mention, ...]
    aside: tuple[int, int] | None = None

    def body(self) -> str:
        """Parsing view only. Receipt identity, hashes and offsets use the original."""
        text = self.source.span.text
        if self.aside is None:
            return text
        a, b = self.aside
        if b == len(text):
            return text[:a]
        # A parenthetical reference must not concatenate adjacent predicates.
        return text[:a] + " " * (b - a) + text[b:]


@dataclass(frozen=True)
class Scope:
    rows: tuple[Attribution, ...]
    route: str

    @property
    def selected(self) -> tuple[Evidence, ...]:
        return tuple(r.source for r in self.rows if r.role != "reference")


# Only a format-only citation or a citation with a same-item disclaimer.
FORM = r"(?P<title>[一-龥]{0,12})(?:表式|表样|样表|格式)"
TITLE_RISK = re.compile(
    r"柜|用|撤|批|核准|许可|生效|失效|审批|指派|分配|执行|供货|领料|变更|改由|条件|若|未|不|待|禁|另|仅|作废|取消"
)
ONLY = re.compile(
    r"[；;](?:另注[：:])?仅引用采购项[ \t]*(?P<ref>[0-9]{1,10})[ \t]*的"
    + FORM
    + r"[。.]?\Z"
)
CITE = (
    r"(?:虽|前期曾|曾|仅)?(?:参考|借用|引用)[ \t]*采购项[ \t]*(?P<ref>[0-9]{1,10})[ \t]*的"
    + FORM
    + r"[，,]"
    r"(?:但与采购项[ \t]*(?P<unrelated>[0-9]{1,10})[ \t]*的(?:任何)?柜位配置(?:及审批)?均无关联"
    r"|本段不对采购项[ \t]*(?P<excluded>[0-9]{1,10})[ \t]*作(?:任何)?柜位分配(?:或状态认定)?)"
)
TAIL = re.compile(r"[；;](?:另注[：:])?" + CITE + r"[。.]?$")
PAREN = re.compile(r"[（(]" + CITE + r"[）)](?=[：:])")
LEAD = re.compile(
    r"(?:本段仅对|关于|针对|对于)?采购项[ \t]*[0-9]{1,10}(?![A-Za-z0-9_-])"
)
CHANGE = re.compile(
    r"撤销|变更|取消|作废(?!旧(?:台账|记录)(?:对比|对照))|废止|改由|替代|调整至"
)
PENDING = re.compile(r"待审批|待批准|若|尚未核准|方可生效")


def attribute(item: str, e: Evidence) -> Attribution:
    text = e.span.text
    ids = list(ENTITY.finditer(text))

    def mark(role: str) -> Attribution:
        return Attribution(e, role, tuple(Mention(m[1], role, *m.span(1)) for m in ids))

    if e.span.role != "tech" or len(text) > 1200:
        return mark("unknown")
    if e.header or re.search(r"[|｜]", text):
        return mark("table")  # text citations never authorize removing table rows
    if not ids:
        return mark("unknown")
    if len(ids) == 1:
        if ids[0][1] != item or re.search(r"引用|借用|参考|不对[ \t]*采购项", text):
            return mark("unknown")
        return mark("conditional" if PENDING.search(text) else "subject")

    if (
        len(ids) not in (2, 3)
        or not LEAD.match(text)
        or ids[0][1] == ids[1][1]
        or ids[1][1] != ids[-1][1]
        or item not in (ids[0][1], ids[1][1])
        or re.search(r"[０-９]|清单项|项目号|采购编号|条目编号|标的编号|物料项", text)
    ):
        return mark("unknown")
    aside = (
        ONLY.search(text) if len(ids) == 2 else TAIL.search(text) or PAREN.search(text)
    )
    if (
        not aside
        or aside.span("ref") != ids[1].span(1)
        or TITLE_RISK.search(aside["title"])
    ):
        return mark("unknown")
    body = text[: aside.start()] + text[aside.end() :]
    # Unlabelled references, additional subjects and subsequent sentences
    # cannot be discarded on the strength of the citation.
    if (
        body.count("采购项") != 1
        or re.search(
            r"[。.]\s*\S|另项|另一项|两项|二者|前者|后者|被引项|所引项|旁引项|引用项|该两项",
            body,
        )
        or re.search(r"(?<![A-Za-z0-9_-])" + ids[1][1] + r"(?![A-Za-z0-9_-])", body)
    ):
        return mark("unknown")
    owner_role = "conditional" if PENDING.search(body) else "subject"
    roles = (owner_role, "reference", "excluded")[: len(ids)]
    mentions = tuple(
        Mention(m[1], role, *m.span(1)) for m, role in zip(ids, roles, strict=True)
    )
    return Attribution(
        e, owner_role if item == ids[0][1] else "reference", mentions, aside.span()
    )


def inspect(item: str, evidence: tuple[Evidence, ...]) -> Scope:
    rows = tuple(attribute(item, e) for e in evidence)
    active = [r for r in rows if r.role != "reference"]
    if not active or any(r.role in ("unknown", "conditional") for r in rows):
        return Scope(rows, "unresolved")
    if any(CHANGE.search(r.body()) for r in active):
        return Scope(rows, "chain")
    if len(active) > 1:
        return Scope(rows, "conflict")
    return Scope(rows, "table" if active[0].role == "table" else "single")
