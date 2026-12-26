"""Bounded extraction for a single unresolved mapping in an authorized snapshot."""

from __future__ import annotations
from collections.abc import Callable
from dataclasses import dataclass
from hashlib import sha256
import json
import re
from unicodedata import normalize
from .audit import Catalog, Hit, Receipt, Span, extract

Provider = Callable[[str], str]
MAX_REQUEST = 768
MAX_REPLY = 1536


def explicit(item: str, span: Span) -> str | None:
    """A deliberately narrow entailment check. Only whole, affirmative clauses."""
    if span.role != "tech":
        return None
    key = re.escape(item)
    cabinet = r"([A-Za-z0-9_-]{1,64})"
    for pattern in (
        rf"采购项\s*{key}\s*经会签，最终接入\s*{cabinet}\s*柜。",
        rf"第\s*{key}\s*项，现场确认采用柜号\s*{cabinet}。",
        rf"采购项\s*{key}\s*的安装位置定为\s*{cabinet}。",
        rf"采购项\s*{key}\s*：原柜\s*([A-Za-z0-9_-]{{1,64}})\s*作废，改接\s*{cabinet}\s*柜。",
    ):
        match = re.fullmatch(pattern, span.text.strip())
        if match:
            groups = match.groups()
            if len(groups) == 2 and groups[0].casefold() == groups[1].casefold():
                return None
            return groups[-1]
    return None


def candidates(catalog: Catalog, item: str) -> tuple[Span, ...]:
    """Do not rank away conflicts. Numeric procurement IDs in this pack are standalone."""
    token = re.compile(r"(?<![a-zA-Z0-9_-])" + re.escape(item) + r"(?![a-zA-Z0-9_-])")
    return tuple(
        s
        for s in catalog.spans
        if s.role == "tech" and token.search(normalize("NFKC", s.text))
    )


@dataclass(frozen=True)
class Resolution:
    gate: str
    page: Receipt | None = None
    request: str = ""
    reply: str = ""


def _unique(pairs: list[tuple[str, object]]) -> dict[str, object]:
    if len(pairs) != len(dict(pairs)):
        raise ValueError("重复字段")
    return dict(pairs)


def resolve(
    item: str,
    spans: tuple[Span, ...],
    provider: Provider | None = None,
    *,
    direct: bool = False,
) -> Resolution:
    """Input consists solely of fetched spans. A proposal never writes facts."""
    if not spans:
        return Resolution("no_candidate")
    original = []
    for span in spans:
        values = extract("mapping", item, span)
        # Do not silently consume only the first sentence of a qualified statement.
        if len(values) == 1 and not re.search(r"[。;；\n].", span.text.strip(), re.S):
            original.append(Hit(span, values[0]))
    if len(original) == len(spans):
        return Resolution(
            "rule", Receipt("mapping", item, 0, len(original), tuple(original), True)
        )
    if len(spans) != 1:
        return Resolution("multiple")
    if provider is None and not direct:
        return Resolution("unresolved")
    span = spans[0]
    uid = span.uid + "@" + sha256(span.text.encode()).hexdigest()
    body = json.dumps(dict(item=item, span_uid=uid, text=span.text), ensure_ascii=False)
    if len(body.encode()) > MAX_REQUEST:
        return Resolution("over_budget")
    reply = ""
    if not direct:
        assert provider is not None
        try:
            reply = provider(body)
        except Exception:
            return Resolution("provider_error", request=body)
        if (
            not isinstance(reply, str)
            or len(reply.encode(errors="replace")) > MAX_REPLY
        ):
            return Resolution("invalid_reply", request=body)
        try:
            data = json.loads(reply, object_pairs_hook=_unique)
            if (
                not isinstance(data, dict)
                or set(data) != {"item", "span_uid", "quote", "polarity", "cabinet"}
                or not all(isinstance(v, str) for v in data.values())
            ):
                raise ValueError("字段不合法")
        except (ValueError, RecursionError):
            return Resolution("invalid_reply", None, body, reply)
        if (
            data["item"] != item
            or data["span_uid"] != uid
            or data["quote"] != span.text
        ):
            return Resolution("anchor_mismatch", None, body, reply)
        if data["polarity"] != "affirmative":
            return Resolution("polarity", None, body, reply)
    cabinet = explicit(item, span)
    if cabinet is None:
        return Resolution("unsupported_meaning", None, "" if direct else body, reply)
    if not direct and data["cabinet"] != cabinet:
        return Resolution("value_mismatch", None, body, reply)
    page = Receipt("mapping", item, 0, 1, (Hit(span, (cabinet,)),), True)
    return Resolution(
        "direct" if direct else "accepted", page, "" if direct else body, reply
    )
