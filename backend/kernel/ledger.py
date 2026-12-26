"""Extract facts from trusted tool receipts. Never accept free-text summaries."""

from typing import Any
import json
from .audit import Task, Receipt
from .attachments import binding


class EvidenceLedger:
    def __init__(self) -> None:
        self.facts: list[dict[str, Any]] = []
        self._sources: dict[str, str] = {}
        self._history: list[list[str]] = []

    def append(self, page: Receipt) -> None:
        sources: dict[str, str] = {}
        facts = []
        for hit in page.hits:
            span = hit.span
            if hit.values not in binding(page.hop, page.key, span):
                raise ValueError("证据字段未绑定对应原文")
            if (
                self._sources.get(span.uid, sources.get(span.uid, span.text))
                != span.text
            ):
                raise ValueError("同一版本引用出现不同原文")
            sources[span.uid] = span.text
            facts.append(
                dict(
                    ref=span.uid,
                    loc=span.loc,
                    hop=page.hop,
                    key=page.key,
                    values=hit.values,
                )
            )
        self._sources.update(sources)
        self._history.append(list(sources))
        self.facts.extend(facts)

    def read(self, ref: str) -> str:
        return self._sources[ref]

    def context(
        self, task: Task, next_query: tuple[str, str, int] | None, window: int | None
    ) -> str:
        # The same extracted facts are present in both arms; only raw history varies.
        pages = (
            self._history
            if window is None
            else self._history[max(0, len(self._history) - window) :]
        )
        raw = {ref: self.read(ref) for refs in pages for ref in refs}
        return json.dumps(
            dict(
                item=task.item,
                expected=task.fields,
                next_query=next_query,
                facts=self.facts,
                sources=raw,
            ),
            ensure_ascii=False,
            separators=(",", ":"),
        )
