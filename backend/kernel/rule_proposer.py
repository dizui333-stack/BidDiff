"""Translate frozen local parser outputs without inferring any new wording."""

from . import actions, columns, conflicts, positions, relations, subjects, guard
from .scoped import explicit
from .audit import norm
from .events import Node, Edge, Mention, EventGraph, NodeKind
from .relations import Evidence
from .chains import Step


def _sentence_scope(text: str, span: tuple[int, int] | None) -> tuple[int, int]:
    if span is None:
        return (0, len(text))
    for part in positions.parts(text):
        if part.contains(span):
            return (part.start, part.end)
    return (0, len(text))


def scan(row: int, e: Evidence) -> set[Mention]:
    t = e.span.text
    found = {
        Mention(row, "item", m[1], m.span(1)) for m in positions.ENTITY.finditer(t)
    }
    found.update(Mention(row, "cabinet", k, s) for k, s in positions.tokens(t))
    if e.header:
        for label, span in zip(
            columns.SEP.split(e.header.text), columns.ranges(e.span)
        ):
            role = columns.ROLES.get(norm(label))
            if role in ("item", "target"):
                found.add(
                    Mention(
                        row,
                        "item" if role == "item" else "cabinet",
                        t[slice(*span)],
                        span,
                    )
                )
    return found


def role_cells(step: "Step") -> tuple[tuple[str, tuple[int, int]], ...]:
    # A note may itself contain a verified state, never infer it from a blank.
    return tuple(
        (
            "status"
            if c.role == "note" and (c.value in columns.ACTIVE or step.kind == "prior")
            else c.role,
            c.value_span,
        )
        for c in step.columns
    )


class RuleProposer:
    def propose(self, item: str, receipts: tuple[Evidence, ...]) -> EventGraph:
        from .bindings import _chain_step, _binding

        nodes: list[Node] = []
        edges: list[Edge] = []
        mentions: set[Mention] = set()
        for i, e in enumerate(receipts):
            text = e.span.text
            scope = (0, len(text))
            mentions.update(guard._scan(i, e))
            step = _chain_step(item, e, i)
            if e.header and step.kind == "unknown":
                joint = columns.inspect_row(item, e, joint=True)
                if joint.code == "table" and any(
                    c.role == "status" for c in joint.columns
                ):
                    step = Step(
                        "assign",
                        joint.key,
                        marks={c.role: c.value_span for c in joint.columns},
                        columns=joint.columns,
                    )
            marks = step.marks.copy()
            if step.old:
                old = marks["old"]
                new = marks.get("target")
                endpoints = [old, marks.get("revoke")]
                if new:
                    endpoints.append(new)
                scope = _sentence_scope(
                    text,
                    (
                        min(s[0] for s in endpoints if s),
                        max(s[1] for s in endpoints if s),
                    ),
                )
                mentions.add(Mention(i, "cabinet", step.old, old))
                if new:
                    mentions.add(Mention(i, "cabinet", step.target, new))
                edges.append(
                    Edge(
                        "supersede" if step.target else "revoke",
                        i,
                        item,
                        step.old,
                        step.target,
                        old,
                        new,
                        marks["revoke"],
                        marks.get("effect", marks.get("action"))
                        if step.kind == "replace"
                        else None,
                        scope,
                        step.number,
                        step.reference,
                    )
                )
                continue
            target = step.target
            kind: NodeKind = "register" if step.kind == "prior" else "assign"
            cells = role_cells(step)
            if not target:
                a = conflicts._table(item, e) if e.header else conflicts._text(item, e)
                if a:
                    target = a.target
                    marks = a.marks.copy()
                elif not e.header and not columns.SEP.search(text):
                    attr = subjects.attribute(item, e)
                    report = actions.inspect(
                        item, attr.body() if attr.role == "subject" else text
                    )
                    if report.key and report.subject:
                        for fact in report.facts:
                            fact_scope = _sentence_scope(text, fact.action)
                            mentions.add(Mention(i, "cabinet", fact.key, fact.cabinet))
                            nodes.append(
                                Node(
                                    str(len(nodes)),
                                    "assign" if fact.state == "active" else "excluded",
                                    i,
                                    item,
                                    fact.key,
                                    report.subject,
                                    fact.cabinet,
                                    fact.action,
                                    fact_scope,
                                    "text",
                                )
                            )
                        continue
                    fact0, offsets = _binding(item, text, i)
                    marks = {
                        m.role.removesuffix("_post"): (m.start, m.end) for m in offsets
                    }
                    if not fact0.target:
                        fact0 = relations.interpret(item, e)
                    if (
                        len(receipts) == 1
                        and fact0.kind == "replace"
                        and explicit(item, e.span) == fact0.target
                        and text.count(fact0.old) == text.count(fact0.target) == 1
                    ):
                        old_start = text.index(fact0.old)
                        old_end = old_start + len(fact0.old)
                        new_start = text.index(fact0.target)
                        gap = text[old_end:new_start]
                        parts = positions.parts(text)
                        if gap and len(parts) >= 2:
                            marks = dict(
                                other=(old_start, old_end),
                                exclusion=(old_end, parts[-2].end),
                                action=(parts[-1].start, new_start),
                                target=(new_start, new_start + len(fact0.target)),
                            )
                            target = fact0.target
                            mentions.add(
                                Mention(i, "cabinet", fact0.old, marks["other"])
                            )
                    if fact0.kind == "assign":
                        other = marks.get("other")
                        if other:
                            excluded_action = marks.get("qualifier") or other
                            nodes.append(
                                Node(
                                    str(len(nodes)),
                                    "excluded",
                                    i,
                                    item,
                                    text[slice(*other)],
                                    marks.get("item")
                                    or next(
                                        m.span
                                        for m in mentions
                                        if m.row == i
                                        and m.role == "item"
                                        and m.text == item
                                    ),
                                    other,
                                    excluded_action,
                                    _sentence_scope(text, excluded_action),
                                    "text",
                                )
                            )
                        target = fact0.target
            if not target and not e.header:
                for candidate, _ in positions.tokens(text):
                    code, reconstructed = positions.reconstruct(text, item, candidate)
                    if code == "accepted":
                        target = candidate
                        marks.update(reconstructed)
                        break
            if not target:
                continue
            subject = marks.get("item") or next(
                (
                    m.span
                    for m in mentions
                    if m.row == i and m.role == "item" and m.text == item
                ),
                None,
            )
            span = marks.get("target") or marks.get("target_eq")
            if not span:
                matches = [
                    m.span() for m in actions.ID.finditer(text) if m[0] == target
                ]
                if len(matches) == 1:
                    span = matches[0]
            if not subject or not span:
                continue
            mentions.add(Mention(i, "cabinet", target, span))
            act = dict(cells).get("status") or marks.get("action")
            if not act and not e.header:
                act = (
                    (subject[1], span[0])
                    if subject[1] < span[0]
                    else (span[1], len(text))
                )
            scope = _sentence_scope(text, act or span)
            if (
                not e.header
                and "other" not in marks
                and not any(n.row == i for n in nodes)
            ):
                scope = (0, len(text))
            if "other" in marks and "exclusion" in marks:
                nodes.append(
                    Node(
                        str(len(nodes)),
                        "excluded",
                        i,
                        item,
                        text[slice(*marks["other"])],
                        subject,
                        marks["other"],
                        marks["exclusion"],
                        _sentence_scope(text, marks["exclusion"]),
                        "text",
                    )
                )
            nodes.append(
                Node(
                    str(len(nodes)),
                    kind,
                    i,
                    item,
                    target,
                    subject,
                    span,
                    act,
                    scope,
                    "table" if e.header else "text",
                    cells,
                )
            )
        return EventGraph(
            item,
            tuple(nodes),
            tuple(edges),
            tuple(sorted(mentions, key=lambda m: (m.row, m.span, m.role))),
        )
