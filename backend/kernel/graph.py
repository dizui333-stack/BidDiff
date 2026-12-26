"""Resolve normalized identities, independently of wording and input order."""

from dataclasses import dataclass
from typing import Literal
from .audit import norm
from .events import EventGraph, Node, Edge


@dataclass(frozen=True)
class Solution:
    code: Literal[
        "bound",
        "conflict",
        "withdrawn",
        "branch",
        "cycle",
        "disconnected",
        "origin",
        "inactive",
        "pending",
        "duplicate",
    ]
    reason: str
    target: str = ""
    evidence_rows: tuple[int, ...] = ()
    path: tuple[int, ...] = ()


def solve(graph: EventGraph) -> Solution:
    groups: dict[str, list[Node]] = {}
    pending = set()
    for node in graph.nodes:
        if node.item != graph.item or node.kind in ("cite", "excluded"):
            continue
        key = norm(node.cabinet)
        if node.kind == "pending":
            pending.add(key)
        else:
            groups.setdefault(key, []).append(node)
    edges: dict[str, Edge] = {}
    for edge in graph.edges:
        if edge.item != graph.item:
            continue
        old = norm(edge.old)
        if old in edges:
            return Solution("branch", "multiple outgoing edges")
        edges[old] = edge
    if pending - {
        k for k, e in edges.items() if e.kind == "supersede" and e.new and e.effect_span
    }:
        return Solution("pending", "unresolved condition")
    roots: dict[str, Node] = {}
    for key, nodes in groups.items():
        kinds = {x.kind for x in nodes}
        if len(nodes) == 2 and kinds == {"register", "approve_register"}:
            roots[key] = next(x for x in nodes if x.kind == "approve_register")
        elif len(nodes) > 1:
            return Solution("duplicate", "repeated origin")
        elif nodes[0].kind == "assign" or (
            nodes[0].kind == "register" and key in edges
        ):
            roots[key] = nodes[0]
        elif nodes[0].kind == "approve_register":
            return Solution("origin", "approval lacks registration")
    if not roots:
        return Solution("origin", "no active origin")
    active = {k: (n.cabinet, n.row) for k, n in roots.items()}
    path: list[int] = []
    if edges:
        start = roots.keys() & edges.keys()
        if len(start) != 1:
            return Solution("disconnected", "no unique chain start")
        key = next(iter(start))
        path.append(active.pop(key)[1])
        previous = ""
        seen = {key}
        while key in edges:
            step = edges.pop(key)
            if (step.sequence and step.sequence != str(len(path))) or (
                step.reference and step.reference != previous
            ):
                return Solution("disconnected", "invalid notice order")
            previous = step.sequence
            path.append(step.row)
            if step.kind == "revoke":
                if edges:
                    return Solution("disconnected", "unused edge")
                return Solution(
                    "withdrawn", "withdrawn without replacement", path=tuple(path)
                )
            key = norm(step.new)
            if key in seen:
                return Solution("cycle", "revisited identity")
            seen.add(key)
            if key not in edges:
                if edges:
                    return Solution("disconnected", "unused edge")
                if not step.effect_span or not key:
                    return Solution(
                        "inactive", "terminal effect absent", path=tuple(path)
                    )
                if key in active:
                    return Solution("duplicate", "terminal also independently assigned")
                active[key] = (step.new, step.row)
    rows = tuple(sorted(i for _, i in active.values()))
    if len(active) > 1:
        return Solution(
            "conflict", "independent assignments", evidence_rows=rows, path=tuple(path)
        )
    return Solution(
        "bound",
        "unique active assignment",
        next(iter(active.values()))[0],
        rows,
        tuple(path),
    )
