"""Receipt-bound proposals. Human nodes are constructed only after rechecking the original graph."""

from dataclasses import dataclass, replace, asdict
from typing import Protocol, Any
from . import columns, guard, subjects
from .audit import Catalog, norm, TableSpan
from .attachments import binding
from .events import EventGraph, from_json, Node
from .relations import Evidence, Mapping, CHANGE
from .positions import ENTITY
from .rule_proposer import RuleProposer, scan
from .graph import solve, Solution
from .bindings import Plan

Rows = tuple[Evidence, ...]

__all__ = ["RuleProposer"]


class Proposer(Protocol):
    def propose(self, item: str, receipts: Rows) -> EventGraph | None: ...


@dataclass(frozen=True)
class Replay:
    raw: str

    def propose(self, item: str, receipts: Rows) -> EventGraph | None:
        try:
            return from_json(self.raw)
        except (ValueError, RecursionError):
            return None


def receipts(catalog: Catalog, item: str, docs: dict[str, Any]) -> Rows:
    rows = columns.read_columns(catalog, item)
    if not rows:
        return ()
    specs = {
        r["loc"]
        for r in docs["tech"].parsed.get("records", [])
        if all(r["fields"]) and len(r["fields"]) == 4
    }
    relevant = tuple(
        e
        for e in rows
        if not (
            e.span.loc in specs
            and len(e.span.text.split("|")) == 5
            and e.header
            and not any(norm(k) in columns.TARGETS for k in e.header.text.split("|"))
        )
    )
    attribution = subjects.inspect(item, relevant)
    return attribution.selected if attribution.route == "single" else relevant


def direct(item: str, ev: Rows) -> bool:
    if len(ev) != 1 or ev[0].header:
        return False
    s = ev[0].span
    ids = [m[1] for m in ENTITY.finditer(s.text)]
    separate = (
        len(ids) > 1
        and len(set(ids)) == len(ids)
        and all(len(binding("mapping", key, s)) == 1 for key in ids)
        and not CHANGE.search(s.text)
    )
    return (
        len(binding("mapping", item, s)) == 1
        and not isinstance(s, TableSpan)
        and not guard.MODAL.search(s.text)
        and (separate or not any(c in s.text.rstrip("。") for c in "。;；\n"))
    )


def tentative(item: str, ev: Rows, g: EventGraph) -> EventGraph:
    nodes = list(g.nodes)
    for i, e in enumerate(ev):
        text = e.span.text
        if e.header or not CHANGE.search(text) or not guard.MODAL.search(text):
            continue
        mentions = scan(i, e)
        ids = [m for m in mentions if m.role == "item"]
        keys = [m for m in mentions if m.role == "cabinet"]
        if (
            len(ids) == len(keys) == 1
            and ids[0].text == item
            and not any(x.row == i for x in nodes)
            and not any(x.row == i for x in g.edges)
        ):
            nodes.append(
                Node(
                    str(len(nodes)),
                    "pending",
                    i,
                    item,
                    keys[0].text,
                    ids[0].span,
                    keys[0].span,
                    None,
                    (0, len(text)),
                    "text",
                )
            )
    return replace(g, nodes=tuple(nodes))


@dataclass(frozen=True)
class Proof:
    graph: EventGraph | None
    human: str = ""
    legacy: Plan | None = None
    local: bool = False


@dataclass(frozen=True)
class Outcome:
    mapping: Mapping
    verdict: str
    solution: Solution
    choices: tuple[dict[str, str], ...] = ()
    human: Node | None = None


def evaluate(item: str, ev: Rows, proof: Proof) -> Outcome:
    spans = tuple(e.span for e in ev)
    g = proof.graph
    if g is None or any(len(s.text) > 1200 for s in spans):
        return Outcome(
            Mapping("review", "缺少有效提议或超出证据范围", spans),
            "invalid",
            Solution("inactive", "invalid proposal"),
        )
    v = guard.check(item, ev, g)
    result = (
        solve(v.graph)
        if v.graph
        else Solution(
            "pending" if v.code in ("pending", "revoke_modal") else "inactive", v.reason
        )
    )
    code = v.code
    sources = tuple(spans[i] for i in result.evidence_rows) or spans
    choices = []
    candidates: dict[str, Node] = {}
    candidate_edges: dict[str, Any] = {}
    candidate_rows: dict[str, int] = {}
    if result.code == "conflict" and v.graph:
        for i in result.evidence_rows:
            nodes = [
                n
                for n in v.graph.nodes
                if n.row == i
                and n.kind in ("assign", "approve_register")
                and (n.source != "table" or "status" in dict(n.cells))
            ]
            if result.path and i == result.path[-1]:
                nodes = [
                    replace(n, row=i, cabinet=edge.new, cabinet_span=edge.new_span)
                    for edge in v.graph.edges
                    if edge.row == i and edge.new_span
                    for n in v.graph.nodes
                    if n.row == result.path[0]
                ]
            if len(nodes) == 1:
                candidates[spans[i].uid] = nodes[0]
                candidate_rows[spans[i].uid] = i
                choices.append(
                    dict(ref=spans[i].uid, loc=spans[i].loc, text=spans[i].text)
                )
    elif result.code == "pending":
        pending = {n.row for n in g.nodes if n.kind == "pending"} | {
            e.row for e in g.edges if guard.MODAL.search(spans[e.row].text)
        }
        if len(pending) == 1:
            index = next(iter(pending))
            base_graph = replace(
                g,
                nodes=tuple(
                    replace(n, row=n.row - int(n.row > index))
                    for n in g.nodes
                    if n.row != index
                ),
                edges=tuple(
                    replace(e, row=e.row - int(e.row > index))
                    for e in g.edges
                    if e.row != index
                ),
                mentions=tuple(
                    replace(m, row=m.row - int(m.row > index))
                    for m in g.mentions
                    if m.row != index
                ),
            )
            safe = guard.check(
                item,
                tuple(e for i, e in enumerate(ev) if i != index),
                base_graph,
            )
            if safe.graph and solve(safe.graph).code == "bound":
                active = solve(safe.graph)
                origin = next(
                    (
                        n
                        for n in safe.graph.nodes
                        if n.kind == "assign" and n.cabinet == active.target
                    ),
                    None,
                )
                if (
                    origin
                    and any(
                        m.role == "cabinet" and m.text == active.target
                        for m in scan(index, ev[index])
                    )
                    and CHANGE.search(spans[index].text)
                ):
                    replacement = next(
                        (
                            edge
                            for edge in g.edges
                            if edge.row == index
                            and edge.new
                            and edge.new_span
                            and edge.effect_span
                        ),
                        None,
                    )
                    for ref, label in (
                        ("effective", "撤销生效"),
                        ("ineffective", "撤销未生效"),
                    ):
                        choices.append(dict(ref=ref, loc=label, text=spans[index].text))
                        if ref == "effective" and replacement is not None:
                            assert replacement.new_span is not None
                            assert replacement.effect_span is not None
                            candidates[ref] = replace(
                                origin,
                                row=origin.row + int(origin.row >= index),
                                cabinet=replacement.new,
                                cabinet_span=replacement.new_span,
                                action_span=replacement.effect_span,
                            )
                        else:
                            candidates[ref] = replace(
                                origin, row=origin.row + int(origin.row >= index)
                            )
                        candidate_edges[ref] = replacement
                        candidate_rows[ref] = index
    human = None
    if proof.human:
        if proof.human not in candidates:
            raise ValueError("无效映射选择")
        human = replace(
            candidates[proof.human],
            source="human",
            kind="assign" if result.code == "conflict" else "cite",
            id="human",
        )
        selected_row = candidate_rows[proof.human]
        removed_rows = (
            set(candidate_rows.values())
            if result.code == "conflict"
            else {selected_row}
        )
        base_nodes = tuple(n for n in g.nodes if n.row not in removed_rows)
        base_edges = tuple(e for e in g.edges if e.row not in removed_rows)
        confirmed = EventGraph(item, base_nodes + (human,), base_edges, g.mentions)
        selected_edge = candidate_edges.get(proof.human)
        if proof.human == "effective":
            if selected_edge is None:
                from .events import Edge

                selected_edge = Edge(
                    "revoke",
                    selected_row,
                    item,
                    human.cabinet,
                    "",
                    human.cabinet_span,
                    None,
                    human.action_span or human.cabinet_span,
                    None,
                    human.scope_span,
                )
            confirmed = replace(confirmed, edges=base_edges + (selected_edge,))
        result = solve(confirmed)
        sources = (spans[human.row],) if result.target else spans
        choices = []
    state = {"bound": "bound", "conflict": "ambiguous"}.get(result.code, "review")
    if result.code == "conflict":
        choices.sort(key=lambda choice: (choice["text"], choice["ref"]))
    return Outcome(
        Mapping(state, result.reason, sources, result.target),
        code,
        result,
        tuple(choices),
        human,
    )


def trace(proof: Proof, out: Outcome) -> dict[str, Any]:
    return dict(
        proposal=asdict(proof.graph)
        if proof.graph
        else asdict(proof.legacy)
        if proof.legacy
        else {},
        verdict=dict(code=out.verdict),
        solution=asdict(out.solution),
    )
