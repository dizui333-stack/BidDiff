from dataclasses import replace
import pytest
from backend.kernel.events import Node, Edge, EventGraph, from_json, to_json
from backend.kernel.graph import solve


def node(k="A", kind="assign", i=0, item="91"):
    return Node(str(i), kind, i, item, k, (0, 2), (3, 4), (5, 6), (0, 6), "text")


def edge(old="A", new="B", i=1, **kwargs):
    return replace(
        Edge(
            "supersede" if new else "revoke",
            i,
            "91",
            old,
            new,
            (3, 4),
            (6, 7) if new else None,
            (4, 5),
            (7, 8) if new else None,
            (0, 8),
        ),
        **kwargs,
    )


@pytest.mark.parametrize(
    "nodes,edges,code,target",
    [
        ([node()], [], "bound", "A"),
        ([node()], [edge()], "bound", "B"),
        ([node()], [edge(), edge("B", "C", 2)], "bound", "C"),
        ([node()], [edge(new="")], "withdrawn", ""),
        ([node()], [edge(), edge("C", "D", 2)], "disconnected", ""),
        ([node()], [edge(), edge("A", "C", 2)], "branch", ""),
        ([node()], [edge(), edge("B", "a", 2)], "cycle", ""),
        ([node(), node("X", i=2)], [], "conflict", ""),
        ([node(), node("X", i=2)], [edge()], "conflict", ""),
        ([node(), node(i=2)], [], "duplicate", ""),
        ([node(), node("X", "pending", 2)], [], "pending", ""),
        ([node(), node("A", "pending", 2)], [edge()], "bound", "B"),
        ([node(kind="register")], [], "origin", ""),
        ([node(kind="register"), node(kind="approve_register", i=2)], [], "bound", "A"),
        ([node(kind="register")], [edge()], "bound", "B"),
        ([node()], [edge(effect_span=None)], "inactive", ""),
        ([node()], [edge(sequence="2")], "disconnected", ""),
        (
            [node()],
            [edge(sequence="1"), edge("B", "C", 2, reference="3")],
            "disconnected",
            "",
        ),
        ([node(), node("Z", i=2, item="92")], [], "bound", "A"),
        ([node(), node("Z", "excluded", 2)], [], "bound", "A"),
    ],
)
def test_pure_structure(nodes, edges, code, target):
    for flip in (False, True):

        def reorder(xs):
            return (
                tuple(replace(x, row=4 - x.row) for x in reversed(xs))
                if flip
                else tuple(xs)
            )

        graph = EventGraph("91", reorder(nodes), reorder(edges), ())
        assert from_json(to_json(graph)) == graph
        out = solve(graph)
        assert (out.code, out.target) == (code, target)
        if code == "conflict":
            assert out.evidence_rows == tuple(
                sorted([graph.edges[0].row if edges else (4 if flip else 0), 2])
            )
        if target and edges:
            assert out.evidence_rows == (4 - edges[-1].row if flip else edges[-1].row,)


def test_closed_schema():
    raw = to_json(EventGraph("91", (node(),), (), ()))
    for bad in (
        '{"item":"91",' + raw[1:],
        '{"x":1,' + raw[1:],
        raw.replace("assign", "invalid"),
        raw.replace('"row": 0', '"row": true'),
    ):
        with pytest.raises(ValueError):
            from_json(bad)
