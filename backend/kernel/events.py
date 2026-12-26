"""Immutable receipt-relative proposal format."""

from dataclasses import dataclass, asdict
from typing import Any, Literal, get_args, get_origin, get_type_hints
import json
from .scoped import _unique

NodeKind = Literal[
    "assign", "register", "approve_register", "pending", "excluded", "cite"
]
EdgeKind = Literal["revoke", "supersede"]


@dataclass(frozen=True)
class Mention:
    row: int
    role: Literal["item", "cabinet"]
    text: str
    span: tuple[int, int]


@dataclass(frozen=True)
class Node:
    id: str
    kind: NodeKind
    row: int
    item: str
    cabinet: str
    item_span: tuple[int, int]
    cabinet_span: tuple[int, int]
    action_span: tuple[int, int] | None
    scope_span: tuple[int, int]
    source: Literal["text", "table", "human"]
    cells: tuple[tuple[str, tuple[int, int]], ...] = ()


@dataclass(frozen=True)
class Edge:
    kind: EdgeKind
    row: int
    item: str
    old: str
    new: str
    old_span: tuple[int, int]
    new_span: tuple[int, int] | None
    revoke_span: tuple[int, int]
    effect_span: tuple[int, int] | None
    scope_span: tuple[int, int]
    sequence: str = ""
    reference: str = ""


@dataclass(frozen=True)
class EventGraph:
    item: str
    nodes: tuple[Node, ...]
    edges: tuple[Edge, ...]
    mentions: tuple[Mention, ...]


def _decode(t: Any, value: Any) -> Any:
    args = get_args(t)
    if t in (int, str):
        if type(value) is t and (t is str or value >= 0):
            return value
    elif get_origin(t) is Literal:
        if value in args:
            return value
    elif get_origin(t) is tuple:
        if isinstance(value, list):
            if args[-1] is Ellipsis:
                return tuple(_decode(args[0], v) for v in value)
            if len(value) == len(args):
                return tuple(_decode(k, v) for k, v in zip(args, value, strict=True))
    elif type(None) in args:
        return None if value is None else _decode(args[0], value)
    elif t in (Node, Edge, Mention, EventGraph) and isinstance(value, dict):
        hints = get_type_hints(t)
        if value.keys() <= hints.keys():
            try:
                return t(**{k: _decode(hints[k], v) for k, v in value.items()})
            except TypeError as exc:
                raise ValueError("missing field") from exc
    raise ValueError("invalid event field")


def from_json(raw: str) -> EventGraph:
    graph = _decode(EventGraph, json.loads(raw, object_pairs_hook=_unique))
    if not isinstance(graph, EventGraph):
        raise ValueError("invalid graph")
    return graph


def to_json(graph: EventGraph) -> str:
    raw = json.dumps(asdict(graph), ensure_ascii=False, sort_keys=True)
    if from_json(raw) != graph:
        raise ValueError("invalid event")
    return raw
