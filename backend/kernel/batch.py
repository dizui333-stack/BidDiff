"""Append-only DAG. Dependencies can reference only previously registered nodes."""

from collections import OrderedDict, defaultdict
from dataclasses import dataclass


@dataclass(frozen=True)
class Node:
    id: str
    index: int
    kind: str
    deps: tuple[str, ...]


class Graph:
    def __init__(self) -> None:
        self._nodes: dict[str, Node] = {}
        self._waiting: dict[str, list[str]] = defaultdict(list)
        self._remaining: dict[str, int] = {}
        self._ready: OrderedDict[str, Node] = OrderedDict()
        self._running: set[str] = set()
        self._done: set[str] = set()

    def add(self, id: str, index: int, kind: str, deps: tuple[str, ...] = ()) -> None:
        if (
            id in self._nodes
            or len(set(deps)) != len(deps)
            or any(d not in self._nodes for d in deps)
        ):
            raise ValueError("重复任务或依赖无效")
        node = self._nodes[id] = Node(id, index, kind, deps)
        pending = [d for d in deps if d not in self._done]
        for d in pending:
            self._waiting[d].append(id)
        self._remaining[id] = len(pending)
        if not pending:
            self._ready[id] = node

    def pop(self, preferred: str | None = None) -> Node:
        if not self._ready:
            raise ValueError("当前没有可执行的任务")
        key = preferred if preferred is not None else next(iter(self._ready))
        if key not in self._ready:
            raise ValueError("只能选择依赖已满足的任务")
        node = self._ready.pop(key)
        self._running.add(node.id)
        return node

    def done(self, id: str) -> None:
        if id not in self._running:
            raise ValueError("任务尚未开始或已完成")
        self._running.remove(id)
        self._done.add(id)
        for child in self._waiting.pop(id, []):
            self._remaining[child] -= 1
            if self._remaining[child] == 0:
                self._ready[child] = self._nodes[child]

    def __len__(self) -> int:
        return len(self._nodes) - len(self._done)
