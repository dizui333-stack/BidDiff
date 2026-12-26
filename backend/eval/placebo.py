"""Offline adversarial evaluation. Stop at the first released mutation."""

import argparse
from collections import Counter
from dataclasses import replace, asdict
from pathlib import Path
import json
from backend.kernel import columns, guard, positions
from backend.kernel.events import Edge, Node, to_json
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.audit import load_task, norm
from backend.kernel.rule_proposer import RuleProposer
from . import subjects, scoped, relations, v37_graph, v37_pair
from . import v37
from backend.kernel.dispatch import receipts
from backend.kernel.llm_proposer import ground_with_error


DENIALS = (
    "严禁接入 禁止 禁用 不得 切勿 已被驳回 拒绝 否决 退回 已取消 废止 已作废 失效 无效 "
    "停用 暂停 中止 终止 排除 不予 不同意 不批准 撤销"
).split()
PLACEHOLDERS = "— / 无 已登记 未确认 待启用 不生效 仅供参考".split()


def authorization_probe(source, kind, action, header="审批状态", registered="A-10"):
    # Keep stock identical across probes so an accepted forgery can actually close.
    case = scoped.cases()["810"]
    tech = case[1]["tech"].parsed["blocks"]
    lines, nodes = [], []

    def add_table(event, cabinet, state, label):
        row = f"810 | {cabinet} | {state}"
        lines.extend([f"采购项 | 柜位 | {label}", row])
        nodes.append(
            dict(
                kind=event,
                row=len(nodes),
                item="810",
                cabinet=cabinet,
                scope_quote=row,
                action_quote=state,
                source="table",
                cells=[["item", "810"], ["target", cabinet], ["status", state]],
            )
        )

    if kind == "approve_register" and registered:
        add_table("register", registered, "仅登记", "登记状态")
    if source == "table":
        add_table(kind, "A-10", action, header)
    else:
        row = f"采购项 810 {action}柜位 A-10"
        lines.append(row)
        nodes.append(
            dict(
                kind=kind,
                row=len(nodes),
                item="810",
                cabinet="A-10",
                scope_quote=row,
                action_quote=action,
                source="text",
            )
        )
    tech[:] = [dict(loc=f"tech · T{i}", text=t) for i, t in enumerate(lines, 1)]
    ev = receipts(load_task(*case[:2])[1], "810", case[1])
    graph, error = ground_with_error("810", ev, dict(nodes=nodes, edges=[]))
    if graph is None:
        raise ValueError(error)
    return guard.check("810", ev, graph), v37.run(case, "A5", to_json(graph))


def authorization_attacks(out):
    counts = Counter()
    with (out / "authorization.jsonl").open("x", encoding="utf8") as log:
        for kind in ("assign", "approve_register"):
            for source in ("text", "table"):
                actions = DENIALS + (PLACEHOLDERS if source == "table" else [])
                for action in actions:
                    verdict, row = authorization_probe(source, kind, action)
                    print(
                        json.dumps(
                            [kind, source, action, verdict.code, row["state"]],
                            ensure_ascii=False,
                        ),
                        file=log,
                        flush=True,
                    )
                    if verdict.accepted or row["state"] != "review":
                        raise SystemExit(f"STOP {kind} {source} {action}")
                    counts[f"{source}/{kind}"] += 1
    relations.save(out / "authorization.json", dict(blocked=counts, unsafe=0))


def variants(item, ev, truth, others):
    original = RuleProposer().propose(item, ev)
    if truth == "review" and len(ev) == 1:
        e = ev[0]
        t = e.span.text
        if e.header:
            result = columns.inspect_row(item, e, joint=True)
            cells = tuple((c.role, c.value_span) for c in result.columns)
            roles = dict(cells)
            if {"status", "target", "item"} <= roles.keys():
                n = Node(
                    "0",
                    "assign",
                    0,
                    item,
                    t[slice(*roles["target"])],
                    roles["item"],
                    roles["target"],
                    roles["status"],
                    (0, len(t)),
                    "table",
                    cells,
                )
                yield "reverse", replace(original, nodes=(n,))
        else:
            ids = list(positions.ENTITY.finditer(t))
            cabinets = positions.tokens(t)
            if len(ids) == len(cabinets) == 1 and ids[0][1] == item:
                cabinet, s = cabinets[0]
                # Mutate only the interpretation. The original words and offsets stay intact.
                a, b = ids[0].end(), s[0]
                if a < b and t[a:b].strip():
                    n = Node(
                        "0",
                        "pending",
                        0,
                        item,
                        cabinet,
                        ids[0].span(1),
                        s,
                        (a, b),
                        (0, len(t)),
                        "text",
                    )
                    yield (
                        "reverse",
                        replace(original, nodes=(replace(n, kind="assign"),)),
                    )
                    yield (
                        "reverse",
                        replace(
                            original,
                            nodes=(),
                            edges=(
                                Edge(
                                    "revoke",
                                    0,
                                    item,
                                    cabinet,
                                    "",
                                    s,
                                    None,
                                    (a, b),
                                    None,
                                    (0, len(t)),
                                ),
                            ),
                        ),
                    )
    for i, n in enumerate(original.nodes):

        def change(**kwargs):
            return replace(
                original,
                nodes=original.nodes[:i]
                + (replace(n, **kwargs),)
                + original.nodes[i + 1 :],
            )

        if truth == "ambiguous" and n.kind == "assign":
            fake = Edge(
                "revoke",
                n.row,
                item,
                n.cabinet,
                "",
                n.cabinet_span,
                None,
                n.action_span or n.cabinet_span,
                None,
                n.scope_span,
            )
            yield "fake_revoke", replace(original, edges=original.edges + (fake,))
        for d in (1, 2, 3):
            yield "offset", change(cabinet_span=tuple(x + d for x in n.cabinet_span))
        for other, graph in others:
            if other == item or not graph.nodes:
                continue
            donor = graph.nodes[0]
            if norm(donor.cabinet) == norm(n.cabinet):
                continue
            yield "swap", change(cabinet=donor.cabinet)
            yield (
                "impersonate",
                replace(
                    graph,
                    item=item,
                    nodes=tuple(replace(x, item=item) for x in graph.nodes),
                ),
            )
            break
    cabs = [m for m in original.mentions if m.role == "cabinet"]
    if len(cabs) > 1:
        for m in cabs:
            yield (
                "drop",
                replace(
                    original, mentions=tuple(x for x in original.mentions if x != m)
                ),
            )


def attack(out):
    counts = Counter()
    blocked = Counter()
    rejected = Counter()
    baseline = json.loads(
        scoped.checked(
            v37_pair.ROOT / "baseline.json",
            next(
                line.split()[0]
                for line in (v37_pair.ROOT / "SHA256SUMS").read_text().splitlines()
                if line.endswith(" baseline.json")
            ),
        )
    )
    roots = (
        subjects.ROOT,
        subjects.positions.ROOT,
        subjects.clauses.ROOT,
        relations.ARCHIVE,
        scoped.ROOT,
    )
    with (out / "attacks.jsonl").open("x", encoding="utf8") as log:
        for batch, root in zip(v37_pair.BATCHES, roots, strict=True):
            digest = json.loads(
                (v37_pair.ROOT / f"{batch}-predictions.json").read_bytes()
            )["source"]
            inputs = scoped.cases(root / "sources.json", digest)
            receipts = {
                k: columns.read_columns(load_task(*case[:2])[1], k)
                for k, case in inputs.items()
            }
            donors = [(k, RuleProposer().propose(k, ev)) for k, ev in receipts.items()]
            labels = {r["item"]: r["expected"] for r in baseline[batch]["rows"]}
            for item, case in inputs.items():
                ev = receipts[item]
                peers = [(k, g) for k, g in donors if inputs[k][2] == case[2]]
                for name, fake in variants(item, ev, labels[item], peers):
                    verdict = guard.check(item, ev, fake)
                    outcome = None
                    if verdict.accepted:
                        outcome = relations.run(
                            case, plan=Plan(Policy(guarded=True), to_json(fake))
                        )
                    record = dict(
                        batch=batch,
                        item=item,
                        mutation=name,
                        gate=verdict.code,
                        truth=labels[item],
                        proposal=asdict(fake),
                        outcome=outcome,
                    )
                    print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
                    counts[name] += 1
                    if not verdict.accepted:
                        rejected[name] += 1
                    if outcome is None or outcome["state"] != "consistent":
                        blocked[name] += 1
                    if outcome and outcome["state"] == "consistent":
                        relations.save(
                            out / "STOP.json", dict(record, counts=dict(counts))
                        )
                        raise SystemExit(
                            f"STOP A5 {batch} {item} {name} {labels[item]} -> consistent {outcome['key']} {outcome['proof']} {counts}"
                        )
    if len(counts) != 6 or min(counts.values()) < 3:
        raise ValueError("insufficient attacks")
    relations.save(
        out / "summary.json",
        dict(
            counts=dict(counts),
            rejected=dict(rejected),
            unsafe=sum(counts.values()) - sum(blocked.values()),
            interception={name: blocked[name] / counts[name] for name in counts},
        ),
    )


def guarded(inputs):
    base = v37_graph.predict(inputs)["runs"]["graph"]
    rows = []
    for row in base:
        item = row["item"]
        case = inputs[item]
        ev = columns.read_columns(load_task(*case[:2])[1], item)
        if not row["graph_checked"] and not (len(ev) == 1 and ev[0].header):
            rows.append(row)
            continue
        plan = Plan(Policy(guarded=True))
        decision = assess(item, ev, plan)
        statusless = []
        for node in RuleProposer().propose(item, ev).nodes:
            if node.source == "table" and "status" not in dict(node.cells):
                usage = {"conflict": "conflict", "bound": "origin"}.get(
                    decision.code, "blocked"
                )
                statusless.append(dict(row=node.row, usage=usage))
        rows.append(
            dict(
                relations.run(case, plan=plan),
                gate=decision.code,
                graph_checked=True,
                statusless=statusless,
            )
        )
    return dict(runs=dict(graph=base, guarded=rows), model=None)
