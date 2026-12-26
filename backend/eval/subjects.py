"""Paired, offline V3.6 subject attribution on five already revealed batches."""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from backend.kernel import actions, subjects, columns
from backend.kernel.audit import load_task
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.positions import tokens
from backend.kernel.proposals import MAX_BYTES
from backend.kernel.relations import probe
from . import clauses, positions, relations, scoped
from .scoped import Case, Row

ROOT = positions.ROOT.parent / "gemini-v35-01"
SOURCE = "c47b6cf5bc0c567e48e6ddac40efa1f12ef9dc773d5c52b5aec29ad535e1561f"
GOLD = "254b930117b148caacd384460c49a074ead65c8d9401643d1905c5cdcdf5e3a5"


def trial(case: Case) -> Row:
    task, catalog = load_task(*case[:2])
    item = task.item
    ev = columns.read_columns(catalog, item)
    scope = subjects.inspect(item, ev)
    route = scope.route
    policy = Policy(
        subjects=True,
        chain=route == "chain",
        conflict=route == "conflict",
        columns=route == "table",
    )
    plan = Plan(policy)
    checks = []
    q = None
    proposal = None
    if route == "single":
        direct = assess(item, ev, plan)
        req = probe(item, scope.selected)
        if (
            direct.mapping.state == "review"
            and len(json.dumps(req, ensure_ascii=False).encode()) <= MAX_BYTES
        ):
            q = req
            accepted = []
            policy = Policy(subjects=True, positioned=True)
            codes = list(
                dict.fromkeys(k for k, _ in tokens(scope.selected[0].span.text))
            )
            for key in codes if len(codes) <= 4 else []:
                suggestion = positions.locate(q, key)
                check = assess(item, ev, Plan(policy, json.dumps(suggestion)))
                checks.append(
                    dict(
                        proposal=suggestion,
                        gate=check.code,
                        reason=check.mapping.reason,
                    )
                )
                if check.code == "accepted":
                    accepted.append(suggestion)
            proposal = accepted[0] if len(accepted) == 1 else positions.locate(q, "")
            plan = Plan(policy, json.dumps(proposal))
    elif route == "table" and scope.selected[0].header:
        table = columns.request(item, scope.selected)
        if len(json.dumps(table, ensure_ascii=False).encode()) <= MAX_BYTES:
            plan = Plan(policy, json.dumps(columns.propose(table)))
    checked = assess(item, ev, plan)
    row = relations.run(case, plan=plan)
    row.update(
        gate=checked.code,
        checks=checks,
        attempts=len(checks),
        proposal=proposal,
        marks=[asdict(m) for m in checked.marks],
        accepted=checked.code == "accepted",
        subject_request=q,
        calls=int(q is not None),
        chain_checked=route == "chain",
        conflict_precheck=route == "conflict",
        input_bytes=len(json.dumps(q, ensure_ascii=False).encode()) if q else 0,
        output_bytes=len((plan.reply or "").encode()),
    )
    return row


def predict(inputs: dict[str, Case]) -> Row:
    base = positions.predict(inputs)["runs"]["conflicts"]
    rows = []
    for old in base:
        item = old["item"]
        case = inputs[item]
        _, catalog = load_task(*case[:2])
        ev = columns.read_columns(catalog, item)
        scope = subjects.inspect(item, ev)
        # Only switch the decision for cross-item text. Never select by score.
        changed = any(
            len(r.mentions) > 1 or (r.role == "unknown" and r.mentions)
            for r in scope.rows
        )
        row = trial(case) if changed else dict(old, subject_scope=asdict(scope))
        row["subject_checked"] = changed
        rows.append(row)
    return dict(runs=dict(v35=base, subjects=rows), model=None)


def predict_actions(inputs: dict[str, Case]) -> Row:
    base = predict(inputs)["runs"]["subjects"]
    rows = []
    plan = Plan(Policy(subjects=True, actions=True))
    for old in base:
        row = dict(old, action_checked=False)
        rows.append(row)
        if old["state"] != "review" or old["key"]:
            continue
        item = old["item"]
        case = inputs[item]
        _, catalog = load_task(*case[:2])
        ev = columns.read_columns(catalog, item)
        scope = subjects.inspect(item, ev)
        owner = actions.owner(scope)
        if owner is None or not actions.multiple(owner.body()):
            continue
        checked = assess(item, ev, plan)
        assert checked.actions is not None
        result = relations.run(case, plan=plan)
        # Keep the cost and rejected proposals of the preceding local stage.
        for field in ("calls", "input_bytes", "output_bytes", "elapsed_us"):
            result[field] += old[field]
        row.update(
            result,
            action_checked=True,
            actions=asdict(checked.actions),
            gate=checked.code,
            prior_gate=old["gate"],
        )
    return dict(runs=dict(subjects=base, actions=rows), model=None)


def predict_tables(inputs: dict[str, Case]) -> Row:
    base = predict_actions(inputs)["runs"]["actions"]
    rows = []
    plan = Plan(Policy(joint=True))
    for old in base:
        row = dict(old, table_checked=False)
        rows.append(row)
        if old["state"] != "review" or old["key"]:
            continue
        item = old["item"]
        case = inputs[item]
        _, catalog = load_task(*case[:2])
        ev = columns.read_columns(catalog, item)
        candidates = [e for e in ev if e.header is not None]
        if len(ev) != 1 or len(candidates) != 1:
            continue
        checked = assess(item, ev, plan)
        if not checked.mapping.key:
            continue
        result = relations.run(case, plan=plan)
        for field in ("calls", "input_bytes", "output_bytes", "elapsed_us"):
            result[field] += old[field]
        row.update(
            result,
            table_checked=True,
            columns=[asdict(c) for c in checked.columns],
            gate=checked.code,
            prior_gate=old["gate"],
        )
    return dict(runs=dict(subjects=base, actions=base, tables=rows), model=None)


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--actions", action="store_true")
    cli.add_argument("--tables", action="store_true")
    args = cli.parse_args()
    out = args.out
    run = (
        predict_tables if args.tables else predict_actions if args.actions else predict
    )
    before, after, flag = (
        ("actions", "tables", "table_checked")
        if args.tables
        else ("subjects", "actions", "action_checked")
        if args.actions
        else ("v35", "subjects", "subject_checked")
    )
    evaluate(out, run, before, after, flag)


def evaluate(out, run, before, after, flag, *, paired_gate=False):
    out.mkdir(parents=True, exist_ok=False)
    failed = False
    for name, root, source, gold, answer in (
        ("v35", ROOT, SOURCE, GOLD, "expected.txt"),
        ("v34", positions.ROOT, positions.SOURCE, positions.GOLD, "expected.txt"),
        ("v33", clauses.ROOT, clauses.SOURCE, clauses.GOLD, "expected.txt"),
        (
            "external",
            relations.ARCHIVE,
            relations.SOURCE,
            relations.GOLD,
            "expected-received.txt",
        ),
        ("development", scoped.ROOT, scoped.SOURCES, scoped.GOLD, "expected.txt"),
    ):
        raw = run(scoped.cases(root / "sources.json", source))
        raw["source"] = source
        lock = relations.save(out / f"{name}-predictions.json", raw)
        labels = {
            item: (state, proof)
            for item, state, *proof in (
                line.split()
                for line in scoped.checked(root / answer, gold).splitlines()
            )
        }
        arms = {}
        passed = {}
        for key, rows in raw["runs"].items():
            if len(rows) != len(labels) or {r["item"] for r in rows} != labels.keys():
                raise ValueError("对照任务不配对")
            arms[key] = scoped.summarize(
                [scoped.grade(r, labels[r["item"]]) for r in rows]
            )
            passed[key] = {r["item"] for r in arms[key]["rows"] if r["passed"]}
        stats = dict(
            gains=sorted(passed[after] - passed[before]),
            losses=sorted(passed[before] - passed[after]),
            affected=[r["item"] for r in raw["runs"][after] if r[flag]],
        )
        relations.save(
            out / f"{name}-result.json", dict(arms=arms, lock=lock, gold=gold, **stats)
        )
        print(
            name,
            stats,
            {
                k: [v["passed"], v["auto_correct"], v["unsafe"], v["calls"]]
                for k, v in arms.items()
            },
        )
        if arms[after]["unsafe"]:
            raise SystemExit("STOP unsafe")
        failed |= bool(stats["losses"])
    if failed and not paired_gate:
        raise SystemExit("出现退化或误放行，已保留结果")


if __name__ == "__main__":
    main()
