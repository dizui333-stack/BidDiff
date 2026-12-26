"""Offline V3.5 position proposals. Only local request text enters locate()."""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re
from backend.kernel.audit import load_task
from backend.kernel import columns, conflicts
from backend.kernel.proposals import MAX_BYTES
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.positions import tokens
from backend.kernel.relations import read
from . import clauses, proposals, relations, scoped
from .relations import Row
from .scoped import Case

from backend.kernel.local_plan import locate

ROOT = clauses.ROOT.parent / "gemini-v34-01"
SOURCE = "859e06d9efe2c7a41e53cf0a22583c6a2f8d31b170dcda5660003ea33904c0ea"
GOLD = "9daa6b4416cc73e2333775d6611047c8ae3b13b33f504e71309bed661d3c3052"
REPLY = "07735164f31b020ccd1b020f090299dae6a8fec20abac2bde643400fb5624dab"
POSITIONED = Policy(positioned=True)


def column_trial(case: Case, baseline: Row) -> Row:
    """Change only the single table decision. Reuse other predictions unchanged."""
    task, catalog = load_task(*case[:2])
    ev = columns.read_columns(catalog, task.item)
    if len(ev) != 1 or not columns.SEP.search(ev[0].span.text):
        return baseline
    # Legacy inline mappings have three fields but no header row.
    if not ev[0].header and re.fullmatch(
        rf"采购项[ \t]*{task.item}[ \t]*[|｜][ \t]*对应柜位[ \t]*[|｜][ \t]*[A-Za-z0-9_-]+",
        ev[0].span.text,
    ):
        return baseline
    q = columns.request(task.item, ev) if ev[0].header else None
    size = len(json.dumps(q, ensure_ascii=False).encode()) if q else 0
    suggestion = columns.propose(q) if q and size <= MAX_BYTES else None
    plan = Plan(Policy(columns=True), json.dumps(suggestion) if suggestion else None)
    checked = assess(task.item, ev, plan)
    row = relations.run(case, plan=plan)
    row.update(
        gate=checked.code,
        column_request=q,
        column_proposal=suggestion,
        columns=[asdict(c) for c in checked.columns],
        column_checked=True,
        header_row=ev[0].header.idx if ev[0].header else None,
        row=ev[0].span.idx,
        column_input_bytes=size,
        column_output_bytes=len((plan.reply or "").encode()),
    )
    return row


def predict(inputs: dict[str, Case], replies: dict[str, Row] | None = None) -> Row:
    questions = proposals.prepare(inputs)
    if replies is not None:
        clauses.validate_replies(questions, replies)
    pending = {q["item"]: q for q in questions}
    runs: dict[str, list[Row]] = {
        arm: [] for arm in ("bidirectional", "first", "last", "enumerate")
    }
    if replies is not None:
        runs["replay"] = []
    for item, case in inputs.items():
        if item not in pending:
            standard = clauses.trial(case, None)
            for rows in runs.values():
                rows.append(standard)
            continue
        q = pending[item]
        codes = list(dict.fromkeys(k for k, _ in tokens(q["evidence"][0]["text"])))
        candidates = codes if len(codes) <= 4 else []
        task, catalog = load_task(*case[:2])
        ev = read(catalog, task.item)
        attempts = []
        accepted = []
        for key in candidates:
            proposal = locate(q, key)
            result = assess(item, ev, Plan(POSITIONED, json.dumps(proposal)))
            attempts.append(
                dict(proposal=proposal, gate=result.code, reason=result.mapping.reason)
            )
            if result.code == "accepted":
                accepted.append(key)
        # Freeze choices before any downstream queries. No ranking by inventory.
        choices = dict(
            first=candidates[0] if candidates else "",
            last=candidates[-1] if candidates else "",
            enumerate=accepted[0] if len(accepted) == 1 else "",
        )
        if replies is not None:
            choices["replay"] = replies[q["request_id"]]["cabinet"]
        runs["bidirectional"].append(clauses.enumerate_cabinets(case, q))
        for name, cabinet in choices.items():
            row = clauses.trial(case, locate(q, cabinet), POSITIONED)
            row.update(
                positions_by="local",
                cabinet_by="historical" if name == "replay" else "local",
            )
            if name == "enumerate":
                row.update(checks=attempts, candidates=codes, attempts=len(attempts))
                if not attempts:
                    row["gate"] = "budget" if codes else "anchor"
            runs[name].append(row)
    runs["columns"] = [column_trial(inputs[r["item"]], r) for r in runs["enumerate"]]
    runs["chains"] = []
    for baseline in runs["columns"]:
        evidence = baseline["evidence"]
        if len(evidence) > 1 and any(
            re.search(r"撤销|变更|取消|作废|废止|改由|替代|调整至", e["text"])
            for e in evidence
        ):
            row = relations.run(inputs[baseline["item"]], plan=Plan(Policy(chain=True)))
            row.update(chain_checked=True)
            runs["chains"].append(row)
        else:
            runs["chains"].append(baseline)
    runs["conflicts"] = []
    for baseline in runs["chains"]:
        evidence = baseline["evidence"]
        item = baseline["item"]
        candidate = None
        if len(evidence) > 1 and not baseline.get("chain_checked"):
            task, catalog = load_task(*inputs[item][:2])
            candidate = conflicts.inspect(item, columns.read_columns(catalog, item))
        if candidate and candidate.code == "conflict":
            row = relations.run(inputs[item], plan=Plan(Policy(conflict=True)))
            row.update(conflict_checked=True)
            runs["conflicts"].append(row)
        else:
            runs["conflicts"].append(baseline)
    return dict(requests=questions, runs=runs, model=None)


def grade(raw: Row, path: Path, digest: str) -> Row:
    labels = {}
    for line in scoped.checked(path, digest).splitlines():
        item, state, *proof = line.split()
        if item in labels or not proof:
            raise ValueError("重复或缺少标准证据")
        labels[item] = (state, proof)
    arms = {}
    for name, rows in raw["runs"].items():
        if len(rows) != len(labels) or {r["item"] for r in rows} != set(labels):
            raise ValueError("对照任务不配对")
        arms[name] = scoped.archived_summary(
            [scoped.grade(r, labels[r["item"]]) for r in rows]
        )
    old = {r["item"] for r in arms["bidirectional"]["rows"] if r["passed"]}
    new = {r["item"] for r in arms["enumerate"]["rows"] if r["passed"]}
    result: Row = dict(arms=arms, gains=sorted(new - old), losses=sorted(old - new))
    if "columns" not in arms:
        return result
    extended = {r["item"] for r in arms["columns"]["rows"] if r["passed"]}
    checks = [r for r in arms["columns"]["rows"] if r.get("column_checked")]
    result = dict(
        **result,
        column_gains=sorted(extended - new),
        column_losses=sorted(new - extended),
        column_checks=len(checks),
        column_bound=sum(r["gate"] == "table" for r in checks),
    )
    if "chains" not in arms:
        return result
    passed = {r["item"] for r in arms["chains"]["rows"] if r["passed"]}
    trials = [r for r in arms["chains"]["rows"] if r.get("chain_checked")]
    result = dict(
        **result,
        chain_gains=sorted(passed - extended),
        chain_losses=sorted(extended - passed),
        chain_checks=len(trials),
        chain_bound=sum(r["gate"] == "change" for r in trials),
    )
    if "conflicts" not in arms:
        return result
    conflict_passed = {r["item"] for r in arms["conflicts"]["rows"] if r["passed"]}
    conflict_trials = [
        r for r in arms["conflicts"]["rows"] if r.get("conflict_checked")
    ]
    return dict(
        **result,
        conflict_gains=sorted(conflict_passed - passed),
        conflict_losses=sorted(passed - conflict_passed),
        conflict_checks=len(conflict_trials),
        conflict_bound=sum(r["gate"] == "conflict" for r in conflict_trials),
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="V3.5 已见材料离线回归")
    parser.add_argument("--out", required=True, type=Path)
    out = parser.parse_args().out
    out.mkdir(parents=True, exist_ok=False)
    failed = False
    for name, root, source, gold, answer, replay in (
        ("v34", ROOT, SOURCE, GOLD, "expected.txt", REPLY),
        (
            "v33",
            clauses.ROOT,
            clauses.SOURCE,
            clauses.GOLD,
            "expected.txt",
            clauses.REPLY,
        ),
        (
            "external",
            relations.ARCHIVE,
            relations.SOURCE,
            relations.GOLD,
            "expected-received.txt",
            None,
        ),
        ("development", scoped.ROOT, scoped.SOURCES, scoped.GOLD, "expected.txt", None),
    ):
        inputs = scoped.cases(root / "sources.json", source)
        replies = (
            clauses.decode_replies(
                scoped.checked(root / "replies.json", replay).encode()
            )
            if replay
            else None
        )
        raw = predict(inputs, replies)
        raw.update(source=source, reply_sha256=replay)
        lock = relations.save(out / f"{name}-predictions.json", raw)
        result = grade(raw, root / answer, gold)
        result.update(lock=lock, gold=gold)
        relations.save(out / f"{name}-result.json", result)
        for arm, group in result["arms"].items():
            print(
                name,
                arm,
                {k: group[k] for k in ("passed", "auto_correct", "accepted", "unsafe")},
            )
            failed |= bool(group["unsafe"])
        print(
            name,
            "column checks",
            result["column_checks"],
            "bound",
            result["column_bound"],
            "gains",
            result["column_gains"],
            "losses",
            result["column_losses"],
        )
        print(
            name,
            "chain checks",
            result["chain_checks"],
            "bound",
            result["chain_bound"],
            "gains",
            result["chain_gains"],
            "losses",
            result["chain_losses"],
        )
        print(
            name,
            "conflict checks",
            result["conflict_checks"],
            "bound",
            result["conflict_bound"],
            "gains",
            result["conflict_gains"],
            "losses",
            result["conflict_losses"],
        )
        failed |= bool(
            result["losses"]
            or result["column_losses"]
            or result["chain_losses"]
            or result["conflict_losses"]
        )
    if failed:
        raise SystemExit("存在误放行或旧题退化，已保留结果")


if __name__ == "__main__":
    main()
