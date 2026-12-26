"""Paired V3.2 experiment. No model calls. External replies are untrusted data."""

from __future__ import annotations
import argparse
from dataclasses import asdict
import json
from pathlib import Path
from hashlib import sha256
from time import perf_counter_ns
from typing import Any
from backend.kernel.attachments import Call, ExceptionReceipt, RoutedTools
from backend.kernel.audit import load_task
from backend.kernel.planner import verify
from backend.kernel.proposals import Claim
from backend.kernel.bindings import Plan, assess
from backend.kernel.columns import read_columns
from backend.kernel import subjects
from backend.kernel.relations import (
    Fact,
    UNKNOWN,
    read,
    resolve,
    interpret,
    probe,
    verified,
)
from backend.kernel.scoped import _unique
from . import scoped as old

ARCHIVE = old.ROOT.parents[1] / "fixtures" / "gemini-v31-01"
SOURCE = "02465f9142956616bd137d9b13e25c3a0bec3bbcf3b26dce7bd4212cceebb776"
GOLD = "cb73daca545df58f5e2aef68905e85ddaea18a0b279dfbceb72885e3f22b8df5"
ARMS = ("legacy", "strict", "no_table", "no_change", "complete")
Row = dict[str, Any]


def corpus(name: str) -> dict[str, old.Case]:
    if name == "external":
        return old.cases(ARCHIVE / "sources.json", SOURCE)
    if name == "development":
        return old.cases()
    raise ValueError("未知材料")


def run(
    case: old.Case,
    *,
    tables: bool = True,
    changes: bool = True,
    exhaustive: bool = False,
    replies: dict[str, Row] | None = None,
    requests: list[Row] | None = None,
    claim: Claim | None = None,
    plan: Plan | None = None,
) -> Row:
    start = perf_counter_ns()
    change, docs, project = case
    task, catalog = load_task(change, docs)
    ev = (
        read_columns(catalog, task.item)
        if plan
        and (
            plan.policy.columns
            or plan.policy.joint
            or plan.policy.event_graph
            or plan.policy.guarded
            or plan.policy.chain
            or plan.policy.conflict
            or plan.policy.subjects
        )
        else read(catalog, task.item)
    )
    chain = None
    conflict = None
    original = ev
    attribution = {}
    if plan is not None:
        if (
            replies is not None
            or claim
            or exhaustive
            or not tables
            or not changes
            or requests is not None
        ):
            raise ValueError("分句策略必须独立运行")
        checked = assess(task.item, ev, plan)
        if plan.policy.subjects:
            scope = subjects.inspect(task.item, original)
            attribution = dict(subject_scope=asdict(scope))
            if scope.route != "unresolved" or checked.actions is not None:
                ev = scope.selected
        mapping, chain, conflict = checked.mapping, checked.chain, checked.conflict
    else:
        mapping = resolve(task.item, ev, tables=tables, changes=changes)
    if plan is not None and checked.actions is not None:
        facts = [Fact("assign", mapping.key) if mapping.key else UNKNOWN]
    elif plan is not None and plan.policy.joint:
        facts = [
            Fact("table", mapping.key) if e.span is mapping.sources[0] else UNKNOWN
            for e in ev
        ]
    elif conflict:
        facts = [Fact("conflict", a.target) for a in conflict.assignments]
        facts.extend([UNKNOWN] * (len(ev) - len(facts)))
    elif chain:
        facts = [Fact(step.kind, step.target, step.old) for step in chain.steps]
    elif plan and plan.policy.columns:
        facts = [
            Fact("table", mapping.key) if mapping.state == "bound" else UNKNOWN
            for _ in ev
        ]
    else:
        facts = [interpret(task.item, e, tables=tables) for e in ev]
    evidence = [
        dict(
            loc=e.span.loc,
            text=e.span.text,
            header=e.header.text if e.header else "",
            header_loc=e.header.loc if e.header else "",
            **asdict(f),
        )
        for e, f in zip(ev, facts, strict=True)
    ]
    proof = [task.notice, *mapping.sources]
    trace: list[Row] = [dict(hop="mapping", key=task.item, total=len(ev))]
    state, why = mapping.state, mapping.reason
    follow = state == "bound"
    calls = 0
    accepted = False
    req_bytes = reply_bytes = 0
    gate = conflict.code if conflict else chain.code if chain else "rules"
    fallback = []
    # Give a proposer the same local evidence for all non-trivial mapping questions.
    if (
        ev
        and not (len(ev) == 1 and facts[0].kind == "table")
        and (requests is not None or replies is not None)
    ):
        req = probe(task.item, ev)
        encoded = json.dumps(req, ensure_ascii=False).encode()
        if len(encoded) <= 2048:
            if requests is not None:
                requests.append(req)
            if replies is not None:
                calls = 1
                reply = replies[req["request_id"]]
                req_bytes = len(encoded)
                reply_bytes = len(json.dumps(reply, ensure_ascii=False).encode())
                accepted = verified(req, reply, ev)
                gate = "accepted" if accepted else "rejected"
                if follow and not accepted:
                    follow = False
                    state, why = "review", "提议未通过柜位与来源核验"
        elif replies is not None and follow:
            follow = False
            state, why, gate = "review", "提议超过输入预算", "budget"
    if claim is not None and (
        follow or replies is not None or exhaustive or state != "review"
    ):
        raise ValueError("提议只用于严格模式下尚未解决的映射")
    if follow or claim is not None:
        tools = RoutedTools(docs)
        pages = [claim.page(task.item, ev) if claim else mapping.page(task.item)]
        while True:
            d = verify(
                task,
                pages,
                relations=original,
                exhaustive=exhaustive,
                claim=claim,
                plan=plan,
            )
            proof = [s for _, s in d.evidence]
            if not d.next_query:
                state, why = d.state, d.reason
                break
            if len(pages) >= 12:
                state, why = "inconclusive", "调查预算耗尽"
                break
            page = tools.query_with_scope(Call(*d.next_query), 4)
            if (
                exhaustive
                and isinstance(page, ExceptionReceipt)
                and page.confirms_clause()
                and page.witness
            ):
                fallback.append(dict(key=page.key, witness=page.witness.loc))
            pages.append(page)
        trace = [p.summary() for p in pages]
    return dict(
        item=task.item,
        **attribution,
        **(dict(chain=asdict(chain)) if chain else {}),
        **(dict(conflict=asdict(conflict)) if conflict else {}),
        project=project,
        state=state,
        reason=why,
        relation=mapping.reason,
        key=claim.cabinet if claim else mapping.key,
        proof=[s.loc.split(" · ")[-1] for s in proof],
        evidence=evidence,
        trace=trace,
        fallback=fallback,
        gate=gate,
        calls=calls,
        accepted=accepted,
        input_bytes=req_bytes,
        output_bytes=reply_bytes,
        elapsed_us=(perf_counter_ns() - start) // 1000,
    )


def predict(
    inputs: dict[str, old.Case], source: str, replies: dict[str, Row] | None = None
) -> Row:
    requests: list[Row] = []
    runs: dict[str, list[Row]] = {k: [] for k in ARMS}
    for case in inputs.values():
        runs["legacy"].append(old.trial(case, direct=True))
        runs["strict"].append(run(case, requests=requests))
        runs["no_table"].append(run(case, tables=False))
        runs["no_change"].append(run(case, changes=False))
        runs["complete"].append(run(case, exhaustive=True))
    if replies is not None:
        if set(replies) != {r["request_id"] for r in requests}:
            raise ValueError("提议与待查请求不对应")
        runs["external_replies"] = [run(c, replies=replies) for c in inputs.values()]
    return dict(source=source, requests=requests, runs=runs, model=None)


def reveal(saved: Row, gold: Path, digest: str) -> Row:
    labels = {}
    for line in old.checked(gold, digest).splitlines():
        item, target, *proof = line.split()
        if (
            item in labels
            or target
            not in {
                "consistent",
                "inconsistent",
                "review",
                "ambiguous",
                "missing",
                "inconclusive",
            }
            or not proof
        ):
            raise ValueError("重复或无效答案")
        labels[item] = (target, proof)
    arms = {}
    allowed = set(ARMS)
    if set(saved["runs"]) not in (allowed, allowed | {"external_replies"}):
        raise ValueError("对照组不完整")
    for arm, rows in saved["runs"].items():
        if (
            not labels
            or len(rows) != len(labels)
            or {r["item"] for r in rows} != labels.keys()
        ):
            raise ValueError("任务集不一致")
        group = old.summarize([old.grade(r, labels[r["item"]]) for r in rows])
        group["state_correct"] = sum(r["state"] == r["expected"] for r in group["rows"])
        group["fallback_count"] = sum(len(r.get("fallback", [])) for r in rows)
        arms[arm] = group
    return arms


def evaluate() -> Row:
    result = {}
    for name, path, digest, source in (
        ("development", old.ROOT / "expected.txt", old.GOLD, old.SOURCES),
        ("external", ARCHIVE / "expected-received.txt", GOLD, SOURCE),
    ):
        result[name] = reveal(predict(corpus(name), source), path, digest)
    return dict(
        sets=result, model=None, sources=[old.SOURCES, SOURCE], gold=[old.GOLD, GOLD]
    )


def save(path: Path, data: Any) -> str:
    raw = json.dumps(data, ensure_ascii=False, indent=2).encode()
    with path.open("xb") as f:
        f.write(raw)
    return sha256(raw).hexdigest()


def build(out: Path) -> Row:
    out.mkdir(parents=True, exist_ok=False)
    report = evaluate()
    save(out / "result.json", report)
    return report


def parse_replies(path: Path) -> dict[str, Row]:
    raw = json.loads(path.read_bytes(), object_pairs_hook=_unique)
    if not isinstance(raw, list) or any(
        not isinstance(r, dict)
        or not isinstance(r.get("request_id"), str)
        or len(json.dumps(r, ensure_ascii=False).encode()) > 1024
        for r in raw
    ):
        raise ValueError("提议格式错误")
    replies = {r["request_id"]: r for r in raw}
    if len(replies) != len(raw):
        raise ValueError("重复提议")
    return replies


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--blind-input", type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--replies", type=Path)
    cli.add_argument("--predictions", type=Path)
    cli.add_argument("--lock")
    cli.add_argument("--gold", type=Path)
    cli.add_argument("--gold-sha256")
    args = cli.parse_args()
    scoring = (args.predictions, args.lock, args.gold, args.gold_sha256)
    if any(scoring):
        if not all(scoring) or not args.sha256 or args.blind_input or args.replies:
            cli.error("揭盲参数不完整")
        saved = json.loads(old.checked(args.predictions, args.lock))
        if saved["source"] != args.sha256:
            cli.error("输入版本不一致")
        sets = {"blind": reveal(saved, args.gold, args.gold_sha256)}
        args.out.mkdir(parents=True, exist_ok=False)
        save(
            args.out / "result.json",
            dict(
                sets=sets,
                model=None,
                source=args.sha256,
                gold=args.gold_sha256,
                lock=args.lock,
            ),
        )
    elif args.blind_input and args.sha256:
        inputs = old.cases(args.blind_input, args.sha256)
        replies = parse_replies(args.replies) if args.replies else None
        saved = predict(inputs, args.sha256, replies)
        args.out.mkdir(parents=True, exist_ok=False)
        save(args.out / "requests.json", saved["requests"])
        if replies is not None:
            saved["replies"] = replies
        print("Prediction SHA-256", save(args.out / "predictions.json", saved))
        return
    elif args.blind_input or args.sha256 or args.replies:
        cli.error("盲测材料和摘要必须同时提供")
    else:
        sets = build(args.out)["sets"]
    for name, groups in sets.items():
        for arm, g in groups.items():
            print(
                name,
                arm,
                {
                    k: g[k]
                    for k in (
                        "passed",
                        "state_correct",
                        "automatic",
                        "auto_correct",
                        "unsafe",
                        "fallback_count",
                    )
                },
            )
    if any(g["unsafe"] for groups in sets.values() for g in groups.values()):
        raise SystemExit("出现错误放行，已保存结果")


if __name__ == "__main__":
    main()
