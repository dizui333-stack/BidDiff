"""Offline, paired V3.3 experiment. Never send text to a service."""

from __future__ import annotations
import argparse
from dataclasses import asdict
from hashlib import sha256
import json
from pathlib import Path
import re
from typing import Any
from . import scoped, relations as v32
from ..kernel.audit import load_task
from ..kernel.proposals import MAX_BYTES, certify
from ..kernel.relations import read, resolve, probe, CODE

Row = dict[str, Any]
Case = scoped.Case
REPLIES = v32.ARCHIVE.parent / "gemini-v32-01" / "replies.json"
REPLY_SHA = "e404faff01843c3b1308d917ab7cbdf08174e87fc6678a83b353dfc78d09476f"


def pending(case: Case) -> Row | None:
    change, docs, _ = case
    task, catalog = load_task(change, docs)
    ev = read(catalog, task.item)
    if (
        len(ev) != 1
        or ev[0].header
        or "|" in ev[0].span.text
        or "｜" in ev[0].span.text
    ):
        return None
    if resolve(task.item, ev).state != "review":
        return None
    req = probe(task.item, ev)
    return (
        req if len(json.dumps(req, ensure_ascii=False).encode()) <= MAX_BYTES else None
    )


def prepare(inputs: dict[str, Case]) -> list[Row]:
    return [q for c in inputs.values() if (q := pending(c)) is not None]


def scanner(q: Row) -> Row:
    # Strong control: identify all explicit cabinet tokens without interpreting them.
    codes = re.findall(
        rf"(?:柜号|柜位)[ \t]*({CODE})(?![a-zA-Z0-9_-])", q["evidence"][0]["text"]
    )
    return dict(
        request_id=q["request_id"],
        row=0 if len(codes) == 1 else -1,
        cabinet=codes[0] if len(codes) == 1 else "",
    )


def inspect(case: Case, reply: Row) -> Row:
    change, docs, _ = case
    task, catalog = load_task(change, docs)
    ev = read(catalog, task.item)
    if pending(case) is None:
        raise ValueError("此项不适用单段提议")
    check = certify(task.item, ev, reply)
    row = v32.run(case, claim=check.claim)
    row.update(
        gate=check.code,
        accepted=bool(check.claim),
        check=asdict(check),
        proposal=reply,
        calls=1,
        input_bytes=len(json.dumps(probe(task.item, ev), ensure_ascii=False).encode()),
        output_bytes=len(json.dumps(reply, ensure_ascii=False).encode()),
    )
    if check.claim:
        row["relation"] = check.reason
    return row


def predict(
    inputs: dict[str, Case], source: str, replies: dict[str, Row] | None = None
) -> Row:
    qs = prepare(inputs)
    if replies is not None and set(replies) != {q["request_id"] for q in qs}:
        raise ValueError("请求与答复必须一一对应")
    requests = {q["item"]: q for q in qs}
    arms = ["legacy", "scanner", "wrong"]
    if replies is not None:
        arms.append("replay")
    runs: dict[str, list[Row]] = {name: [] for name in arms}
    for item, case in inputs.items():
        base = v32.run(case)
        runs["legacy"].append(base)
        q = requests.get(item)
        for name in arms[1:]:
            if q is None:
                runs[name].append(base)
                continue
            if name == "replay" and replies is not None:
                reply = replies[q["request_id"]]
            elif name == "wrong":
                reply = dict(request_id=q["request_id"], row=0, cabinet="FORGED-99999")
            else:
                reply = scanner(q)
            runs[name].append(inspect(case, reply))
    return dict(source=source, runs=runs, requests=qs, model=None)


def score(raw: Row, gold: Path, digest: str) -> Row:
    labels = {}
    for line in scoped.checked(gold, digest).splitlines():
        item, state, *proof = line.split()
        if (
            not proof
            or item in labels
            or state
            not in {
                "consistent",
                "inconsistent",
                "review",
                "ambiguous",
                "missing",
                "inconclusive",
            }
        ):
            raise ValueError("答案无效")
        labels[item] = (state, proof)
    if not labels or set(raw["runs"]) not in (
        {"legacy", "scanner", "wrong"},
        {"legacy", "scanner", "wrong", "replay"},
    ):
        raise ValueError("对照组或答案不完整")
    arms = {}
    for name, rows in raw["runs"].items():
        if {r["item"] for r in rows} != labels.keys() or len(rows) != len(labels):
            raise ValueError("任务与答案不配对")
        result = scoped.summarize([scoped.grade(r, labels[r["item"]]) for r in rows])
        result["state_correct"] = sum(
            r["state"] == r["expected"] for r in result["rows"]
        )
        result["abstained"] = sum(r["gate"] == "abstain" for r in rows)
        arms[name] = result
    return dict(source=raw["source"], gold=digest, arms=arms, model=None)


def evaluate() -> Row:
    inputs = v32.corpus("external")
    scoped.checked(REPLIES, REPLY_SHA)
    archived = v32.parse_replies(REPLIES)
    qs = prepare(inputs)
    subset = {q["request_id"]: archived[q["request_id"]] for q in qs}
    raw = predict(inputs, v32.SOURCE, subset)
    result = score(raw, v32.ARCHIVE / "expected-received.txt", v32.GOLD)
    result.update(reply_sha256=REPLY_SHA, archive_size=len(archived), used=len(subset))
    return result


def simulate(item: str, cabinet: str) -> Row:
    case = v32.corpus("external").get(item)
    if case is None or (q := pending(case)) is None:
        raise ValueError("请从待核验任务中选择")
    return inspect(
        case,
        dict(request_id=q["request_id"], row=0 if cabinet else -1, cabinet=cabinet),
    )


def build(out: Path) -> Row:
    out.mkdir(parents=True, exist_ok=False)
    report = evaluate()
    v32.save(out / "result.json", report)
    return report


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--blind-input", type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--replies", type=Path)
    cli.add_argument("--predictions", type=Path)
    cli.add_argument("--lock")
    cli.add_argument("--gold", type=Path)
    cli.add_argument("--gold-sha256")
    a = cli.parse_args()
    scoring = (a.predictions, a.lock, a.gold, a.gold_sha256)
    if any(scoring):
        if a.blind_input or a.replies or not all(scoring) or not a.sha256:
            cli.error("揭盲需要输入摘要、预测及其摘要、答案及其摘要")
        raw = json.loads(scoped.checked(a.predictions, a.lock))
        if raw["source"] != a.sha256:
            raise ValueError("输入摘要不一致")
        result = score(raw, a.gold, a.gold_sha256)
        result["lock"] = a.lock
        a.out.mkdir(parents=True, exist_ok=False)
        v32.save(a.out / "result.json", result)
    elif a.blind_input and a.sha256:
        inputs = scoped.cases(a.blind_input, a.sha256)
        replies = v32.parse_replies(a.replies) if a.replies else None
        raw = predict(inputs, a.sha256, replies)
        if a.replies:
            raw["reply_sha256"] = sha256(a.replies.read_bytes()).hexdigest()
        a.out.mkdir(parents=True, exist_ok=False)
        v32.save(a.out / "requests.json", raw["requests"])
        print("Prediction SHA-256", v32.save(a.out / "predictions.json", raw))
        return
    elif a.blind_input or a.sha256 or a.replies:
        cli.error("请同时提供盲测输入和摘要")
    else:
        result = build(a.out)
    for arm, group in result["arms"].items():
        print(
            arm,
            {
                k: group[k]
                for k in (
                    "passed",
                    "automatic",
                    "auto_correct",
                    "unsafe",
                    "calls",
                    "accepted",
                    "abstained",
                )
            },
        )
    if any(g["unsafe"] for g in result["arms"].values()):
        raise SystemExit("检测到误放行，保留输出")


if __name__ == "__main__":
    main()
