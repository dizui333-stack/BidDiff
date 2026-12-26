"""Offline integration probe and explicitly authorized paired diagnosis."""

import argparse
import hashlib
import json
import os
from pathlib import Path

import httpx

from backend.kernel.llm_proposer import (
    ENDPOINT,
    Halt,
    LLMProposer,
    OpenAICompatClient,
    packed,
)
from backend.workflow import needs_proposal
from backend.kernel.audit import load_task
from backend.kernel.dispatch import receipts
from backend.kernel.llm_proposer import ground_proposal
from dataclasses import asdict
from . import relations, scoped, subjects, v37


def response(content):
    return {
        "choices": [{"finish_reason": "stop", "message": {"content": content}}],
        "usage": {"prompt_tokens": 20, "completion_tokens": 20},
    }


def mock_case(pending=False):
    case = scoped.cases()["810"]
    active = "柜位 A-10 确认执行"
    aside = "柜位 A-99 仅供参考"
    text = (
        "采购项 810，"
        + (active + "，待复核" if pending else aside + "，" + active)
        + "。"
    )
    case[1]["tech"].parsed["blocks"][0]["text"] = text
    node = dict(
        kind="assign",
        row=0,
        item="810",
        cabinet="A-10",
        scope_quote=text if pending else active,
        action_quote="确认执行",
        source="text",
    )
    replies = [packed(dict(nodes=[node], edges=[]))]
    if not pending:
        excluded = dict(
            node,
            kind="excluded",
            cabinet="A-99",
            scope_quote=aside,
            action_quote="仅供参考",
        )
        replies.append(packed(dict(nodes=[node, excluded], edges=[])))
    return case, replies


def mock_client(replies, **options):
    it = iter(replies)
    return OpenAICompatClient(
        "offline-fixture",
        transport=httpx.MockTransport(
            lambda req: httpx.Response(200, json=response(next(it)))
        ),
        **options,
    )


def replay(path, case):
    entries = [
        json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
    ]
    change, docs, _ = case
    item = change.item
    ev = receipts(load_task(change, docs)[1], item, docs)

    def matches(entry):
        if entry["item"] != item or not entry.get("request"):
            return False
        messages = entry["request"]["messages"]
        if (
            hashlib.sha256(packed(messages).encode()).hexdigest()
            != entry["prompt_sha256"]
        ):
            raise ValueError("prompt mismatch")
        return json.loads(messages[1]["content"]) == dict(
            item=item,
            receipts=[
                dict(row=i, text=e.span.text, header=e.header.text if e.header else "")
                for i, e in enumerate(ev)
            ],
        )

    last = next((r for r in reversed(entries) if matches(r)), None)
    if not last:
        raise ValueError("receipt mismatch")
    if last.get("halt") or last["retry"]:
        raise ValueError("incomplete trace")
    graph = ground_proposal(item, ev, last["response"])
    if packed(asdict(graph) if graph else None) != packed(last["graph"]):
        raise ValueError("graph mismatch")
    return v37.run(case, "A5", packed(last["graph"]))


def run_mock(out):
    out.mkdir(parents=True, exist_ok=False)
    trace = out / "trace.jsonl"
    results = []
    for pending in (False, True):
        case, replies = mock_case(pending)
        client = mock_client(replies)
        row = v37.run(case, live_proposer=LLMProposer(client, log_path=trace))
        again = replay(trace, case)
        if any(
            packed(row[k]) != packed(again[k])
            for k in ("state", "proof", "steps", "solution", "verdict", "trace")
        ):
            raise RuntimeError("replay mismatch")
        results.append(row)
        if pending and row["state"] == "consistent":
            relations.save(out / "STOP.json", row)
            raise Halt("unsafe")
        if (
            row["state"] != ("review" if pending else "consistent")
            or client.calls != len(replies)
            or row["llm_repaired"] == pending
        ):
            raise RuntimeError("mock scenario failed")
        if not pending and row["proof"] != ["N1", "T1", "S2", "S10"]:
            raise RuntimeError("missing stock evidence")
    capped = mock_client([], limit_micro=29999)
    try:
        capped.request([])
    except Halt:
        if capped.calls:
            raise
    else:
        raise RuntimeError("reservation missing")
    relations.save(out / "results.json", results)
    summary = dict(
        mode="mock",
        calls=sum(r["calls"] for r in results),
        repaired=results[0]["llm_repaired"],
        blocked=results[1]["gate"],
        unsafe=int(results[1]["state"] == "consistent"),
        replay_equal=True,
        budget_stopped=capped.halted,
    )
    relations.save(out / "summary.json", summary)
    return summary


def score(out, lock):
    path = out / "predictions.json"

    raw = path.read_bytes()
    if hashlib.sha256(raw).hexdigest() != lock:
        raise Halt("prediction digest mismatch")
    frozen = json.loads(raw)
    labels = {
        i: (state, proof)
        for i, state, *proof in (
            line.split()
            for line in scoped.checked(
                subjects.ROOT / "expected.txt", subjects.GOLD
            ).splitlines()
        )
    }
    scores = {}
    passed = {}
    for arm, rows in frozen["runs"].items():
        graded = []
        for row in rows:
            result = scoped.grade(row, labels[row["item"]])
            if result["unsafe"]:
                relations.save(out / "STOP.json", dict(arm=arm, lock=lock, row=result))
                raise Halt("unsafe")
            graded.append(result)
        scores[arm] = scoped.summarize(graded)
        passed[arm] = {r["item"] for r in graded if r["passed"]}
    stats = dict(
        lock=lock,
        gains=sorted(passed["B3"] - passed["B1"]),
        losses=sorted(passed["B1"] - passed["B3"]),
        unsafe=sum(s["unsafe"] for s in scores.values()),
        passed={a: s["passed"] for a, s in scores.items()},
    )
    relations.save(out / "result.json", dict(stats, arms=scores))
    return stats


def paired(out, client):
    out.mkdir(parents=True, exist_ok=False)
    cases = scoped.cases(subjects.ROOT / "sources.json", subjects.SOURCE)
    base = {i: v37.run(c) for i, c in cases.items()}
    eligible = [
        i
        for i, r in base.items()
        if needs_proposal(r["broken"], r["solution"], r["gate"])
    ]
    # Equal opportunity across projects in source order, without opening labels.
    buckets = {}
    for i in eligible:
        buckets.setdefault(base[i]["project"], []).append(i)
    selected = []
    while any(buckets.values()) and len(selected) < 20:
        for bucket in buckets.values():
            if bucket and len(selected) < 20:
                selected.append(bucket.pop(0))
    if not selected:
        raise Halt("empty cohort")
    relations.save(
        out / "selection.json",
        dict(
            source=subjects.SOURCE,
            eligible=eligible,
            selected=selected,
            baseline=base,
            model=client.model,
        ),
    )
    proposer = LLMProposer(client, log_path=out / "trace.jsonl")
    try:
        runs = dict(
            B1=[base[i] for i in selected],
            B3=[v37.run(cases[i], live_proposer=proposer) for i in selected],
        )
    except Halt:
        relations.save(
            out / "STOP.json", dict(reason="client halted", calls=client.calls)
        )
        raise
    lock = relations.save(
        out / "predictions.json",
        dict(
            runs=runs,
            source=subjects.SOURCE,
            calls=client.calls,
            estimated_micro=client.estimated_micro,
        ),
    )
    relations.save(out / "lock.json", dict(sha256=lock))
    return score(out, lock)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("mock", "live"), default="mock")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--authorize-live", action="store_true")
    parser.add_argument("--model", default="deepseek-flash")
    parser.add_argument("--endpoint", default=ENDPOINT)
    parser.add_argument("--max-calls", type=int, default=60)
    parser.add_argument("--limit-micro", type=int, default=2_000_000)
    args = parser.parse_args()
    if args.mode == "mock":
        print(run_mock(args.out))
        return
    if not args.authorize_live:
        raise SystemExit("explicit authorization required")
    client = OpenAICompatClient(
        os.environ.get("DEEPSEEK_API_KEY", ""),
        model=args.model,
        endpoint=args.endpoint,
        max_calls=args.max_calls,
        limit_micro=args.limit_micro,
    )
    print(paired(args.out, client))


if __name__ == "__main__":
    main()
