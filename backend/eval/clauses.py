"""V3.4 paired offline experiments. Score only after frozen predictions exist."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from hashlib import sha256
import json
import re
from pathlib import Path

from backend.kernel.audit import load_task
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.positions import TOKEN
from backend.kernel.relations import CODE, read
from backend.kernel.scoped import _unique
from . import proposals as prev, relations, scoped
from .relations import Row
from .scoped import Case

ROOT = scoped.ROOT.parents[1] / "fixtures" / "gemini-v33-01"
SOURCE = "59862ac3dcb79022385cb08a00e533c520f3dce5325d97d06aaa9b5c291a3489"
GOLD = "7e60022a0e4cfd8b666bac3f2a2abfc3fbb2d01301a05510c6bd99c16333bf04"
REPLY = "dac123465612854fb5df7c68d406dad7c3b4ee6ac4a87ce80be52847397774a0"
ABLATIONS = dict(
    no_scope=Policy(scope=False),
    no_headers=Policy(headers=False),
    no_changes=Policy(changes=False),
    no_conflicts=Policy(conflicts=False),
)
BASE = ("v33", "scanner", "enumerate", "wrong")


def corpus() -> dict[str, Case]:
    return scoped.cases(ROOT / "sources.json", SOURCE)


def decode_replies(data: bytes) -> dict[str, Row]:
    rows = json.loads(data, object_pairs_hook=_unique)
    if not isinstance(rows, list) or any(
        not isinstance(r, dict) or not isinstance(r.get("request_id"), str)
        for r in rows
    ):
        raise ValueError("提议必须为带请求编号的对象数组")
    replies = {r["request_id"]: r for r in rows}
    if len(replies) != len(rows):
        raise ValueError("重复提议")
    return replies


def archive() -> dict[str, Row]:
    return decode_replies(scoped.checked(ROOT / "replies.json", REPLY).encode())


def validate_replies(questions: list[Row], replies: dict[str, Row]) -> None:
    if not questions or set(replies) != {q["request_id"] for q in questions}:
        raise ValueError("请求与答复必须逐条对应，空批次不启用回放")
    for key, r in replies.items():
        if (
            not isinstance(r, dict)
            or set(r) != {"request_id", "row", "cabinet"}
            or r["request_id"] != key
            or type(r["row"]) is not int
            or not isinstance(r["cabinet"], str)
            or not (
                (r["row"] == -1 and r["cabinet"] == "")
                or (r["row"] == 0 and re.fullmatch(CODE, r["cabinet"]))
            )
        ):
            raise ValueError("答复只允许当前请求的单行柜号或明确弃答")


def proposal(q: Row, cabinet: str) -> Row:
    return dict(request_id=q["request_id"], row=0 if cabinet else -1, cabinet=cabinet)


def trial(case: Case, reply: Row | None, policy: Policy = Policy()) -> Row:
    task, catalog = load_task(*case[:2])
    ev = read(catalog, task.item)
    plan = Plan(
        policy, json.dumps(reply, ensure_ascii=False) if reply is not None else None
    )
    check = assess(task.item, ev, plan)
    row = relations.run(case, plan=plan)
    row.update(
        gate=check.code,
        marks=[asdict(m) for m in check.marks],
        accepted=check.code == "accepted",
        proposal=reply,
    )
    if reply is not None:
        q = prev.pending(case)
        if not q:
            raise ValueError("只有待核验的独立单段可接收柜号")
        row.update(
            calls=1,
            input_bytes=len(json.dumps(q, ensure_ascii=False).encode()),
            output_bytes=len((plan.reply or "").encode()),
        )
    return row


def enumerate_cabinets(case: Case, q: Row) -> Row:
    # Strong deterministic control. Same verifier, no access to gold or stock
    # during selection. Never choose by the success of downstream queries.
    task, catalog = load_task(*case[:2])
    ev = read(catalog, task.item)
    codes = sorted(
        {code for pair in TOKEN.findall(q["evidence"][0]["text"]) for code in pair if code}
    )
    candidates = codes if len(codes) <= 4 else []
    accepted = [
        c
        for c in candidates
        if assess(task.item, ev, Plan(Policy(), json.dumps(proposal(q, c)))).code
        == "accepted"
    ]
    row = trial(case, proposal(q, accepted[0] if len(accepted) == 1 else ""))
    row["attempts"] = len(candidates)
    row["candidates"] = candidates
    if len(accepted) != 1:
        row["relation"] = (
            "柜号超过四个，停止枚举"
            if len(codes) > 4
            else "枚举后没有唯一通过核验的柜号"
        )
    return row


def predict(
    inputs: dict[str, Case], source: str, replies: dict[str, Row] | None = None
) -> Row:
    questions = prev.prepare(inputs)
    if replies is not None:
        validate_replies(questions, replies)
    pending = {q["item"]: q for q in questions}
    arms = [*BASE, *ABLATIONS]
    if replies is not None:
        arms.append("replay")
    runs: dict[str, list[Row]] = {a: [] for a in arms}
    for item, case in inputs.items():
        q = pending.get(item)
        simple = prev.scanner(q) if q else None
        candidate = replies[q["request_id"]] if q and replies is not None else simple
        old = (
            prev.inspect(case, candidate)
            if candidate is not None
            else relations.run(case)
        )
        runs["v33"].append(old)
        standard = trial(case, simple)
        runs["scanner"].append(standard)
        runs["enumerate"].append(enumerate_cabinets(case, q) if q else standard)
        runs["wrong"].append(
            trial(
                case,
                proposal(
                    q,
                    "FORGED-99999"
                    if "FORGED-99999" not in q["evidence"][0]["text"]
                    else "INVALID-99998",
                ),
            )
            if q
            else standard
        )
        if replies is not None:
            runs["replay"].append(trial(case, candidate) if q else standard)
        for name, policy in ABLATIONS.items():
            runs[name].append(trial(case, candidate, policy))
    return dict(
        source=source,
        requests=questions,
        runs=runs,
        model=None,
        ablation_provider="replay" if replies is not None else "scanner",
    )


def score(raw: Row, gold: Path, digest: str) -> Row:
    labels = {}
    for line in scoped.checked(gold, digest).splitlines():
        item, state, *proof = line.split()
        if (
            item in labels
            or not proof
            or state
            not in (
                "consistent",
                "inconsistent",
                "review",
                "ambiguous",
                "missing",
                "inconclusive",
            )
        ):
            raise ValueError("答案重复或格式无效")
        labels[item] = (state, proof)
    expected = {*BASE, *ABLATIONS}
    if not labels or set(raw["runs"]) not in (expected, expected | {"replay"}):
        raise ValueError("对照组不完整")
    arms = {}
    for arm, rows in raw["runs"].items():
        if len(rows) != len(labels) or {r["item"] for r in rows} != set(labels):
            raise ValueError("任务不配对")
        graded = [scoped.grade(r, labels[r["item"]]) for r in rows]
        summary = scoped.archived_summary(graded)
        summary.update(
            conflicts=sum(r["state"] == "ambiguous" and r["passed"] for r in graded),
            attempts=sum(r.get("attempts", 0) for r in graded),
            manual=sum(r["state"] == "review" for r in graded),
            proposed=sum(
                bool((r.get("proposal") or {}).get("cabinet")) for r in graded
            ),
        )
        arms[arm] = summary
    return dict(
        source=raw["source"],
        gold=digest,
        arms=arms,
        model=None,
        ablation_provider=raw["ablation_provider"],
        requests=len(raw["requests"]),
        reply_sha256=raw.get("reply_sha256"),
    )


def evaluate() -> Row:
    raw = predict(corpus(), SOURCE, archive())
    raw["reply_sha256"] = REPLY
    return score(raw, ROOT / "expected.txt", GOLD)


def simulate(item: str, cabinet: str) -> Row:
    case = corpus().get(item)
    if case is None or not (q := prev.pending(case)):
        raise ValueError("请选择待核验的单段任务")
    return trial(case, proposal(q, cabinet))


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--blind-input", type=Path)
    cli.add_argument("--replies", type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--predictions", type=Path)
    cli.add_argument("--lock")
    cli.add_argument("--gold", type=Path)
    cli.add_argument("--gold-sha256")
    a = cli.parse_args()
    if any((a.predictions, a.lock, a.gold, a.gold_sha256)):
        if (
            not all((a.predictions, a.lock, a.gold, a.gold_sha256, a.sha256))
            or a.blind_input
            or a.replies
        ):
            cli.error("需要封存预测、输入摘要、答案及对应摘要")
        raw = json.loads(
            scoped.checked(a.predictions, a.lock), object_pairs_hook=_unique
        )
        if raw["source"] != a.sha256:
            raise ValueError("输入摘要不一致")
        result = score(raw, a.gold, a.gold_sha256)
        result["lock"] = a.lock
        a.out.mkdir(parents=True, exist_ok=False)
    else:
        blind = bool(a.blind_input)
        if blind != bool(a.sha256) or (a.replies and not blind):
            cli.error("请同时提供输入与摘要")
        source = a.sha256 if blind else SOURCE
        inputs = scoped.cases(a.blind_input, source) if blind else corpus()
        raw_replies = a.replies.read_bytes() if a.replies else None
        replies = (
            decode_replies(raw_replies)
            if raw_replies is not None
            else (None if blind else archive())
        )
        raw = predict(inputs, source, replies)
        if replies is not None:
            raw["reply_sha256"] = (
                sha256(raw_replies).hexdigest() if raw_replies is not None else REPLY
            )
        a.out.mkdir(parents=True, exist_ok=False)
        relations.save(a.out / "requests.json", raw["requests"])
        lock = relations.save(a.out / "predictions.json", raw)
        print("Prediction SHA-256", lock)
        if blind:
            return
        result = score(raw, ROOT / "expected.txt", GOLD)
        result["lock"] = lock
    relations.save(a.out / "result.json", result)
    for name, group in result["arms"].items():
        print(
            name,
            {
                k: group[k]
                for k in (
                    "passed",
                    "automatic",
                    "auto_correct",
                    "accepted",
                    "unsafe",
                    "conflicts",
                )
            },
        )
    if any(g["unsafe"] for g in result["arms"].values()):
        raise SystemExit("存在错误放行，已保留结果")


if __name__ == "__main__":
    main()
