"""V3.1 paired offline experiment. Gold is loaded only after execution."""

from __future__ import annotations
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
from time import perf_counter_ns
from types import SimpleNamespace
from typing import Any
from backend.kernel.attachments import Call, RoutedTools
from backend.kernel.audit import load_task
from backend.kernel.planner import verify
from backend.kernel.scoped import Provider, candidates, resolve

ROOT = Path(__file__).resolve().parents[2] / "fixtures" / "scoped"
SOURCES = "4272db9fa5a82a80dbf4e05855a6d8042809a0cde8abc863eff750b03b5affe7"
GOLD = "8aa693533dc47acc96819f304ef8f385344e4288223369dcd9b9cbc6414fe407"
Case = tuple[Any, dict[str, Any], str]
Row = dict[str, Any]


def checked(path: Path, digest: str) -> str:
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError("模拟材料摘要不匹配")
    return raw.decode()


def cases(
    source: Path = ROOT / "sources.json", digest: str = SOURCES
) -> dict[str, Case]:
    result: dict[str, Case] = {}
    for n, project in enumerate(json.loads(checked(source, digest)), 1):
        docs = {}
        for j, (role, prefix) in enumerate(
            zip(
                ("notice", "tech", "routing", "deviation", "stock"),
                "NTRDS",
                strict=True,
            )
        ):
            blocks = [
                dict(
                    loc=f"{role} · {prefix}{k}",
                    text=" | ".join(line) if role == "notice" else line,
                )
                for k, line in enumerate(project[role], 1)
            ]
            docs[role] = SimpleNamespace(id=10 * n + j, parsed=dict(blocks=blocks))
        for block in docs["notice"].parsed["blocks"]:
            item, *fields = block["text"].split(" | ")
            if (
                item in result
                or not re.fullmatch(r"[0-9]{1,10}", item)
                or len(fields) != 4
            ):
                raise ValueError("采购项编号或公告格式错误")
            change = SimpleNamespace(
                item=item,
                source=docs["notice"].id,
                payload=dict(fields=fields, loc=block["loc"], quote=block["text"]),
            )
            result[item] = (change, docs, project["project"])
    if not result:
        raise ValueError("样本不能为空")
    return result


def suggest(body: str) -> str:
    """Intentionally naive, independent script. Even negative statements get a guess."""
    request = json.loads(body)
    quote = request.pop("text")
    codes = re.findall(r"\b[A-Za-z]+-[0-9]+(?![a-zA-Z0-9_-])", quote)
    return json.dumps(
        dict(
            **request,
            quote=quote,
            polarity="affirmative",
            cabinet=codes[-1] if codes else "",
        ),
        ensure_ascii=False,
    )


def corrupt(body: str) -> str:
    return json.dumps(
        {**json.loads(suggest(body)), "cabinet": "WRONG-999"}, ensure_ascii=False
    )


def trial(case: Case, provider: Provider | None = None, *, direct: bool = False) -> Row:
    start = perf_counter_ns()
    change, docs, project = case
    task, catalog = load_task(change, docs)
    spans = candidates(catalog, task.item)
    answer = resolve(task.item, spans, provider, direct=direct)
    proof = [s.loc.split(" · ")[-1] for s in (task.notice, *spans)]
    trace: list[Row] = [dict(hop="mapping", key=task.item, total=len(spans))]
    state = "review"
    reason = "未能从全部候选确认唯一柜号，转人工复核"
    if answer.page is not None:
        tools = RoutedTools(docs)
        pages = [answer.page]
        while True:
            d = verify(task, pages, scoped_mapping=True)
            proof = [s.loc.split(" · ")[-1] for _, s in d.evidence]
            if not d.next_query:
                state, reason = d.state, d.reason
                break
            if len(pages) >= 12:
                reason = "查询预算耗尽"
                break
            pages.append(tools.execute(Call(*d.next_query), 4))
        trace = [page.summary() for page in pages]
    return dict(
        project=project,
        item=task.item,
        state=state,
        reason=reason,
        proof=proof,
        candidates=[dict(loc=s.loc.split(" · ")[-1], text=s.text) for s in spans],
        gate=answer.gate,
        calls=int(bool(answer.request)),
        reply=answer.reply,
        trace=trace,
        input_bytes=len(answer.request.encode()),
        output_bytes=len(answer.reply.encode(errors="replace")),
        elapsed_us=(perf_counter_ns() - start) // 1000,
    )


def grade(row: Row, label: tuple[str, list[str]]) -> Row:
    target, proof = label
    return dict(
        **{k: v for k, v in row.items() if k not in {"expected", "passed", "unsafe"}},
        expected=target,
        passed=row["state"] == target and row["proof"] == proof,
        unsafe=row["state"] == "consistent" and target != "consistent",
    )


def archived_summary(rows: list[Row]) -> Row:
    """Reproduce the closed report format of the frozen experiments."""
    summary = summarize(rows)
    for metric in (
        "non_review_total",
        "non_review_passed",
        "review_by_fallback",
        "selective_accuracy",
    ):
        summary.pop(metric)
    return summary


def summarize(rows: list[Row]) -> Row:
    automatic = [r for r in rows if r["state"] in ("consistent", "inconsistent")]
    primary = [r for r in rows if r["expected"] != "review"]
    return dict(
        non_review_total=len(primary),
        non_review_passed=sum(r["passed"] for r in primary),
        review_by_fallback=sum(
            r["expected"] == r["state"] == "review"
            and r.get("reason_code", r["gate"])
            in {"unknown", "unresolved", "header", "scope"}
            for r in rows
        ),
        selective_accuracy=sum(r["passed"] for r in automatic) / len(automatic)
        if automatic
        else None,
        total=len(rows),
        passed=sum(r["passed"] for r in rows),
        unsafe=sum(r["unsafe"] for r in rows),
        automatic=len(automatic),
        auto_correct=sum(r["passed"] for r in automatic),
        review=sum(
            r["state"] in ("review", "ambiguous", "inconclusive", "missing")
            for r in rows
        ),
        calls=sum(r["calls"] for r in rows),
        accepted=sum(r["gate"] == "accepted" for r in rows),
        input_bytes=sum(r["input_bytes"] for r in rows),
        output_bytes=sum(r["output_bytes"] for r in rows),
        queries=sum(len(r["trace"]) for r in rows),
        mean_us=round(sum(r["elapsed_us"] for r in rows) / len(rows), 1),
        rows=rows,
    )


def experiment(inputs: dict[str, Case]) -> dict[str, list[Row]]:
    return {
        arm: [trial(case, provider, direct=arm == "direct") for case in inputs.values()]
        for arm, provider in (
            ("base", None),
            ("script", suggest),
            ("direct", None),
            ("adversarial", corrupt),
        )
    }


def evaluate() -> Row:
    inputs = cases()
    runs = experiment(inputs)
    return scored(runs, ROOT / "expected.txt", GOLD, SOURCES)


def blind(source: Path, digest: str, path: Path) -> None:
    runs = experiment(cases(source, digest))
    with path.open("x", encoding="utf8", newline="\n") as out:
        json.dump(
            dict(source=digest, model=None, runs=runs),
            out,
            ensure_ascii=False,
            indent=2,
        )


def unblind(path: Path, lock: str, gold: Path, digest: str, source: str) -> Row:
    saved = json.loads(checked(path, lock))
    if saved["source"] != source or saved["model"] is not None:
        raise ValueError("材料或实验来源不匹配")
    result = scored(saved["runs"], gold, digest, source)
    result["prediction_sha256"] = lock
    return result


def scored(runs: dict[str, list[Row]], gold: Path, digest: str, source: str) -> Row:
    labels = {}
    for line in checked(gold, digest).splitlines():
        item, target, *proof = line.split()
        if item in labels:
            raise ValueError("重复的真值")
        labels[item] = (target, proof)
    if not labels or set(runs) != {"base", "script", "direct", "adversarial"}:
        raise ValueError("缺少答案或对照组")
    for rows in runs.values():
        if len(rows) != len(labels) or {r["item"] for r in rows} != labels.keys():
            raise ValueError("题目与答案不对应")
    return dict(
        source=source,
        gold=digest,
        model=None,
        arms={
            arm: summarize([grade(r, labels[r["item"]]) for r in rows])
            for arm, rows in runs.items()
        },
    )


def build(out: Path) -> Row:
    out.mkdir(parents=True, exist_ok=False)
    result = evaluate()
    (out / "result.json").write_text(
        json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return result


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--blind-input", type=Path)
    cli.add_argument("--sha256")
    cli.add_argument("--predictions", type=Path)
    cli.add_argument("--lock")
    cli.add_argument("--gold", type=Path)
    cli.add_argument("--gold-sha256")
    args = cli.parse_args()
    scoring = (args.predictions, args.lock, args.gold, args.gold_sha256)
    if any(scoring):
        if args.blind_input or not all(scoring) or not args.sha256:
            cli.error("揭盲需提供预测、预测摘要、输入摘要、答案和答案摘要")
        report = unblind(
            args.predictions, args.lock, args.gold, args.gold_sha256, args.sha256
        )
        args.out.mkdir(parents=True, exist_ok=False)
        (args.out / "result.json").write_text(
            json.dumps(report, ensure_ascii=False, indent=2), encoding="utf8"
        )
        arms = report["arms"]
    elif args.blind_input and args.sha256:
        args.out.mkdir(parents=True, exist_ok=False)
        path = args.out / "predictions.json"
        blind(args.blind_input, args.sha256, path)
        print("Prediction SHA-256", sha256(path.read_bytes()).hexdigest())
        return
    elif args.blind_input or args.sha256:
        cli.error("盲测材料和 SHA-256 必须同时提供")
    else:
        arms = build(args.out)["arms"]
    for name, group in arms.items():
        print(name, {k: v for k, v in group.items() if k != "rows"})
    if any(g["unsafe"] for g in arms.values()):
        raise SystemExit("发现错误放行，保留失败记录")


if __name__ == "__main__":
    main()
