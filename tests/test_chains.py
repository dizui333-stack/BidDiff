"""Paired tests for the offline V3.5 revision verifier."""

from dataclasses import replace
from itertools import permutations
import json

import pytest
from backend.eval import positions, scoped
from backend.kernel.audit import Catalog, Span, load_task
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.columns import read_columns
from backend.kernel.planner import verify

HEADER = "记录号 | 适用柜位 | 采购项编号 | 温区等级 | 审核说明"
BASE = "R-204 | CC-501 | 461927 | -25℃深冷 | 已登记"
FIRST = "【第1号变更令】撤销采购项 461927 初始登记的 CC-501 柜位，变更为 CC-504 柜位。"
FINAL = "【第2号最终变更令】鉴于第1号变更令指定的 CC-504 柜位冷媒管路空间冲突，现撤销采购项 461927 的 CC-504 柜位，最终改由 CC-509 柜位承接并立即生效。"
PRIOR = "前期工艺备忘录曾记载采购项 356490 暂分配至 CC-901 柜位。"
EMBEDDED = (
    "R-208 | CC-904 | 356490 | -25℃深冷 | 正式撤销原 CC-901 安排并变更为 CC-904 生效"
)
PLAN = Plan(Policy(chain=True))


def records(*lines, item="461927"):
    return read_columns(
        Catalog(
            tuple(
                Span(9, "tech", f"tech · T{i + 1}", line, i)
                for i, line in enumerate(lines)
            )
        ),
        item,
    )


def check(*lines, item="461927"):
    return assess(item, records(*lines, item=item), PLAN)


@pytest.mark.parametrize(
    "groups", list(permutations(((HEADER, BASE), (FIRST,), (FINAL,))))
)
def test_order_and_action_spans(groups):
    ev = records(*(s for group in groups for s in group))
    a = assess("461927", ev, PLAN)
    assert a.mapping.key == "CC-509" and [s.text for s in a.mapping.sources] == [FINAL]
    assert [ev[i].span.text for i in a.chain.path] == [BASE, FIRST, FINAL]
    for i in a.chain.path[1:]:
        step = a.chain.steps[i]
        marks = {k: ev[i].span.text[slice(*v)] for k, v in step.marks.items()}
        assert marks["old"] == step.old and marks["target"] == step.target
        assert marks["revoke"] == "撤销" and marks["action"] in ("变更为", "改由")
    assert a.chain.steps[a.chain.path[-1]].marks["old"][0] == FINAL.rindex("CC-504")


@pytest.mark.parametrize(
    "lines",
    [
        (HEADER, BASE),
        (FIRST, FINAL),
        (HEADER, BASE, FINAL),
        (HEADER, BASE, FIRST),
        (HEADER, BASE, BASE, FIRST, FINAL),
        (HEADER, BASE, FIRST, FIRST, FINAL),
        (HEADER, BASE, FIRST, FIRST.replace("504", "503"), FINAL),
        (HEADER, BASE, FIRST, FINAL.replace("CC-509", "CC-501")),
        (HEADER, BASE, FIRST, FINAL.replace("CC-509", "cc-504")),
        (HEADER, BASE, FIRST, FINAL.replace("CC-504", "CC-5040")),
        (HEADER, BASE, FIRST, FINAL.replace("CC-504", "CC-510", 1)),
        (HEADER, BASE, FIRST, FINAL.replace("第1号", "第3号")),
        (HEADER, BASE, FIRST, FINAL.replace("第2号", "第4号")),
        (HEADER, BASE, FIRST, FINAL.replace("冷媒管路", "待审批的冷媒管路")),
        (HEADER, BASE, FIRST, FINAL.replace("冷媒管路", "假设冷媒管路")),
        (HEADER, BASE, FIRST, FINAL.replace("立即生效", "待批生效")),
        (HEADER, BASE, FIRST, FINAL.replace("现撤销", "拟撤销")),
        (HEADER, BASE, FIRST, FINAL.replace("最终改由", "若获准改由")),
        (HEADER, BASE, FIRST, FINAL + "本通知作废。"),
        (HEADER, BASE.replace("已登记", "未获批准"), FIRST, FINAL),
        (HEADER, BASE.replace("CC-501", "CC-500"), FIRST, FINAL),
        (HEADER, BASE, FIRST.replace("461927", "4619270"), FINAL),
        (
            HEADER,
            BASE,
            FIRST,
            FINAL,
            "撤销采购项 461927 原柜位 X-2，改由柜位 X-3 供货。",
        ),
        (HEADER, BASE, FIRST, FINAL, "撤销采购项 461927 原柜位 CC-509，替代柜位待定。"),
    ],
)
def test_incomplete_or_contradictory(lines):
    ev = records(*lines)
    a = assess("461927", ev, PLAN)
    assert a.mapping.state == "review" and not a.mapping.key
    assert a.mapping.sources == tuple(e.span for e in ev)


def test_table_change_is_one_edge():
    for lines in [(PRIOR, HEADER, EMBEDDED), (HEADER, EMBEDDED, PRIOR)]:
        ev = records(*lines, item="356490")
        a = assess("356490", ev, PLAN)
        assert a.mapping.key == "CC-904"
        edge = a.chain.steps[a.chain.path[-1]]
        assert (edge.old, edge.target) == ("CC-901", "CC-904")
        assert EMBEDDED[slice(*edge.marks["action"])] == "变更为"
        assert EMBEDDED[slice(*edge.marks["target"])] == "CC-904"
        assert edge.marks["target"][0] == EMBEDDED.rindex("CC-904")
        assert len(edge.columns) == 5
    for row in (
        EMBEDDED.replace("904", "905", 1),
        EMBEDDED.replace("901", "902"),
        EMBEDDED.replace("正式撤销", "拟撤销"),
        EMBEDDED.replace("生效", "待确认"),
        EMBEDDED.replace("-25℃深冷", "待审"),
        EMBEDDED + "，后撤销",
    ):
        assert not check(PRIOR, HEADER, row, item="356490").mapping.key
    assert not check(HEADER, EMBEDDED, item="356490").mapping.key
    assert not check(
        PRIOR, HEADER + "|核准状态", EMBEDDED + "|待审批", item="356490"
    ).mapping.key
    assert not check(
        PRIOR, HEADER + "|登记班组", EMBEDDED + "|暂缓班", item="356490"
    ).mapping.key


def test_mixed_cabinet_labels_and_exact_proof():
    old = "采购项 0072 由柜位 K_5 供货。"
    move = "现撤销采购项 0072 原柜位 K_5，改由 Z-9 柜位立即生效。"
    result = check(move, old, item="0072")
    assert result.mapping.key == "Z-9"
    assert result.chain.path == (1, 0)
    marks = result.chain.steps[0].marks
    assert move[slice(*marks["old"])] == "K_5"
    for bad in ("原柜位 K_50", "原柜位 k_5", "原柜位 K_5 或柜位 K_3"):
        assert not check(old, move.replace("原柜位 K_5", bad), item="0072").mapping.key


def test_arbitrary_ids_and_longer_chain():
    def move(old, new):
        return f"现撤销采购项 0072 原柜位 {old}，改由柜位 {new} 供货。"

    rows = [
        "采购项|柜位号|状态",
        "0072|Z_1|已登记",
        move("Z_3", "Z_4"),
        move("Z_1", "Z_2"),
        move("Z_2", "Z_3"),
    ]
    assert check(*rows, item="0072").mapping.key == "Z_4"
    for extra in [
        move("Z_3", "Z_5"),
        move("Z_4", "Z_1"),
        move("Z_5", "Z_4"),
        move("Z_4", "Z_4"),
    ]:
        assert not check(*rows, extra, item="0072").mapping.key


@pytest.mark.parametrize(
    "first,final",
    [
        ("【变更纪要一】", "【变更纪要二】"),
        ("第一阶段调整纪要：", "第二阶段调整纪要："),
    ],
)
def test_check_declared_stages_against_path(first, final):
    one = first + "撤销采购项 461927 原台账中的 CC-501 柜位，调整至 CC-504 柜位。"
    two = (
        final
        + "撤销采购项 461927 原调整后的 CC-504 柜位，最终确定采用 CC-509 柜位并正式生效。"
    )
    assert check(two, HEADER, BASE, one).mapping.key == "CC-509"
    assert not check(one, HEADER, BASE, two.replace("二", "三")).mapping.key
    assert not check(HEADER, BASE.replace("501", "504"), two).mapping.key
    assert not check(HEADER, BASE, one, two.replace("原调整后", "初始登记")).mapping.key


def test_every_query_requires_complete_chain():
    case = scoped.cases(positions.ROOT / "sources.json", positions.SOURCE)["461927"]
    task, catalog = load_task(*case[:2])
    ev = read_columns(catalog, task.item)
    page = assess(task.item, ev, PLAN).mapping.page(task.item)
    assert verify(task, [page], relations=ev, plan=PLAN).next_query == (
        "routing",
        "CC-509",
        0,
    )
    for bad in (ev[:2], ev[::2], ev + (ev[0],)):
        assert not verify(task, [page], relations=bad, plan=PLAN).next_query
    for badplan in (Plan(replace(PLAN.policy, changes=False)), Plan(PLAN.policy, "{}")):
        assert not verify(task, [page], relations=ev, plan=badplan).next_query
    forged = replace(ev[-1], header=replace(ev[-1].header, doc=99))
    assert not verify(task, [page], relations=(*ev[:-1], forged), plan=PLAN).next_query
    changed = replace(
        ev[1], span=replace(ev[1].span, text=FIRST.replace("CC-504", "CC-505"))
    )
    assert not verify(
        task, [page], relations=(ev[0], changed, ev[-1]), plan=PLAN
    ).next_query


def test_seen_revisions_only_and_no_query_after_withdrawal():
    raw = positions.predict(
        scoped.cases(positions.ROOT / "sources.json", positions.SOURCE)
    )
    assert '"expected"' not in json.dumps(raw)
    result = positions.grade(raw, positions.ROOT / "expected.txt", positions.GOLD)
    assert set(result["chain_gains"]) == {
        "527908",
        "418736",
        "356490",
        "673104",
        "461927",
        "862390",
        "726419",
    }
    assert not result["chain_losses"]
    group = result["arms"]["chains"]
    assert (group["passed"], group["auto_correct"], group["unsafe"]) == (30, 24, 0)
    rows = {r["item"]: r for r in group["rows"]}
    assert rows["461927"]["proof"] == ["N8", "T1", "R2", "R10", "S3", "S22"]
    assert rows["356490"]["proof"] == ["N1", "T18", "S11", "S17"]
    for item in ("570846", "784150", "264851"):
        row = rows[item]
        assert row["gate"] == "withdrawn" and row["passed"] and len(row["trace"]) == 1
