"""Independent active-assignment conflict checks."""
from dataclasses import replace

import pytest

from backend.eval import positions, scoped
from backend.kernel.audit import Catalog, Span, load_task
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.columns import read_columns


def ev(*lines, item="852604"):
    return read_columns(
        Catalog(tuple(Span(12, "tech", f"tech · T{i + 1}", line, i) for i, line in enumerate(lines))),
        item,
    )


def check(*lines, item="852604", conflicts=True):
    return assess(item, ev(*lines, item=item), Plan(Policy(conflict=True, conflicts=conflicts)))


PAIRS = [
    (
        "852604",
        "设备采购部发布的正式执行清单明确，采购项 852604 的起始执行柜位为 GS-551，自印发日起生效。",
        "工艺自动化部同步下发的正式安装指令确认，采购项 852604 对应 GS-556 柜位并按此开展现场备料。",
    ),
    (
        "159374",
        "公用工程科下发的正式设备配置单确认：采购项 159374 启用 GS-504 柜位作为起始执行柜位，相关领料按此执行。",
        "公用工程科下发的另一份正式设备配置单确认：采购项 159374 启用 GS-501 柜位作为起始执行柜位，相关领料按此执行。",
    ),
    (
        "905318",
        "自动化仓储组正式台账确认，采购项 905318 启用 CC-401 柜位开展现场备料。",
        "制冷电气组下发的有效配线核定单指明，采购项 905318 对应 CC-406 柜位执行供货。",
    ),
]


@pytest.mark.parametrize("item,left,right", PAIRS)
def test_two_independent_active_assignments_are_conflict(item, left, right):
    result = check(left, right, item=item)
    assert result.mapping.state == "ambiguous"
    assert result.code == "conflict"
    assert result.mapping.key == ""
    assert [s.text for s in result.mapping.sources] == [left, right]
    assert len(result.conflict.assignments) == 2
    assert len({a.target for a in result.conflict.assignments}) == 2


def test_conflict_policy_can_only_report_verified_conflict():
    item, left, right = PAIRS[0]
    assert check(left, right, item=item, conflicts=False).mapping.state == "review"
    assert check(left, right.replace("GS-556", "GS-551"), item=item).mapping.state == "review"
    assert check(left, right.replace("按此开展现场备料", "待批准后开展现场备料"), item=item).mapping.state == "review"
    assert check(left, right + " 采购项 852605 暂定使用 GS-557 柜位。", item=item).mapping.state == "review"


def test_withdrawn_or_provisional_records_do_not_create_conflict():
    assert check(
        "前期调度纪要记载，采购项 852604 暂定使用 GS-551 柜位。",
        PAIRS[0][2],
    ).mapping.state == "review"
    assert check(
        "采购项 852604 原柜位 GS-551 作废，替代柜位待定。",
        PAIRS[0][2],
    ).mapping.state == "review"


def test_exact_item_and_cabinet_matching():
    for line in (
        PAIRS[0][1].replace("852604", "8526040"),
        PAIRS[0][2].replace("采购项 852604", "采购项 85260"),
    ):
        assert check(PAIRS[0][1], line, item="852604").mapping.state == "review"


@pytest.mark.parametrize("line", [
    "采购项 852604 不启用 GS-556 柜位执行供货。",
    "采购项 852604 禁止使用 GS-556 柜位执行供货。",
    "采购项 852604 启用 GS-556 柜位的申请被否决，不得执行。",
    "采购项 852604 启用 GS-556 柜位，该项安排不生效。",
    "采购项 852604 启用 GS-556 柜位或 GS-557 柜位执行供货。",
    "采购项 852604 的起始柜位为 GS-556，验收合格后方可生效。",
    "验收后确认：采购项 852604 启用 GS-556 柜位执行供货。",
    "采购项 852604 对应 GS-556 柜位。其他设备按原方案执行。",
    "采购项 852604 的起始柜位为 " + "A" * 65 + "，即日生效。",
])
def test_uncertain_or_negated_action_cannot_form_a_conflict(line):
    assert check(PAIRS[0][1], line).mapping.state == "review"


def test_extra_records_cannot_be_silently_discarded():
    _, left, right = PAIRS[0]
    for extra in (right.replace("556", "557"), "采购项 852604 撤销 GS-556 柜位。"):
        assert check(left, right, extra).mapping.state == "review"


def test_archived_conflicts_have_no_downstream_query():
    cases = scoped.cases(positions.ROOT / "sources.json", positions.SOURCE)
    for item in ("159374", "852604", "905318", "138472", "509714", "294603"):
        task, catalog = load_task(*cases[item][:2])
        evidence = read_columns(catalog, item)
        result = assess(item, evidence, Plan(Policy(conflict=True)))
        assert result.mapping.state == "ambiguous"
        assert result.conflict.code == "conflict"
        assert len(result.conflict.assignments) == 2


def test_conflict_recheck_rejects_changed_receipt():
    _, left, right = PAIRS[0]
    evidence = ev(left, right)
    plan = Plan(Policy(conflict=True))
    assert assess("852604", evidence, plan).mapping.state == "ambiguous"
    changed = replace(evidence[1].span, text=right.replace("GS-556", "GS-557"))
    altered = (evidence[0], replace(evidence[1], span=changed))
    assert assess("852604", altered, plan).mapping.state == "ambiguous"
    assert {a.target for a in assess("852604", altered, plan).conflict.assignments} == {
        "GS-551",
        "GS-557",
    }


def test_archived_conflict_arm_has_no_unsafe_release():
    cases = scoped.cases(positions.ROOT / "sources.json", positions.SOURCE)
    raw = positions.predict(cases)
    result = positions.grade(raw, positions.ROOT / "expected.txt", positions.GOLD)
    assert set(result["conflict_gains"]) == {
        "159374", "852604", "905318", "138472", "509714", "294603"
    }
    assert result["conflict_losses"] == []
    group = result["arms"]["conflicts"]
    assert (group["passed"], group["automatic"], group["auto_correct"], group["unsafe"]) == (36, 24, 24, 0)
    rows = {row["item"]: row for row in group["rows"]}
    for item in result["conflict_gains"]:
        assert rows[item]["state"] == "ambiguous"
        assert rows[item]["gate"] == "conflict"
        assert len(rows[item]["trace"]) == 1
