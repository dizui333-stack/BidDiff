"""V3.5: never trust a provider's offsets, scope or choice of cabinet."""

import json
from copy import deepcopy

import pytest

from backend.eval import positions
from backend.kernel.audit import Catalog, Span
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.relations import probe, read

OLD = "此前曾提出的备选柜位 NM-101 因待复核屏蔽铅当量已被正式放弃"
NEW = "现由已完成全部审批的 NM-106 柜位正式生效执行"
TITLE = "针对采购项 441208，"
LINE = TITLE + OLD + "，" + NEW + "。"
REF = "关于采购项 603845 的柜位配置说明：原拟选用的 GS-115 柜位因洁净度检测未达百级标准已予明确排除，该采购项现正式改由 GS-118 柜位执行供货并立即生效。"


def records(line, item):
    return read(Catalog((Span(8, "tech", "tech · T10", line, 10),)), item)


def reply(line=LINE, key="NM-106", item="441208"):
    return positions.locate(probe(item, records(line, item)), key)


def check(line, proposal, item="441208"):
    plan = Plan(Policy(positioned=True), json.dumps(proposal))
    return assess(item, records(line, item), plan)


@pytest.mark.parametrize(
    "line,target",
    [
        (LINE, "NM-106"),
        (TITLE + NEW + "；" + OLD + "。", "NM-106"),
        (
            LINE.replace("NM-101", "NM-106").replace("审批的 NM-106", "审批的 NM-101"),
            "NM-101",
        ),
        (LINE.replace("NM-106 柜位", "柜号\tX_09").replace("，", ", "), "X_09"),
    ],
)
def test_scope_follows_relation(line, target):
    result = check(line, reply(line, target))
    assert result.mapping.key == target
    assert result.mapping.sources[0].text == line
    marks = {m.role: line[m.start : m.end] for m in result.marks}
    assert marks["target"] == target and marks["item"] == "441208"
    assert marks["action"] == "正式生效执行"
    assert marks["status"] == "已完成全部审批"
    assert "正式放弃" in marks["exclusion"] and "正式放弃" not in marks["clause"]
    assert not check(line, reply(line, marks["other"])).mapping.key


def test_reference_requires_one_numbered_item():
    def run(text):
        return check(text, reply(text, "GS-118", "603845"), "603845")

    assert run(REF).mapping.key == "GS-118"
    assert run(REF.replace("该采购项", "采购项 603846")).code == "entity"
    assert not run(REF.replace("明确排除", "暂缓排除")).mapping.key
    assert not run(REF.replace("立即生效", "待审生效")).mapping.key


@pytest.mark.parametrize(
    "line",
    [
        LINE.replace("已完成", "尚未完成"),
        LINE.replace("已被正式放弃", "未被正式放弃"),
        LINE.replace("NM-101", "NM-106"),
        LINE.replace("NM-106", "NM-1060"),
        LINE + "该安排已撤销。",
        LINE + "另由 NM-107 柜位供货。",
        "若核准，" + LINE,
        LINE.replace("现由", "拟由"),
        LINE.replace("正式生效执行", "登记"),
        LINE.replace("待复核", "待复核，若批准"),
        LINE.replace("正式生效执行", "正式生效执行但暂缓"),
        "NM-106 柜位负责采购项 441208 的暂缓出库。",
    ],
)
def test_uncertainty_stops_investigation(line):
    result = check(line, reply(line))
    assert result.mapping.state == "review" and not result.mapping.key
    assert result.mapping.sources[0].text == line


def test_forged_ranges_and_replay():
    good = reply()
    assert check(LINE, good).code == "accepted"
    assert check(LINE.replace("全部", "所有"), good).code == "stale"
    for role in good["spans"]:
        for value in (None, [True, 2], [-1, 4], [2, 999], [4, 4], [1.0, 2], [1, 2]):
            forged = deepcopy(good)
            forged["spans"][role] = value
            assert not check(LINE, forged).mapping.key
        missing = deepcopy(good)
        del missing["spans"][role]
        assert not check(LINE, missing).mapping.key
    for patch in (
        dict(row=False),
        dict(row=1),
        dict(expected="ok"),
        dict(cabinet="NM-101"),
    ):
        assert not check(LINE, {**good, **patch}).mapping.key
    del good["spans"]
    assert not check(LINE, good).mapping.key


def test_recheck_before_query_and_no_downgrade():
    from backend.kernel.audit import load_task
    from backend.kernel.planner import verify
    from backend.eval import scoped

    case = scoped.cases(positions.ROOT / "sources.json", positions.SOURCE)["603845"]
    task, catalog = load_task(*case[:2])
    ev = read(catalog, task.item)
    proposal = positions.locate(probe(task.item, ev), "GS-118")
    plan = Plan(positions.POSITIONED, json.dumps(proposal))
    page = assess(task.item, ev, plan).mapping.page(task.item)
    assert verify(task, [page], relations=ev, plan=plan).next_query == (
        "routing",
        "GS-118",
        0,
    )
    proposal["spans"]["action"] = proposal["spans"]["other"]
    for bad in (
        Plan(positions.POSITIONED, json.dumps(proposal)),
        Plan(positions.POSITIONED),
        Plan(Policy(), json.dumps(proposal)),
    ):
        assert not verify(task, [page], relations=ev, plan=bad).next_query


@pytest.mark.parametrize(
    "line",
    [
        "采购项 441208，柜位 Q_01 已排除，现由 Z-7 柜号直接出库。",
        "采购项 441208，现由柜位 Z-7 供货，Q_01 柜位已排除。",
        "Z-7 柜位负责采购项 441208 的直接出库。",
    ],
)
def test_new_identifiers_and_order(line):
    assert check(line, reply(line, "Z-7")).mapping.key == "Z-7"
    assert not check(line, reply(line, "Q_01")).mapping.key
    assert not check(line + "供货待定。", reply(line + "供货待定。", "Z-7")).mapping.key


def test_archived_inputs_and_replay_separation():
    from backend.eval import clauses, scoped

    inputs = scoped.cases(positions.ROOT / "sources.json", positions.SOURCE)
    replies = clauses.decode_replies(
        scoped.checked(positions.ROOT / "replies.json", positions.REPLY).encode()
    )
    raw = positions.predict(inputs, replies)
    assert raw["model"] is None and len(raw["requests"]) == 15
    assert '"expected"' not in json.dumps(raw)
    result = positions.grade(raw, positions.ROOT / "expected.txt", positions.GOLD)
    assert not result["losses"] and len(result["gains"]) == 12
    arms = result["arms"]
    assert arms["bidirectional"]["passed"] == 6
    assert arms["first"]["passed"] == 10
    assert all(not a["unsafe"] for a in arms.values())
    for arm in ("enumerate", "last", "replay"):
        assert arms[arm]["passed"] == 18 and arms[arm]["auto_correct"] == 12
    for row in arms["replay"]["rows"]:
        if row["proposal"]:
            assert row["positions_by"] == "local" and row["cabinet_by"] == "historical"
            assert (
                row["proposal"]["cabinet"]
                == replies[row["proposal"]["request_id"]]["cabinet"]
            )
    for row in arms["enumerate"]["rows"]:
        if row["item"] in {"207634", "492031", "548291"}:
            assert row["checks"][0]["gate"] == "inactive" and len(row["trace"]) == 1
