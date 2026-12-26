"""V3.5 single-row column evidence and adversarial role proposals."""

from dataclasses import replace
import json

import pytest
from backend.eval import positions, scoped
from backend.kernel.audit import Catalog, Span, load_task
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.columns import read_columns, request, propose
from backend.kernel.planner import verify

H = "柜位号 | 对应采购项 | 气体介质 | 复核人 | 变更说明"
R = "GS-330 | 735912 | 磷烷混合气 | 陈工 | 正式启用"
K = "库区编号 | 采购项 | 责任班组 | 启用柜位 | 备注"
V = "L2-深冷区 | 824015 | 仪控班 | CC-301 | 正式启用"
POLICY = Policy(columns=True)


def records(*lines, item="735912"):
    return read_columns(
        Catalog(
            tuple(
                Span(7, "tech", f"tech · T{i + 1}", s, i) for i, s in enumerate(lines)
            )
        ),
        item,
    )


def plan(ev, item="735912", **patch):
    suggestion = propose(request(item, ev))
    return Plan(POLICY, json.dumps({**suggestion, **patch}))


def decide(*lines, item="735912"):
    ev = records(*lines, item=item)
    return assess(
        item, ev, plan(ev, item) if len(ev) == 1 and ev[0].header else Plan(POLICY)
    )


@pytest.mark.parametrize(
    "header,row,item,key",
    [
        (H, R, "735912", "GS-330"),
        (K, V, "824015", "CC-301"),
        (
            "登记编号 | 采购项 | 屏蔽等级 | 对应柜位 | 备注信息",
            "REG-22 | 813054 | 4mmPb | NM-905 | 核准执行",
            "813054",
            "NM-905",
        ),
        (
            "核准状态｜采购项编号｜分配柜位｜防护分区｜核医学班组",
            "已生效｜0071｜X_09｜热室区｜安装组",
            "0071",
            "X_09",
        ),
        (
            "序号 | 工艺区段 | 采购项编号 | 分配柜位 | 登记班组 | 生效状态",
            "01 | 特气间 | 79 | X-71 | 气路一组 | 已生效",
            "79",
            "X-71",
        ),
    ],
)
def test_column_permutations_and_provenance(header, row, item, key):
    for order in (1, -1):
        h = " ｜ ".join(header.replace("｜", "|").split("|")[::order])
        r = " ｜ ".join(row.replace("｜", "|").split("|")[::order])
        result = decide(h, r, item=item)
        assert result.mapping.key == key and [
            s.text for s in result.mapping.sources
        ] == [r]
        assert len(result.columns) == len(h.split("｜"))
        assert [c.index for c in result.columns] == list(range(len(result.columns)))
        for c in result.columns:
            assert h[slice(*c.header_span)] == c.label
            assert r[slice(*c.value_span)] == c.value
        assert {c.role: c.value for c in result.columns}["target"] == key


@pytest.mark.parametrize(
    "header,row",
    [
        (H + "|采购项编号", R + "|735912"),
        (H + "|柜号", R + "|K-9"),
        (H + "|复核人", R + "|张工"),
        (H + "|终审意见", R + "|已生效"),
        (H + "|核准状态|状态", R + "|已生效|生效"),
        (H, R + "|尾列"),
        (H, R.replace("陈工", "")),
        (H, R.replace(" | 陈工", "")),
        (H, R.replace("735912", "7359120")),
        (H, R.replace("735912", "735 912")),
        (H, R.replace("GS-330", "GS-33 0")),
        (H, R.replace("GS-330", "735912")),
        (H, R.replace("磷烷混合气", "备用气体")),
        (H, R.replace("陈工", "待复核")),
        (H, R.replace("GS-330 | 735912", "735912 | GS-330")),
        ("登记编号|采购项|对应柜位|备注信息", "NM-905|735912|REG-22|核准执行"),
        ("序号|采购项|柜位", "K-9|735912|01"),
        ("序号|采购项|柜位", "12|735912|01"),
        ("登记编号|采购项|对应柜位", "REG-23|735912|REG-22"),
        ("编号|采购项|柜位", "735912|735912|K-9"),
        (H, R.replace("磷烷混合气", "已登记")),
        (H, R.replace("磷烷混合气", "延期启用")),
        (
            "记录号|适用柜位|采购项编号|温区等级|审核说明",
            "R-208|CC-904|735912|-25℃深冷|正式撤销原 CC-901 安排并变更为 CC-904 生效",
        ),
    ],
)
def test_ambiguous_or_misaligned(header, row):
    assert decide(header, row).mapping.state == "review"


@pytest.mark.parametrize(
    "state",
    [
        "已登记",
        "待复核",
        "尚未生效",
        "正式启用但已撤销",
        "已作废",
        "待批后启用",
        "仅供参考",
        "已分配",
        "核准执行，改由 CC-1",
    ],
)
def test_no_implicit_approval(state):
    assert not decide(H, R.replace("正式启用", state)).mapping.key
    assert not decide(K, V.replace("正式启用", state), item="824015").mapping.key


def test_table_boundary_and_duplicate_rows():
    neighbor = R.replace("735912", "7359120").replace("GS-330", "GS-331")
    assert decide(H, neighbor, R).mapping.key == "GS-330"
    for lines in [
        (R,),
        (H, R, R),
        (H, "另一份材料", R),
        (H, "别名|主列|其他|经办|结果", R),
        (H, neighbor + "|异常列", R),
        (H, R, "采购项 735912 对应柜位 GS-331。"),
    ]:
        assert not decide(*lines).mapping.key


def test_roles_are_untrusted_and_receipt_bound():
    ev = records(H, R)
    good = plan(ev)
    assert assess("735912", ev, good).mapping.key == "GS-330"
    roles = propose(request("735912", ev))["roles"]
    for patch in [
        dict(roles=roles[::-1]),
        dict(roles=roles[:-1]),
        dict(row=True),
        dict(header_row=False),
        dict(header_row=1),
        dict(row=2),
        dict(request_id="old"),
        dict(cabinet="GS-330"),
    ]:
        assert not assess("735912", ev, plan(ev, **patch)).mapping.key
    for changed in [
        records(H.replace("柜位号", "柜号"), R),
        records(H, R.replace("陈工", "周工")),
        records("前言", H, R),
    ]:
        assert not assess("735912", changed, good).mapping.key
    for patch in [
        dict(doc=9),
        dict(role="stock"),
        dict(idx=2),
        dict(loc="另一页 · T1"),
    ]:
        changed = (replace(ev[0], header=replace(ev[0].header, **patch)),)
        assert not assess("735912", changed, plan(changed)).mapping.key
    assert not assess(
        "735912", ev, replace(good, policy=replace(POLICY, headers=False))
    ).mapping.key


def test_no_partial_or_oversized_column_proposals():
    ev = records(H, R)
    selected = plan(ev)
    for raw in (
        None,
        "{}",
        "{" + '"row":1,' + selected.reply[1:],
        selected.reply + " " * 1024,
    ):
        assert not assess("735912", ev, replace(selected, reply=raw)).mapping.key
    huge = records(H.replace("气体介质", "气" * 800), R)
    assert assess("735912", huge, plan(huge)).code == "budget"


def test_column_role_checks_do_not_depend_on_seen_identifiers():
    h = " 对应采购项 | 柜位号 | 核准状态 | 登记编号 "
    r = " 0092 | MM_42 | 生效 | REG-181 "
    result = decide(h, r, item="0092")
    assert result.mapping.key == "MM_42"
    assert not decide(h, r.replace("生效", "已登记"), item="0092").mapping.key
    assert not decide(h + "|审核说明", r + "|已撤销", item="0092").mapping.key


def test_preserve_technical_line_and_recheck():
    cases = scoped.cases(positions.ROOT / "sources.json", positions.SOURCE)
    task, catalog = load_task(*cases["735912"][:2])
    ev = read_columns(catalog, task.item)
    selected = plan(ev)
    mapping = assess(task.item, ev, selected).mapping
    page = mapping.page(task.item)
    assert verify(task, [page], relations=ev, plan=selected).next_query == (
        "routing",
        "GS-330",
        0,
    )
    assert not verify(task, [page], relations=ev, plan=plan(ev, roles=[])).next_query
    assert not verify(
        task, [page], relations=ev, plan=selected, exhaustive=True
    ).next_query
    raw = positions.predict(cases)
    assert '"expected"' not in json.dumps(raw)
    result = positions.grade(raw, positions.ROOT / "expected.txt", positions.GOLD)
    assert set(result["column_gains"]) == {
        "735912",
        "824015",
        "715209",
        "813054",
        "654981",
    }
    assert result["column_losses"] == []
    group = result["arms"]["columns"]
    assert (group["passed"], group["auto_correct"], group["unsafe"]) == (23, 17, 0)
    rows = {r["item"]: r for r in group["rows"]}
    assert result["column_checks"] == result["column_bound"] == 5
    assert rows["735912"]["evidence"][0]["target"] == "GS-330"
    assert rows["735912"]["column_request"]["header_loc"] == "tech · T17"
    assert rows["735912"]["column_request"]["loc"] == "tech · T18"
    assert rows["735912"]["proof"] == ["N12", "T18", "R8", "S2", "S26"]
    assert rows["824015"]["proof"] == ["N5", "T6", "R3", "D4", "R9", "S10", "S19"]
    assert rows["356490"]["state"] == "review" and len(rows["356490"]["trace"]) == 1
