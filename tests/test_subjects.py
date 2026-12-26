from copy import deepcopy
from dataclasses import replace
import json

import pytest

from backend.eval import positions, scoped, subjects as lab
from backend.kernel import subjects
from backend.kernel.audit import Span, load_task
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.relations import Evidence, probe, read

A = "采购项 801 由柜位 K-9 直接供货"
NOTE = "；另注：前期曾借用采购项 802 的温湿度标定表样，本段不对采购项 802 作任何柜位分配或状态认定。"
B = "采购项 802 对应柜位 K-8。"


def ev(*lines):
    return tuple(
        Evidence(Span(1, "tech", f"tech · T{i + 1}", line, i))
        for i, line in enumerate(lines)
    )


@pytest.mark.parametrize(
    "owner,other,loc", [("31940204", "3194031", "T14"), ("4721088", "47210809", "T8")]
)
def test_same_original_line_has_two_different_roles(owner, other, loc):
    cases = scoped.cases(lab.ROOT / "sources.json", lab.SOURCE)
    for item in (owner, other):
        _, cat = load_task(*cases[item][:2])
        scope = subjects.inspect(item, read(cat, item))
        assert scope.route == "single"
        assert len(scope.selected) == 1
        row = next(r for r in scope.rows if r.source.span.loc.endswith("· " + loc))
        assert row.role == ("subject" if item == owner else "reference")
        assert [(m.item, m.role) for m in row.mentions] == [
            (owner, "subject"),
            (other, "reference"),
            (other, "excluded"),
        ]
        for m in row.mentions:
            assert row.source.span.text[m.start : m.end] == m.item
        trial = lab.trial(cases[item])
        assert trial["calls"] == 1 and len(trial["proof"]) == 2
        assert trial["state"] == "review" and len(trial["trace"]) == 1
        assert "entity" not in [x["gate"] for x in trial["checks"]]
        assert not trial.get("chain_checked")


@pytest.mark.parametrize(
    "note",
    [
        NOTE.replace("不对", "同时对"),
        NOTE.replace("802 作", "803 作"),
        NOTE.replace("802 作", "8020 作"),
        NOTE + "采购项 802 启用柜位 K-3。",
        NOTE + "同时撤销该项原安排。",
        "，并对采购项 802 指派柜位 K-7。",
        "，参考采购项 802 的方案。",
        "，待采购项 802 通过后生效。",
        "，采购项 802 禁止使用该柜位。",
        "，仅引用采购项 802 的审批表，批准后执行。",
    ],
)
def test_unknown_scope_never_drops_a_second_assignment(note):
    for item in ("801", "802"):
        rows = ev(A + note, B)
        assert subjects.inspect(item, rows).route == "unresolved"
        assert assess(item, rows, Plan(Policy(subjects=True))).mapping.state == "review"


def test_no_reference_only_binding_and_order_invariant():
    ref = A + NOTE
    assert subjects.inspect("802", ev(ref)).route == "unresolved"
    for rows in (ev(ref, B), ev(B, ref)):
        result = assess("802", rows, Plan(Policy(subjects=True)))
        assert result.mapping.key == "K-8"
        assert [s.text for s in result.mapping.sources] == [B]


def test_request_uses_raw_text_and_changed_receipt_is_rechecked():
    rows = ev(A + NOTE)
    reply = positions.locate(probe("801", rows), "K-9")
    plan = Plan(Policy(subjects=True, positioned=True), json.dumps(reply))
    ok = assess("801", rows, plan)
    assert ok.mapping.key == "K-9"
    assert ok.mapping.sources == (rows[0].span,)
    assert assess("801", ev(A + NOTE.replace("802", "803")), plan).code == "stale"
    assert (
        assess("801", ev(A + NOTE.replace("不对", "也对")), plan).mapping.state
        == "review"
    )
    assert (
        assess("801", ev(A.replace("直接", "禁止") + NOTE), plan).mapping.state
        == "review"
    )
    assert (
        assess(
            "801", (replace(rows[0], span=replace(rows[0].span, role="stock")),), plan
        ).mapping.state
        == "review"
    )


def test_revision_requires_actual_revocation():
    for text, route in [("仅作废旧台账对比", "single"), ("作废原柜位", "chain")]:
        assert (
            subjects.inspect("802", ev("采购项 802 " + text, A + NOTE)).route == route
        )


def test_reference_and_new_assignment_on_same_line_are_not_equivalent():
    cases = scoped.cases(lab.ROOT / "sources.json", lab.SOURCE)
    case = deepcopy(cases["3194031"])
    line = case[1]["tech"].parsed["blocks"][13]
    line["text"] = line["text"].replace("均无关联", "也正式生效")
    row = lab.trial(case)
    assert row["state"] == "review" and row["calls"] == 0
    assert row["proof"] == ["N11", "T5", "T14"]


def test_explicit_format_only_reference_and_full_identifier_boundaries():
    text = "采购项 8020 由柜位 H-7 直接供货；仅引用采购项 802 的表式。"
    rows = ev(text, B)
    scope = subjects.inspect("802", rows)
    assert scope.route == "single" and scope.selected == (rows[1],)
    assert scope.rows[0].mentions[0].item == "8020"
    assert (
        subjects.inspect("802", ev(text.replace("仅引用", "同时指派"), B)).route
        == "unresolved"
    )


@pytest.mark.parametrize(
    "suffix",
    [
        "，并为清单项 802 启用新柜位",
        "，另为项目号 803 配置柜位",
        "，对采购项 ８０２ 另行指定柜位",
    ],
)
def test_hidden_extra_subject_prevents_exclusion(suffix):
    assert subjects.inspect("802", ev(A + suffix + NOTE, B)).route == "unresolved"


def test_condition_never_becomes_active_after_reference_filter():
    rows = ev(A + NOTE, "采购项 802 待批准后由柜位 K-8 直接供货。")
    scope = subjects.inspect("802", rows)
    assert scope.rows[1].role == "conditional"
    assert assess("802", rows, Plan(Policy(subjects=True))).mapping.state == "review"


@pytest.mark.parametrize("label", ["泵站校验表样", "阀门巡检表式", "设备调试样表"])
def test_document_name_is_not_a_project_dictionary(label):
    text = A + NOTE.replace("温湿度标定表样", label)
    assert subjects.inspect("802", ev(text, B)).selected == (ev(text, B)[1],)


@pytest.mark.parametrize(
    "label", ["柜位生效表样", "审批未通过表式", "供货执行样表", "撤销指派表样"]
)
def test_risky_document_title_is_not_ignored(label):
    text = A + NOTE.replace("温湿度标定表样", label)
    assert subjects.inspect("802", ev(text, B)).route == "unresolved"


def test_parenthetical_disclaimer_cannot_hide_a_later_assignment():
    line = (
        "本段仅对采购项 801 进行独立指派（虽参考采购项 802 的接口表式，"
        "但与采购项 802 的任何柜位配置及审批均无关联）：后者也由柜位 H-8 供货。"
    )
    assert subjects.inspect("802", ev(line, B)).route == "unresolved"


def test_paired_run_preserves_unaffected_rows_and_uses_original_requests():
    cases = scoped.cases(lab.ROOT / "sources.json", lab.SOURCE)
    runs = lab.predict(cases)["runs"]
    affected = set()
    for old, new in zip(runs["v35"], runs["subjects"], strict=True):
        if not new["subject_checked"]:
            assert all(new[key] == value for key, value in old.items())
            continue
        affected.add(new["item"])
        assert not new["chain_checked"] and not new["conflict_precheck"]
        assert (
            new["subject_request"]["evidence"][0]["text"] == new["evidence"][0]["text"]
        )
        assert len(new["trace"]) == 1
    assert affected == {"31940204", "3194031", "4721088", "47210809"}
    assert sum(r["calls"] for r in runs["subjects"]) == 16


def test_authorized_followup_rechecks_complete_receipt_and_keeps_original_proof():
    cases = scoped.cases(lab.ROOT / "sources.json", lab.SOURCE)
    case = deepcopy(cases["3194031"])
    blocks = case[1]["tech"].parsed["blocks"]
    blocks[4]["text"] = "采购项 3194031 对应柜位 WH-22。"
    r = lab.trial(case)
    assert r["state"] == "inconsistent"
    assert r["proof"] == ["N11", "T5", "R6", "S5", "S29"]
    assert len(r["subject_scope"]["rows"]) == 2
    blocks[13]["text"] += "本段亦要求采购项 3194031 另行执行。"
    r = lab.trial(case)
    assert r["state"] == "review" and len(r["trace"]) == 1
