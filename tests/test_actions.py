from itertools import permutations

import pytest

from backend.kernel.audit import Span
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.relations import Evidence

ACTIVE = "核准生效柜位为 Z-1"
NO = "Z-1B 号柜禁止使用"
OTHER = "柜位 X_2 仅作备用"
PLAN = Plan(Policy(subjects=True, actions=True))


def check(body, plan=PLAN):
    line = "针对采购项 807，" + body + "。"
    ev = Evidence(Span(1, "tech", "tech · T1", line, 0))
    return assess("807", (ev,), plan)


@pytest.mark.parametrize("parts", list(permutations((ACTIVE, NO, OTHER))))
def test_permutations_and_original_positions(parts):
    result = check("；".join(parts))
    assert result.mapping.key == "Z-1"
    text = result.mapping.sources[0].text
    facts = result.actions.facts
    assert [text[slice(*f.clause)] for f in facts] == list(parts)
    for f in facts:
        assert text[slice(*f.cabinet)] == f.key
        assert (
            text[slice(*f.action)]
            == {"Z-1": "核准生效", "Z-1B": "禁止使用", "X_2": "仅作备用"}[f.key]
        )
        assert f.state == ("active" if f.key == "Z-1" else "excluded")


def test_follow_predicate_and_keep_citation():
    note = "；另注：曾引用采购项 808 的接口表式，本段不对采购项 808 作任何柜位分配或状态认定"
    out = check("柜号 Z-1 未获批准，Z-1B 号柜为唯一核准生效柜位" + note)
    assert out.mapping.key == "Z-1B"
    assert note in out.mapping.sources[0].text


@pytest.mark.parametrize(
    "body",
    [
        NO + "，" + OTHER,
        ACTIVE + "，柜位 X-3 核准生效",
        ACTIVE + "，Z-1 柜禁止使用",
        ACTIVE + "，" + NO + "，另有柜位 J-6",
        ACTIVE + "，" + NO + "，若通过验收方可生效",
        ACTIVE + "，" + NO + "，与本项无关",
        ACTIVE + "，" + NO + "，柜位 Y-3 待批准",
        ACTIVE + "，" + NO + "，原指派作废",
        ACTIVE + "，" + NO + "，采购项 806 核准生效柜位为 X",
        ACTIVE + "，" + NO + "及 X-2 柜",
        ACTIVE + "，" + NO + "，" + OTHER + "，柜位 C 未获批，柜位 D 未获批",
        "未经核准生效柜位为 Z-1，" + NO,
        "核准生效柜位为 Z-1/2，" + NO,
        "核准生效柜位为 Z-1，柜位 X-3 仅作备用且核准生效",
    ],
)
def test_no_partial_acceptance(body):
    assert check(body).mapping.state == "review"


def test_no_external_override():
    assert check(ACTIVE + "，" + NO, Plan(PLAN.policy, "{}")).mapping.state == "review"


def test_local_denial_and_open_condition_are_different():
    ok = check(ACTIVE + "，柜位 B 尚未核准")
    assert ok.mapping.key == "Z-1"
    pending = check(ACTIVE + "，柜位 B 待批准")
    assert pending.mapping.state == "review"
    assert pending.actions.facts[-1].state == "pending"
    assert check("若验收合格，" + ACTIVE + "，" + NO).mapping.state == "review"
    assert check(ACTIVE + "，柜位 B 仅作本项供货且未批复").mapping.state == "review"
    assert (
        check(ACTIVE + "，柜位 B 仅作备用，柜位 C 禁止使用，D 号柜未获批").mapping.key
        == "Z-1"
    )


def test_replay_and_stop_before_inventory():
    from backend.eval import scoped, subjects

    cases = scoped.cases(subjects.ROOT / "sources.json", subjects.SOURCE)
    inputs = {key: cases[key] for key in ("31940204", "1042819")}
    runs = subjects.predict_actions(inputs)["runs"]
    for row in runs["actions"]:
        assert row["action_checked"]
        text = row["evidence"][0]["text"]
        facts = row["actions"]["facts"]
        assert len(facts) == 3
        assert all(text[slice(*f["cabinet"])] == f["key"] for f in facts)
        if row["item"] == "1042819":
            assert row["state"] == "review" and len(row["trace"]) == 1
        else:
            assert row["key"] == "KILN-12" and len(row["trace"]) > 1
    assert all(not r["key"] for r in runs["subjects"])
