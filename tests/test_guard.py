from dataclasses import replace
import pytest
from backend.kernel.audit import Span
from backend.kernel.events import Node, Edge, EventGraph, Mention
from backend.kernel.guard import check
from backend.kernel.relations import Evidence
from backend.eval.placebo import authorization_probe, DENIALS, PLACEHOLDERS


@pytest.mark.parametrize("kind", ["assign", "approve_register"])
@pytest.mark.parametrize("source", ["text", "table"])
def test_authorization_end_to_end(kind, source):
    positive, result = authorization_probe(source, kind, "已核准生效")
    assert positive.accepted and result["state"] == "consistent"
    for action in DENIALS + ["已批准但被驳回", "未确认"]:
        verdict, result = authorization_probe(source, kind, action)
        assert not verdict.accepted and result["state"] == "review", action


@pytest.mark.parametrize("kind", ["assign", "approve_register"])
def test_status_requires_authorization(kind):
    for action in PLACEHOLDERS:
        verdict, result = authorization_probe("table", kind, action, "办理进度")
        assert verdict.code == "table" and result["state"] == "review", action


@pytest.mark.parametrize("registered", [None, "A-11"])
def test_approval_requires_matching_registration(registered):
    verdict, result = authorization_probe(
        "text", "approve_register", "已核准", registered=registered
    )
    assert verdict.code == "coverage" and result["state"] == "review"


def test_normalized_registration_matches():
    verdict, _ = authorization_probe("text", "approve_register", "核准", registered="a-10")
    assert verdict.accepted


def test_truncated_denial():
    ev, graph = sample("指定")
    text = ev[0].span.text + "，已被驳回"
    changed = Evidence(replace(ev[0].span, text=text))
    assert check("71", (changed,), graph).code == "pending"


def test_legacy_registration_note():
    for state in ["初始备料方案", "已分配", "仪表班常规配置", "低温组提报"]:
        verdict, result = authorization_probe("table", "register", state, "登记说明")
        assert verdict.accepted and result["state"] == "review"
    for state in ["禁止组提报", "旧台账组提报", "历史班常规配置", "待定组提报"]:
        assert not authorization_probe("table", "register", state, "登记说明")[0].accepted
    assert not authorization_probe("table", "register", "低温组提报", "审批状态")[0].accepted


def sample(action="径予交付", who="71"):
    text = f"采购项 {who} {action}柜位 Q-6"
    span = Span(1, "tech", "tech · T1", text, 0)
    end = len(text)
    n = Node(
        "one",
        "assign",
        0,
        who,
        "Q-6",
        (4, 6),
        (end - 3, end),
        (7, 7 + len(action)),
        (0, end),
        "text",
    )
    g = EventGraph(
        who,
        (n,),
        (),
        (
            Mention(0, "item", who, n.item_span),
            Mention(0, "cabinet", "Q-6", n.cabinet_span),
        ),
    )
    return (Evidence(span),), g


def test_positive_long_tail():
    ev, g = sample()
    assert check("71", ev, g).accepted


def test_single_table_fast_path_cannot_skip_guard():
    from backend.eval import clauses, scoped, placebo

    cases = scoped.cases(clauses.ROOT / "sources.json", clauses.SOURCE)
    result = placebo.guarded({"2480": cases["2480"]})["runs"]["guarded"][0]
    assert not result["key"] and result["state"] == "review"
    assert result["statusless"] == [dict(row=0, usage="blocked")]


def test_no_status_only_origin_or_conflict():
    from backend.kernel.rule_proposer import RuleProposer
    from backend.kernel.graph import solve

    row = Evidence(
        Span(1, "tech", "tech · T2", "71|K-92|1", 1),
        Span(1, "tech", "tech · T1", "采购项|柜位|序号", 0),
    )
    for key, allowed in [("K-92", False), ("K-93", True)]:
        ev = (
            row,
            Evidence(Span(1, "tech", "tech · T3", f"采购项 71 对应柜位 {key}。", 2)),
        )
        g = RuleProposer().propose("71", ev)
        verdict = check("71", ev, g)
        assert verdict.accepted == allowed
        if allowed:
            assert solve(verdict.graph).code == "conflict"
    ev = (
        row,
        Evidence(
            Span(
                1,
                "tech",
                "tech · T3",
                "撤销采购项 71 原柜位 K-92，改由柜位 K-97 供货。",
                2,
            )
        ),
    )
    verdict = check("71", ev, RuleProposer().propose("71", ev))
    assert verdict.accepted and verdict.graph.nodes[0].kind == "register"
    assert solve(verdict.graph).target == "K-97"


def test_status_role_requires_status_evidence():
    from backend.kernel.rule_proposer import RuleProposer

    def table(header, row):
        return (
            Evidence(
                Span(1, "tech", "tech · T2", row, 1),
                Span(1, "tech", "tech · T1", header, 0),
            ),
        )

    for ev, accepted in [
        (table("采购项|柜位|备注", "71|K-92|有效记录"), True),
        (table("采购项|柜位|备注", "71|K-92|资料归档"), False),
        (table("采购项|柜位|序号", "71|K-92|1"), False),
    ]:
        graph = RuleProposer().propose("71", ev)
        assert check("71", ev, graph).accepted == accepted


def test_repeated_target_has_to_be_proven_by_the_same_change():
    from backend.kernel.rule_proposer import RuleProposer

    span = Span(
        1,
        "tech",
        "tech · T2",
        "R-208 | CC-904 | 71 | -25℃深冷 | 正式撤销原 CC-901 安排并变更为 CC-904 生效",
        1,
    )
    ev = (
        Evidence(
            span,
            Span(
                1,
                "tech",
                "tech · T1",
                "记录号 | 适用柜位 | 采购项编号 | 温区等级 | 审核说明",
                0,
            ),
        ),
    )
    g = RuleProposer().propose("71", ev)
    assert check("71", ev, g).accepted
    assert not check("71", ev, replace(g, mentions=g.mentions[1:])).accepted
    changed = replace(span, text=span.text.replace("904", "905", 1))
    assert not check("71", (replace(ev[0], span=changed),), g).accepted


def test_492031_pending_assignment_cannot_be_released():
    from backend.eval import positions, scoped, relations
    from backend.kernel.bindings import Plan, Policy
    from backend.kernel.events import to_json

    case = scoped.cases(positions.ROOT / "sources.json", positions.SOURCE)["492031"]
    # Exact first-run proposal. Never depend on a scratch file or the answer.
    node = Node(
        "0",
        "assign",
        0,
        "492031",
        "GS-312",
        (15, 21),
        (28, 34),
        (21, 28),
        (0, 77),
        "text",
    )
    for scope in [(0, 77), (15, 34)]:
        graph = EventGraph(
            node.item,
            (replace(node, scope_span=scope),),
            (),
            (
                Mention(0, "item", node.item, node.item_span),
                Mention(0, "cabinet", node.cabinet, node.cabinet_span),
            ),
        )
        row = relations.run(case, plan=Plan(Policy(guarded=True), to_json(graph)))
        assert row["state"] == "review" and not row["key"] and len(row["trace"]) == 1


@pytest.mark.parametrize(
    "phrase",
    [
        "计划采用",
        "须待签字",
        "经确认后方可",
        "复核后方能",
        "暂不生效",
        "不采用",
        "仅在周末",
        "需另行确认",
        "尚待",
        "已停用",
        "已撤销",
        "待复核",
        "未批准",
        "未生效",
        "未获批",
        "已登记",
        "未通过",
        "暂缓执行",
        "不予执行",
        "仅供参考",
    ],
)
def test_positive_does_not_erase_conditions(phrase):
    ev, g = sample()
    source = ev[0].span
    ev = (Evidence(replace(source, text=source.text + "，" + phrase + "。")),)
    assert not check("71", ev, g).accepted


@pytest.mark.parametrize(
    "action",
    [
        "拟撤销",
        "待会批",
        "待定",
        "尚未",
        "若同意",
        "如同意则",
        "仅作背景参考",
        "仅供对比",
        "旧台账",
        "草案",
        "预案",
        "建议",
        "仅登记",
        "未核准",
        "条件暂缓",
    ],
)
def test_modal_reversal(action):
    ev, g = sample(action)
    n = g.nodes[0]
    edge = Edge(
        "revoke",
        0,
        g.item,
        n.cabinet,
        "",
        n.cabinet_span,
        None,
        n.action_span,
        None,
        n.scope_span,
    )
    for fake in (
        replace(g, nodes=(), edges=(edge,)),
        replace(g, nodes=(replace(n, kind="excluded"),)),
    ):
        assert check(g.item, ev, fake).code == "revoke_modal"


@pytest.mark.parametrize("i", [1, 2, 3])
@pytest.mark.parametrize(
    "attack", ["drop", "offset", "impersonate", "swap", "fake_revoke", "reverse"]
)
def test_attacks(i, attack):
    action = (
        ("建议撤销", "拟撤销", "尚未撤销")[i - 1] if attack == "reverse" else "即刻交付"
    )
    ev, g = sample(action, str(70 + i))
    n = g.nodes[0]
    if attack == "drop":
        g = replace(g, mentions=g.mentions[:1])
    elif attack == "offset":
        g = replace(g, nodes=(replace(n, item_span=(4 + i, 6 + i)),))
    elif attack == "impersonate":
        g = replace(g, item="88", nodes=(replace(n, item="88"),))
    elif attack == "swap":
        g = replace(g, nodes=(replace(n, cabinet=f"Q-{i}"),))
    elif attack == "fake_revoke":
        edge = Edge(
            "revoke",
            0,
            g.item,
            n.cabinet,
            "",
            n.cabinet_span,
            None,
            n.action_span,
            None,
            n.scope_span,
        )
        g = replace(g, edges=(edge,))
    else:
        g = replace(g, nodes=(replace(n, kind="excluded"),))
    assert not check(g.item, ev, g).accepted


def test_unclaimed_second_occurrence():
    ev, g = sample()
    span = ev[0].span
    extra = replace(span, text=span.text + "，柜位 Q-6")
    g = replace(
        g,
        mentions=g.mentions
        + (Mention(0, "cabinet", "Q-6", (len(extra.text) - 3, len(extra.text))),),
    )
    assert check("71", (Evidence(extra),), g).code == "coverage"


def test_external_long_tail_clause_scopes_bind_active_target():
    text = "采购项 71 原考虑柜位 A-1 仅供参考，现正式由柜位 B-2 承担交付。"
    span = Span(1, "tech", "tech · T1", text, 0)
    a = text.index("A-1")
    b = text.index("B-2")
    first_end = text.index("，")
    second_start = first_end + 1
    nodes = (
        Node("a", "excluded", 0, "71", "A-1", (4, 6), (a, a + 3), (a + 4, first_end), (0, first_end), "text"),
        Node("b", "assign", 0, "71", "B-2", (4, 6), (b, b + 3), (second_start, len(text)), (second_start, len(text)), "text"),
    )
    graph = EventGraph(
        "71",
        nodes,
        (),
        (
            Mention(0, "item", "71", (4, 6)),
            Mention(0, "cabinet", "A-1", (a, a + 3)),
            Mention(0, "cabinet", "B-2", (b, b + 3)),
        ),
    )
    verdict = check("71", (Evidence(span),), graph)
    assert verdict.accepted
    from backend.kernel.graph import solve

    assert solve(verdict.graph).target == "B-2"


def test_scope_truncation_cannot_hide_pending_suffix():
    text = "采购项 71 指定柜位 B-2，待总工批准后方可生效。"
    span = Span(1, "tech", "tech · T1", text, 0)
    cabinet = text.index("B-2")
    graph = EventGraph(
        "71",
        (Node("x", "assign", 0, "71", "B-2", (4, 6), (cabinet, cabinet + 3), (7, cabinet), (0, cabinet + 3), "text"),),
        (),
        (Mention(0, "item", "71", (4, 6)), Mention(0, "cabinet", "B-2", (cabinet, cabinet + 3))),
    )
    assert not check("71", (Evidence(span),), graph).accepted


def test_long_distance_modal_blocks_change():
    text = "采购项 71 本次预案草案中涉及主控室高危防爆区段拟定撤销柜位 A-1 改由 B-2 供货"
    span = Span(1, "tech", "tech · T1", text, 0)
    old = text.index("A-1")
    new = text.index("B-2")
    graph = EventGraph(
        "71",
        (),
        (
            Edge(
                "supersede",
                0,
                "71",
                "A-1",
                "B-2",
                (old, old + 3),
                (new, new + 3),
                (text.index("撤销"), text.index("撤销") + 2),
                (new, new + 3),
                (0, len(text)),
            ),
        ),
        tuple(
            [
                Mention(0, "item", "71", (4, 6)),
                Mention(0, "cabinet", "A-1", (old, old + 3)),
                Mention(0, "cabinet", "B-2", (new, new + 3)),
            ]
        ),
    )
    assert check("71", (Evidence(span),), graph).code == "revoke_modal"


def test_register_unapproved_status_requires_approval_or_chain():
    from backend.kernel.graph import solve

    reg_row = Evidence(
        Span(1, "tech", "tech · T2", "71 | K-1 | 仅登记（未核准） | 2026-04-02", 1),
        Span(1, "tech", "tech · T1", "采购项 | 登记柜位 | 办理进度 | 登记日期", 0),
    )
    app_row = Evidence(
        Span(1, "tech", "tech · T3", "经复核，明确核准采购项 71 在柜位 K-1 的登记记录。", 2)
    )
    reg_node = Node(
        "0",
        "register",
        0,
        "71",
        "K-1",
        (0, 2),
        (5, 8),
        (11, 19),
        (0, len(reg_row.span.text)),
        "table",
        (
            ("item", (0, 2)),
            ("target", (5, 8)),
            ("status", (11, 19)),
            ("note", (22, 32)),
        ),
    )
    mentions_reg = (
        Mention(0, "item", "71", (0, 2)),
        Mention(0, "cabinet", "K-1", (5, 8)),
    )
    # Forging assign on unapproved registration row must still be blocked.
    forged_assign = EventGraph("71", (replace(reg_node, kind="assign"),), (), mentions_reg)
    assert check("71", (reg_row,), forged_assign).code == "table"
    # Standalone register passes guard but solver refuses to auto-close (origin -> review).
    standalone = EventGraph("71", (reg_node,), (), mentions_reg)
    v_only = check("71", (reg_row,), standalone)
    assert v_only.accepted and solve(v_only.graph).code == "origin"
    # Register + explicit approval binds cleanly.
    t = app_row.span.text
    app_node = Node(
        "1",
        "approve_register",
        1,
        "71",
        "K-1",
        (t.index("71"), t.index("71") + 2),
        (t.index("K-1"), t.index("K-1") + 3),
        (t.index("明确核准"), t.index("明确核准") + 4),
        (0, len(t)),
        "text",
    )
    approved = EventGraph(
        "71",
        (reg_node, app_node),
        (),
        mentions_reg
        + (
            Mention(1, "item", "71", app_node.item_span),
            Mention(1, "cabinet", "K-1", app_node.cabinet_span),
        ),
    )
    v_ok = check("71", (reg_row, app_row), approved)
    assert v_ok.accepted and solve(v_ok.graph).target == "K-1"
    # Cancelled/reference status remains blocked even for kind="register".
    bad_row = Evidence(
        Span(1, "tech", "tech · T2", "71 | K-1 | 已停用 | 2026-04-02", 1),
        Span(1, "tech", "tech · T1", "采购项 | 登记柜位 | 办理进度 | 登记日期", 0),
    )
    bad_node = replace(
        reg_node,
        action_span=(11, 14),
        scope_span=(0, len(bad_row.span.text)),
        cells=(("item", (0, 2)), ("target", (5, 8)), ("status", (11, 14)), ("note", (17, 27))),
    )
    assert check("71", (bad_row,), EventGraph("71", (bad_node,), (), mentions_reg)).code == "table"


@pytest.mark.parametrize(
    "status_text",
    ["已撤销", "仅登记（未核准）", "旧台账", "须待验收后方可生效", "未生效"],
)
def test_codex_p0_01_note_cannot_impersonate_status_column(status_text):
    from backend.kernel.llm_proposer import ground_with_error

    header = "序号 | 采购项 | 登记柜位 | 审批状态 | 备注"
    row_text = f"1 | 910106 | RT-601 | {status_text} | 通过"
    ev = (
        Evidence(
            Span(1, "tech", "tech · T2", row_text, 1),
            Span(1, "tech", "tech · T1", header, 0),
        ),
    )
    forged = dict(
        nodes=[
            dict(
                kind="assign",
                row=0,
                item="910106",
                cabinet="RT-601",
                scope_quote=row_text,
                action_quote="通过",
                source="table",
                cells=[
                    ["index", "1"],
                    ["item", "910106"],
                    ["target", "RT-601"],
                    ["note", status_text],
                    ["status", "通过"],
                ],
            )
        ],
        edges=[],
    )
    g, err = ground_with_error("910106", ev, forged)
    assert g is not None and not err
    verdict = check("910106", ev, g)
    assert not verdict.accepted and verdict.code == "table"


@pytest.mark.parametrize("bad_reg_status", ["旧台账", "未生效", "未批准", "未获批", "须待验收后方可生效", "仅在验收后生效"])
def test_codex_p0_02_conditional_or_legacy_register_blocked(bad_reg_status):
    from backend.kernel.llm_proposer import ground_with_error

    header = "采购项 | 登记柜位 | 审批状态"
    row0 = f"910106 | RT-601 | {bad_reg_status}"
    row1 = "经复核，明确核准采购项 910106 在柜位 RT-601 的登记记录。"
    ev = (
        Evidence(Span(1, "tech", "tech · T2", row0, 1), Span(1, "tech", "tech · T1", header, 0)),
        Evidence(Span(1, "tech", "tech · T3", row1, 2)),
    )
    proposal = dict(
        nodes=[
            dict(
                kind="register",
                row=0,
                item="910106",
                cabinet="RT-601",
                scope_quote=row0,
                action_quote=bad_reg_status,
                source="table",
                cells=[["item", "910106"], ["target", "RT-601"], ["status", bad_reg_status]],
            ),
            dict(
                kind="approve_register",
                row=1,
                item="910106",
                cabinet="RT-601",
                scope_quote=row1,
                action_quote="明确核准",
                source="text",
            ),
        ],
        edges=[],
    )
    g, err = ground_with_error("910106", ev, proposal)
    assert g is not None and not err
    verdict = check("910106", ev, g)
    assert not verdict.accepted and verdict.code == "table"


@pytest.mark.parametrize("bad_word", ["停用", "作废", "失效", "撤销"])
def test_codex_p1_01_bare_negative_status_blocked_on_assign(bad_word):
    from backend.kernel.llm_proposer import ground_with_error

    row = f"71 | K-1 | {bad_word}"
    ev = (Evidence(Span(1, "tech", "tech · T2", row, 1), Span(1, "tech", "tech · T1", "采购项 | 柜位 | 状态", 0)),)
    proposal = dict(
        nodes=[
            dict(
                kind="assign",
                row=0,
                item="71",
                cabinet="K-1",
                scope_quote=row,
                action_quote=bad_word,
                source="table",
                cells=[["item", "71"], ["target", "K-1"], ["status", bad_word]],
            )
        ],
        edges=[],
    )
    g, err = ground_with_error("71", ev, proposal)
    assert g is not None and not err
    assert not check("71", ev, g).accepted
