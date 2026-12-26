import json
from hashlib import sha256
import httpx
import pytest
from backend.eval import v37, v38_live as lab, scoped
from backend.kernel.audit import Span
from backend.kernel.graph import solve
from backend.kernel.guard import check
from backend.kernel.llm_proposer import (
    LLMProposer,
    PROMPT,
    ground_with_error,
    OpenAICompatClient,
    Halt,
    ground_proposal,
    packed,
)
from backend.kernel.relations import Evidence
from backend.workflow import execute


def evidence(text, header=None):
    return Evidence(
        Span(1, "tech", "T1", text, 0),
        Span(1, "tech", "H", header, 1) if header else None,
    )


def node(text):
    return dict(
        kind="assign",
        row=0,
        item="71",
        cabinet="K-1",
        scope_quote=text,
        action_quote="由",
        source="text",
    )


def edge(text):
    return dict(
        kind="supersede",
        row=1,
        item="71",
        old="K-1",
        new="K-2",
        revoke_quote="撤销",
        effect_quote="改由",
        scope_quote=text,
        sequence="",
        reference="",
    )


BASE = "采购项 71 由柜位 K-1 供货。"


def solved(ev, nodes, edges=()):
    graph = ground_proposal("71", ev, packed(dict(nodes=nodes, edges=edges)))
    assert graph
    verdict = check("71", ev, graph)
    assert verdict.accepted, verdict
    return solve(verdict.graph).target


def test_table_chain_and_unicode():
    text = "71 | K-1 | 已生效"
    n = dict(
        node(text),
        source="table",
        action_quote="已生效",
        cells=[["item", "71"], ["target", "K-1"], ["status", "已生效"]],
    )
    ev = (evidence(text, "采购项 | 柜位 | 状态"),)
    assert solved(ev, [n]) == "K-1"
    change = "撤销采购项 71 原柜位 K-1，改由柜位 K-2 供货。"
    assert solved(ev + (evidence(change),), [n], [edge(change)]) == "K-2"
    assert solved((evidence("📌" + BASE),), [node("📌" + BASE)]) == "K-1"


def test_fictional_examples_round_trip():
    chunks = PROMPT.split("输入回执：\n")[1:]
    assert len(chunks) == 3
    for chunk, expected in zip(chunks, ("bound", "bound", "conflict"), strict=True):
        raw = json.loads(chunk.split("输出示例：\n")[1].splitlines()[0])
        item = raw["nodes"][0]["item"]
        rows = json.loads(chunk.splitlines()[0])
        ev = tuple(evidence(row["text"], row.get("header")) for row in rows)
        graph, reason = ground_with_error(item, ev, raw)
        assert graph and not reason
        v = check(item, ev, graph)
        assert v.accepted and solve(v.graph).code == expected


def test_specific_feedback_reaches_retry_and_stock(tmp_path):
    case, replies = lab.mock_case()
    bad = json.loads(replies[-1])
    bad["nodes"][0]["kind"] = "row"
    del bad["nodes"][0]["row"]
    path = tmp_path / "trace.jsonl"
    client = lab.mock_client([packed(bad), replies[-1]])
    row = v37.run(case, live_proposer=LLMProposer(client, log_path=path))
    assert row["llm_repaired"] and row["gate"] == "ok" and row["state"] == "consistent"
    assert row["proof"] == ["N1", "T1", "S2", "S10"] and client.calls == 2
    first, second = map(json.loads, path.read_text(encoding="utf8").splitlines())
    feedback = json.loads(second["request"]["messages"][-1]["content"])
    assert (
        feedback
        == first["verdict"]
        == dict(
            code="span",
            reason="nodes[0].kind='row' invalid; allowed: assign, register, approve_register, pending, excluded, cite",
        )
    )
    assert second["graph"]["nodes"][0]["kind"] == "assign"


def test_field_diagnostics():
    ev = (evidence(BASE), evidence("采购项 71 撤销 K-1，撤销后改由 K-2。"))

    def error(n, edges=None):
        graph, why = ground_with_error("71", ev, dict(nodes=[n], edges=edges or []))
        assert graph is None
        return why

    n = node(BASE)
    assert "nodes[0].scope_quote not found verbatim in row 0" in error(
        dict(n, scope_quote="missing")
    )
    assert "nodes[0].row" in error(dict(n, row=True))
    assert "nodes[0].kind" in error(dict(n, kind="revoke"))
    change = edge(ev[1].span.text)
    assert "edges[0].revoke_quote matched 2 times in row 1" in error(n, [change])
    assert "edges[0].new" in error(n, [dict(change, kind="revoke")])
    graph, why = ground_with_error(
        "71", ev, dict(nodes=[n], edges=[dict(change, occurrences={"revoke_quote": 1})])
    )
    assert graph and not why
    table = (evidence("71 | K-1", "采购项 | 柜位"),)
    assert (
        "table row 0 requires"
        in ground_with_error("71", table, dict(nodes=[n], edges=[]))[1]
    )


@pytest.mark.parametrize("model", ["deepseek-chat", "deepseek-flash"])
def test_model_wire_and_output_cap(model):
    sent = []

    def send(req):
        sent.append(json.loads(req.content))
        body = lab.response("{}")
        body["usage"]["completion_tokens"] = 1535 + len(sent)
        return httpx.Response(200, json=body)

    client = OpenAICompatClient(
        "offline-only", model=model, transport=httpx.MockTransport(send)
    )
    assert client.request([]) == "{}"
    assert sent[0]["model"] == model and sent[0]["max_tokens"] == 1536
    if model == "deepseek-flash":
        assert sent[0]["thinking"] == {"type": "disabled"}
    else:
        assert "thinking" not in sent[0]
    with pytest.raises(Halt):
        client.request([])


def test_missing_row_and_untrusted_fields_are_not_echoed():
    n = node(BASE)
    del n["row"]
    ev = (evidence(BASE),)
    assert (
        "nodes[0].row missing"
        in ground_with_error("71", ev, dict(nodes=[n], edges=[]))[1]
    )
    for patch in (
        {"kind": "injected"},
        {"injected": True},
        {"scope_quote": "injected"},
    ):
        g, why = ground_with_error(
            "71", ev, dict(nodes=[dict(node(BASE), **patch)], edges=[])
        )
        assert g is None and "injected" not in why


def test_occurrence_and_duplicate_keys():
    text = BASE + BASE
    raw = dict(nodes=[node(BASE)], edges=[])
    ev = (evidence(text),)
    assert ground_proposal("71", ev, raw) is None
    raw["nodes"][0]["occurrences"] = dict.fromkeys(
        ("item", "cabinet", "scope_quote", "action_quote"), 2
    )
    assert ground_proposal("71", ev, raw).nodes[0].scope_span == (len(BASE), len(text))
    assert ground_proposal("71", ev, '{"nodes":[],"nodes":[],"edges":[]}') is None


@pytest.mark.parametrize(
    "patch",
    [
        {"source": "human"},
        {"extra": 1},
        {"action_quote": False},
        {"row": True},
        {"scope_quote": "missing"},
        {"occurrences": {"item": True}},
        {"occurrences": {"extra": 1}},
        {"cabinet": "K-9"},
    ],
)
def test_strict_schema(patch):
    assert (
        ground_proposal(
            "71", (evidence(BASE),), dict(nodes=[dict(node(BASE), **patch)], edges=[])
        )
        is None
    )


def test_retry_replay_and_budget(tmp_path):
    summary = lab.run_mock(tmp_path / "probe")
    assert (
        summary["unsafe"] == 0
        and summary["calls"] == 3
        and summary["blocked"] == "pending"
    )
    path = tmp_path / "probe" / "trace.jsonl"
    first, second, third = map(json.loads, path.read_text(encoding="utf8").splitlines())
    assert first["verdict"]["code"] == "coverage" and first["retry"]
    assert second["attempt"] == 1 and second["verdict"]["code"] == "ok"
    assert third["verdict"]["code"] == "pending" and not third["retry"]
    assert "offline-fixture" not in path.read_text(encoding="utf8")
    assert json.loads(second["request"]["messages"][-1]["content"]) == first["verdict"]
    assert (
        second["prompt_sha256"]
        == sha256(packed(second["request"]["messages"]).encode()).hexdigest()
    )
    assert second["estimated_micro"] == 200
    rows = json.loads((path.parent / "results.json").read_bytes())
    assert (
        rows[0]["llm_usage"]["tokens_in"] == 40
        and rows[0]["rule_verdict"]["code"] == "coverage"
    )
    assert rows[1]["llm_usage"]["tokens_in"] == 20


def test_revoke_veto(tmp_path):
    text = "拟撤销采购项 71 原柜位 K-1，改由柜位 K-2 供货。"
    ev = (evidence(BASE), evidence(text))
    client = lab.mock_client([packed(dict(nodes=[node(BASE)], edges=[edge(text)]))])
    graph = LLMProposer(client, log_path=tmp_path / "log").propose("71", ev)
    assert check("71", ev, graph).code == "revoke_modal"
    assert client.calls == 1


@pytest.mark.parametrize(
    "failure",
    ["timeout", "500", "usage", "cost", "boolean", "redirect", "bad_json", "finish"],
)
def test_permanent_stop(failure, tmp_path):
    def send(request):
        assert request.extensions["timeout"]["read"] == 45
        data = json.loads(request.content)
        assert (
            data["max_tokens"] == 1536
            and data["temperature"] == 0
            and data["response_format"] == {"type": "json_object"}
        )
        assert data["thinking"] == {"type": "disabled"}
        if failure == "timeout":
            raise httpx.ReadTimeout("dummy-secret")
        if failure == "500":
            return httpx.Response(500, text="dummy-secret")
        if failure == "redirect":
            return httpx.Response(302, headers={"Location": "https://example.invalid/"})
        if failure == "bad_json":
            return httpx.Response(200, text="dummy-secret")
        reply = lab.response("{}")
        if failure == "usage":
            del reply["usage"]
        if failure == "boolean":
            reply["usage"]["prompt_tokens"] = True
        if failure == "cost":
            reply["usage"]["prompt_tokens"] = 20000
        if failure == "finish":
            reply["choices"][0]["finish_reason"] = "length"
        return httpx.Response(200, json=reply)

    client = OpenAICompatClient("dummy-secret", transport=httpx.MockTransport(send))
    path = tmp_path / "log"
    with pytest.raises(Halt) as exc:
        LLMProposer(client, log_path=path).propose("71", (evidence(BASE),))
    with pytest.raises(Halt):
        client.request([])
    assert client.calls == 1 and "dummy-secret" not in str(exc.value) + path.read_text(
        encoding="utf8"
    )


def test_budget_and_alternate_model():
    for limits in (dict(max_calls=61), dict(limit_micro=2000001)):
        with pytest.raises(Halt):
            lab.mock_client([], **limits)

    def send(request):
        assert "thinking" not in json.loads(request.content)
        return httpx.Response(200, json=lab.response("{}"))

    for limits in (dict(max_calls=1), dict(limit_micro=30000)):
        client = OpenAICompatClient(
            "fixture-token",
            model="deepseek-chat",
            transport=httpx.MockTransport(send),
            **limits,
        )
        assert client.request([]) == "{}"
        with pytest.raises(Halt):
            client.request([])
        assert client.calls == 1


def test_hybrid_requires_injection_and_skips_resolved(tmp_path):
    with pytest.raises(PermissionError):
        list(execute([], {}, {}, [], proposer="hybrid_live"))
    p = LLMProposer(lab.mock_client([]), log_path=tmp_path / "none")
    for i in ("810", "834"):
        row = v37.run(scoped.cases()[i], live_proposer=p)
        assert not row["llm_invoked"] and row["rule_verdict"] == row["verdict"]
    assert p.client.calls == 0


def test_paired_mock_locks_before_scoring(tmp_path, monkeypatch):
    out = tmp_path / "paired"
    original = scoped.checked

    def checked(path, digest):
        if path.name == "expected.txt":
            assert (out / "lock.json").exists()
        return original(path, digest)

    monkeypatch.setattr(scoped, "checked", checked)
    stats = lab.paired(out, lab.mock_client(["{}"] * 40))
    assert stats["unsafe"] == 0
    runs = json.loads((out / "predictions.json").read_bytes())["runs"]
    assert len(runs["B1"]) == len(runs["B3"]) == 20
    assert all(r["llm_invoked"] for r in runs["B3"])


def test_stop_on_unsafe(tmp_path, monkeypatch):
    monkeypatch.setattr(scoped, "checked", lambda *_: "000 review N1")
    lock = lab.relations.save(
        tmp_path / "predictions.json",
        dict(runs=dict(B1=[dict(item="000", state="consistent", proof=["N1"])])),
    )
    with pytest.raises(Halt):
        lab.score(tmp_path, lock)
    assert (tmp_path / "STOP.json").exists() and not (tmp_path / "result.json").exists()


def test_replay_binds_receipts_and_recomputes_graph(tmp_path):
    lab.run_mock(tmp_path / "probe")
    path = tmp_path / "probe" / "trace.jsonl"
    case, _ = lab.mock_case()
    assert lab.replay(path, case)["state"] == "consistent"
    with pytest.raises(ValueError, match="receipt mismatch"):
        lab.replay(path, scoped.cases()["810"])
    entries = [
        json.loads(line) for line in path.read_text(encoding="utf8").splitlines()
    ]
    entries[1]["graph"]["nodes"][0]["cabinet"] = "forged"
    tampered = tmp_path / "tampered"
    tampered.write_text("\n".join(map(packed, entries)), encoding="utf8")
    with pytest.raises(ValueError, match="graph mismatch"):
        lab.replay(tampered, case)


def test_quote_repair_is_bounded(tmp_path):
    client = lab.mock_client(["not json", "not json", "{}"])
    assert (
        LLMProposer(client, log_path=tmp_path / "trace").propose(
            "71", (evidence(BASE),)
        )
        is None
    )
    assert client.calls == 2


def test_structural_conversion_regressions():
    from backend.eval import subjects, clauses

    for cases, items in [
        (scoped.cases(), ["822", "832"]),
        (
            scoped.cases(subjects.ROOT / "sources.json", subjects.SOURCE),
            ["31940204", "3194031", "47210809", "4721088"],
        ),
        (
            scoped.cases(clauses.ROOT / "sources.json", clauses.SOURCE),
            ["2431", "6369", "8549"],
        ),
        (
            scoped.cases(lab.relations.ARCHIVE / "sources.json", lab.relations.SOURCE),
            ["3130", "7423"],
        ),
    ]:
        for item in items:
            row = v37.run(cases[item])
            assert row["graph_checked"] and row["gate"] == "ok"
            assert (
                row["solution"]["code"] == "bound"
                and row["steps"][-1]["tool"] == "legend"
            )
    for item in ("812", "831"):
        row = v37.run(scoped.cases()[item])
        assert row["broken"] == "mapping" and row["gate"] == "coverage"


def test_table_cell_grounding_does_not_collide_with_item_digits():
    ev = (evidence("1 | 4721158 | AC-55 | 已核准生效", "序号 | 采购项 | 柜位 | 状态"),)
    n = dict(
        kind="assign",
        row=0,
        item="4721158",
        cabinet="AC-55",
        scope_quote="1 | 4721158 | AC-55 | 已核准生效",
        action_quote="已核准生效",
        source="table",
        cells=[
            ["序号", "1"],
            ["item", "4721158"],
            ["target", "AC-55"],
            ["status", "已核准生效"],
        ],
    )
    graph, why = ground_with_error("4721158", ev, dict(nodes=[n], edges=[]))
    assert graph is not None and not why
    verdict = check("4721158", ev, graph)
    assert verdict.accepted and solve(verdict.graph).target == "AC-55"
