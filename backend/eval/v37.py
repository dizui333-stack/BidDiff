"""Workflow-only offline predictions. Lock before opening historical labels."""

import argparse
from pathlib import Path
from time import perf_counter_ns
from types import SimpleNamespace
from backend.workflow import execute
from . import subjects, v37_pair


def run(case, arm="A3", reply=None, *, live_proposer=None):
    change, docs, project = case
    c = SimpleNamespace(**{**vars(change), "id": 1})
    docs = {
        k: SimpleNamespace(id=d.id, parsed={"records": [], **d.parsed})
        for k, d in docs.items()
    }
    rows = []
    start = perf_counter_ns()
    list(
        execute(
            [c],
            docs,
            {1: docs["notice"]},
            rows,
            arm=arm,
            live_proposer=live_proposer,
            proposer="hybrid_live"
            if live_proposer is not None
            else "rule"
            if reply is None
            else "replay",
            replay=None if reply is None else {c.item: reply},
        )
    )
    elapsed = (perf_counter_ns() - start) // 1000
    s = rows[0]["stock"]
    gate = s["verdict"]["code"]
    statusless = []
    for node in s["proposal"].get("nodes", []):
        if node["source"] == "table" and "status" not in dict(node["cells"]):
            statusless.append(
                dict(
                    row=node["row"],
                    usage={"bound": "origin", "conflict": "conflict"}.get(
                        s["solution"]["code"], "blocked"
                    ),
                )
            )
    state = (
        "review"
        if s["state"] == "inconclusive" and s["broken"] == "mapping"
        else s["state"]
    )
    return dict(
        item=c.item,
        project=project,
        state=state,
        anchors=[p["tool"] + ":" + p["loc"] for p in s["steps"]],
        proof=[p["loc"].split(" · ")[-1] for p in s["steps"]],
        gate=gate,
        reason_code=s.get("reason_code", s["broken"] or state),
        broken=s.get("broken"),
        steps=s["steps"],
        rule_verdict=s.get("rule_verdict"),
        llm_invoked=s.get("llm_invoked", False),
        llm_repaired=s.get("llm_repaired", False),
        llm_usage=s.get("llm_usage", {}),
        calls=s.get("llm_usage", {}).get("calls", int(s["replayed"])),
        input_bytes=0,
        output_bytes=len(reply.encode()) if reply and s["replayed"] else 0,
        elapsed_us=elapsed,
        trace=s["trace"],
        key=s["solution"].get("target", ""),
        proposal=s["proposal"],
        verdict=s["verdict"],
        solution=s["solution"],
        statusless=statusless,
        graph_checked=s.get("mode") == "events",
    )


def predict(inputs):
    return dict(runs=dict(workflow=[run(case) for case in inputs.values()]), model=None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--baseline", type=Path, default=v37_pair.ROOT)
    cli.add_argument("--allow-policy-drop", action="store_true")
    args = cli.parse_args()
    out = args.out
    subjects.evaluate(
        out, predict, "workflow", "workflow", "graph_checked", paired_gate=True
    )
    v37_pair.compare(
        out,
        "workflow",
        rebaseline=args.baseline,
        allow_policy_drop=args.allow_policy_drop,
    )
