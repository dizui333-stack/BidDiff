"""Replace multi-record binding, retaining the frozen single-record fast path."""

import argparse
from dataclasses import asdict
from pathlib import Path
from . import relations, subjects, v37_pair
from .scoped import Case, Row
from backend.kernel.audit import load_task
from backend.kernel import columns
from backend.kernel.bindings import Plan, Policy, assess
from backend.kernel.rule_proposer import RuleProposer


def predict(inputs: dict[str, Case]) -> Row:
    base = subjects.predict_tables(inputs)["runs"]["tables"]
    rows = []
    plan = Plan(Policy(event_graph=True))
    for old in base:
        item = old["item"]
        case = inputs[item]
        _, catalog = load_task(*case[:2])
        ev = columns.read_columns(catalog, item)
        if len(ev) < 2 or old["subject_scope"]["route"] == "single":
            rows.append(dict(old, graph_checked=False))
            continue
        checked = assess(item, ev, plan)
        row = relations.run(case, plan=plan)
        row.update(
            graph_checked=True,
            gate=checked.code,
            proposal=asdict(RuleProposer().propose(item, ev)),
        )
        rows.append(row)
    return dict(runs=dict(tables=base, graph=rows), model=None)


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    out = cli.parse_args().out
    subjects.evaluate(out, predict, "tables", "graph", "graph_checked")
    v37_pair.compare(out, "graph")
