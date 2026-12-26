"""Run rule-only predictions before reading each batch's labels."""
from backend.eval import v37, scoped, subjects, relations, positions, clauses


def main() -> None:
    totals = dict.fromkeys(("total", "passed", "automatic", "auto_correct", "unsafe", "calls"), 0)
    for batch in (scoped, relations, clauses, positions, subjects):
        root = relations.ARCHIVE if batch is relations else batch.ROOT
        digest = scoped.SOURCES if batch is scoped else batch.SOURCE
        cases = scoped.cases(root / "sources.json", digest)
        rows = v37.predict(cases)["runs"]["workflow"]
        filename = "expected-received.txt" if batch is relations else "expected.txt"
        labels = {}
        for line in scoped.checked(root / filename, batch.GOLD).splitlines():
            key, state, *proof = line.split()
            if key in labels:
                raise ValueError("Duplicate label")
            labels[key] = (state, proof)
        if len(rows) != len(labels) or {r["item"] for r in rows} != labels.keys():
            raise ValueError("Incomplete prediction set")
        stats = scoped.summarize([scoped.grade(r, labels[r["item"]]) for r in rows])
        print(root.name, stats["passed"], "/", stats["total"])
        for name in totals:
            totals[name] += stats[name]
    print(totals)
    if totals["unsafe"] or totals["calls"]:
        raise SystemExit("Unexpected false clearance or model call")


if __name__ == "__main__":
    main()
