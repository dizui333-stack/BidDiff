"""Score only after predictions are written. Compare by batch and item."""

import argparse
from hashlib import sha256
import json
from pathlib import Path
from . import subjects, relations

ROOT = Path("scratch/v37-baseline-01")
BATCHES = ("v35", "v34", "v33", "external", "development")


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


def compare(out, arm, *, statusless_policy=False, rebaseline=None, allow_policy_drop=False):
    baseline_root = Path(rebaseline) if rebaseline else ROOT
    base = arm == "tables"
    if not base:
        verified = set()
        for line in (baseline_root / "SHA256SUMS").read_text().splitlines():
            value, name = line.split()
            if digest(baseline_root / name) != value:
                raise ValueError(name)
            verified.add(name)
        name = "baseline.json" if "baseline.json" in verified else "paired.json"
        if name not in verified:
            raise ValueError("unlocked baseline")
        locked = json.loads((baseline_root / name).read_bytes())
    scores = {}
    failed = False
    for batch in BATCHES:

        def read(folder, key):
            report = json.loads((folder / f"{batch}-result.json").read_bytes())
            if report["lock"] != digest(folder / f"{batch}-predictions.json"):
                raise ValueError("prediction digest")
            return report["arms"][key]

        before = (
            read(Path("scratch/v36-tables-07"), "tables") if base else locked[batch]
        )
        after = read(out, arm)

        def pairs(group):
            return {r["item"]: r for r in group["rows"]}

        a, b = pairs(before), pairs(after)
        if a.keys() != b.keys() or len(b) != after["total"]:
            raise ValueError("unpaired")
        gains = sorted(i for i in b if b[i]["passed"] and not a[i]["passed"])
        losses = sorted(i for i in a if a[i]["passed"] and not b[i]["passed"])
        print(batch, after["passed"], gains, losses, after["unsafe"])
        if after["unsafe"]:
            raise SystemExit("STOP unsafe")
        scores[batch] = dict(after, gains=gains, losses=losses)
        failed |= bool(losses or (base and gains))
    relations.save(out / ("baseline.json" if base else "paired.json"), scores)
    with (out / "SHA256SUMS").open("x", encoding="ascii") as f:
        for file in sorted(out.glob("*.json")):
            print(digest(file), file.name, file=f)
    if failed and not allow_policy_drop:
        raise SystemExit("paired regression")


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    subjects.evaluate(
        args.out, subjects.predict_tables, "actions", "tables", "table_checked"
    )
    compare(args.out, "tables")
