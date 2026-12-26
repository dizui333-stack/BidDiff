# BidDiff

[![Offline CI](https://github.com/dizui333-stack/BidDiff/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/dizui333-stack/BidDiff/actions/workflows/ci.yml)

**Trace a changed requirement to the material that will actually ship.** BidDiff checks consistency across Chinese procurement records and returns the evidence chain behind each decision.

## Problem

A correction changes an item specification. The response assigns it to a cabinet, a later note reroutes it, and a stock sheet still lists the original part. Keyword search finds both cabinets. Which assignment is effective? A stale register or a proposed change can make a confident answer unsafe.

This repository packages the V3.9 verification engine and its offline evaluation path. It uses synthetic, parsed records. The desktop workbench, customer files and hosted inference runs are outside this release.

## Architecture

```mermaid
flowchart LR
  A[Notice change] --> B[Planner]
  B --> C[Authorized rows and headers]
  C --> D[Rule proposal]
  C -. optional .-> E[Quote proposal]
  D --> F[Independent verifier]
  E --> F
  C --> F
  F -->|verified| G[Event graph solver]
  F -->|unresolved| H[Human review]
  G --> I[Stock check and ordered evidence]
  G -->|conflict| H
```

- [Workflow](backend/workflow.py) routes the change through version-scoped reads. [Dispatch](backend/kernel/dispatch.py) keeps the evidence used to construct each proposal.
- [Grounding](backend/kernel/llm_proposer.py) locates quotes in receipts. The [guard](backend/kernel/guard.py) independently checks subjects, action scope, table headers and status. An approval phrase in a remarks column cannot stand in for the approval field.
- The [solver](backend/kernel/graph.py) resolves assignments and revocations. [Negative tests](tests/test_guard.py) cover stale records and attempts to bypass verification.

## Verified offline results

[Replay](replay.py) runs the rule path on five **previously seen synthetic batches**. Each batch is predicted before its labels are loaded. A pass requires both the correct state and the ordered evidence locations.

| Batch | Exact passes | Cases |
| --- | ---: | ---: |
| Development | 21 | 24 |
| V3.1 external | 19 | 24 |
| V3.3 | 32 | 36 |
| V3.4 | 36 | 36 |
| V3.5 | 28 | 48 |
| **Total** | **136** | **168** |

The system decided **82/168** cases automatically. All 82 matched the labels and evidence. The remaining 86 included review and unresolved outcomes. There were **0 false clearances** (predicted consistent when the label was different) and **0 model calls**. These are regression results on curated examples. They do not estimate production error rates.

## Quickstart

Use Python 3.12 in a fresh virtual environment. Install dependencies once from PyPI or a local wheelhouse. Run from the repository root.

```sh
python -m pip install -r requirements.txt
python replay.py
python -m pytest -q
```

The replay and tests need no credentials or hosted services. Pytest loads an [I/O guard](tools/offline_pytest.py) to reject external Python socket connections. The optional model adapter is exercised with test doubles. Do not enable live mode for offline evaluation.

For a focused review, run `python -m pytest -q tests/test_guard.py tests/test_llm_proposer.py`. CI also checks graph, guard and quote proposal types with mypy. See [CI](.github/workflows/ci.yml) for the exact commands.

## Fixture contract

Each [batch](fixtures/) contains notice, technical response, routing, deviation and stock rows. Project labels are synthetic identifiers and input digests reflect the public serialization. Expected files contain the item, state and evidence locations. The V3.4 replay fixture contains only request digests, row indices and cabinet choices. Keep fixture bytes unchanged when checking out on Windows.

[MIT license](LICENSE)
