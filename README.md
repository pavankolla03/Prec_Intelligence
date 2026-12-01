# Precision Intelligence

A construction cost, cash, sales and schedule intelligence engine for real-estate developers and cost consultants. It answers five kinds of question, for any project:
- **What will happen?** Forecast cost, cash position, fund need and handover date, each with a range.
- **Why?** The chain of drivers behind each forecast.
- **Has it happened before?** Similar past situations, found by pattern search.
- **What worked then?** The actions taken in those situations, with their outcomes and lessons.
- **What should we do now?** Ranked levers, each with its ₹ effect.

> All data in this repository is **synthetic**: generated, with planted effects, so every estimate can be checked against the truth. No client data is included.

## What is here

| Folder | What it is |
|---|---|
| [`03_engine/`](03_engine/README.md) | The deterministic reference engine (`pi_engine`). It covers earned value, critical path, Bayesian and reference-class cost forecasting, material reconciliation, a rules engine, Monte Carlo and procurement optimisation. Also in it:<ul><li>cash flow, fund flow and TVM;</li><li>MS Project (MSPDI) import;</li><li>read-only SQL sync;</li><li>the v0.3 intelligence modules (external-driver scenarios, pattern memory, sales time-to-sale model, statistical memory).</li></ul>Tests and demos are included. |
| [`mvp/`](mvp/README.md) | The MVP application: the engines behind an API and a web UI, with an LLM layer (OpenRouter) for questions in plain language. The LLM only routes questions and writes explanations. **Every number comes from the engines**, and a grounding check rejects answers that contain numbers no engine produced. |
| `scripts/` | Helper scripts, for example fetching the third-party reference repositories. |

## Quick start

```bash
cd 03_engine
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python numpy scipy sqlalchemy defusedxml pytest
.venv/bin/python -m pytest -q            # engine tests
.venv/bin/python demo_v03.py             # oil/war shock, pattern search, sales drivers → out/v03/intelligence_v03.md
```

See [`mvp/README.md`](mvp/README.md) to run the MVP (API and UI).

## Design principles

- **Numbers are computed, never generated.** Forecasts come from statistics, arithmetic and simulation, with validation built in (leave-one-project-out).
- **Explainable.** Every figure traces to its inputs and formula, with similar past cases as evidence.
- **Small-data honest.** About 15 projects support reference classes and case evidence, not project-level machine learning. Transaction-level data (units, bills, purchase rates) supports proper statistics.
- **Private by design.** Read-only access to source systems. No personal data is sent to any model.
