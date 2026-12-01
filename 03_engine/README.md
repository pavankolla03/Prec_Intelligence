# Precision Intelligence: reference engine (prototype v0.3.0)

A working proof that the core of Precision Intelligence can be built **without any LLM, AI API, RAG or
network call**. It uses engineering norms, earned value, critical path, robust statistics, Bayesian
updating, a decision-table rules engine, Monte Carlo and mixed-integer optimisation.
It runs fully offline on a laptop.

> All data in `data/synthetic/` is **synthetic**. It was generated to exercise the engine and is not
> Hyderabad market data. Real accuracy is known only after the back-test runs on the 15 real projects.

## Run it

```bash
cd 03_engine
uv venv --python 3.12 .venv && uv pip install --python .venv/bin/python numpy scipy sqlalchemy defusedxml pytest
.venv/bin/python demo.py                 # data -> analysis of live project P16 -> back-test -> reports
.venv/bin/python demo_v02.py             # v0.2: Precision's monthly cycle on a synthetic client MIS (SQL + MSP)
.venv/bin/python demo_v03.py             # v0.3: oil/war shock on budget, pattern search over past cases, sales drivers
.venv/bin/python -m pytest -q            # 68 tests
scripts/pg_roundtrip_test.sh             # throwaway PostgreSQL: schema + load + checks (needs initdb/psql)
```

Outputs land in `out/`:

| File | What it is |
|---|---|
| `intelligence_brief_P16.md` | The product output: forecast with P10/P50/P90, P(overrun), and ranked, explained alerts. Also cost by code, material reconciliation, schedule delay and recovery, a procurement plan, anomalies and lineage. |
| `backtest_report.md` | Leave-one-project-out validation against baselines (approved budget, CPI formula, reference class), with a bootstrap. |
| `rule_tests.md` | Embedded decision-table tests. A rule cannot be approved unless they pass. |
| `db/*.csv` | Snapshots, model registry, forecast ledger and rule evaluations in PostgreSQL layout. |
| `v02/monthly_cycle_PQ.md` | v0.2: the monthly cost-consulting cycle for synthetic Project Q: SQL sync, Budget–WO–Billed–Paid, findings, WO reconciliation, scheduling scenarios with TVM, fund requirement by sales velocity (with a collection-delay P10–P90 range), next-month incremental sync, and the statistical memory after the November close (merge = pooled, exact unlearning). |
| `v03/intelligence_v03.md` | v0.3 (D18): pass-through learned from purchase history; oil-only and war scenarios with P10/P50/P90; ranked levers; "has this happened before?" with action outcomes and takeaways; leave-one-project-out checks; the time-to-sale model on 5,760 flats, with tower diagnosis and design brief. |
| `v02/memory.json` | The statistical memory (D17 §6.2): sufficient statistics of collection delay per plan and receipt month. |
| `v02/mis/` | The synthetic client MIS (`precision_mis.db`, SQLite) and MSPDI XML plans (A sequential, B simultaneous, A status). |

## What is inside (`pi_engine/`)

| Module | Technique | Why it suits 15 projects |
|---|---|---|
| `units.py` | Deterministic unit normalisation (cum, sft, MT, brass, bags→kg, d²/162) | No data needed |
| `matching.py` | Rule- and fuzzy-matching of material text with hard spec constraints, plus a human review queue | Builds a proprietary alias dictionary over time |
| `norms.py` + `norms/*.toml` | Versioned consumption norms (CPWD DSR 2023, IS 10067, CPWD GCC Cl. 38 tolerances) | Engineering knowledge replaces training data |
| `materials.py` | Theoretical vs issued vs received vs stock; wastage, unaccounted, surplus | Pure arithmetic on actuals |
| `evm.py` | EVM (CPI, SPI, EAC, TCPI) and earned schedule (SPI(t), IEAC(t)) | Standard formulas |
| `cpm.py` | Critical path, status updating (actuals override logic), time-cost crashing | Deterministic |
| `reference_class.py` | Similarity-weighted reference class, comparability gates, Kish n_eff, order-statistic honesty | Designed for small n |
| `bayes.py` | Empirical-Bayes partial pooling; Bayesian EAC (reference-class prior + CPI evidence, back-test-calibrated) | Closed-form and auditable; borrows strength across projects |
| `montecarlo.py` | Correlated cost-to-complete simulation and variance contribution | Uses pooled parameters |
| `anomalies.py` | Modified z-score on index-normalised rates, duplicate invoices, EWMA charts | Works at transaction level (thousands of rows) |
| `rules.py` + `rules/*.toml` | Versioned decision tables (FIRST hit policy), AST-sandboxed expressions, embedded tests, evidence hashes | Expert knowledge is explicit and testable |
| `optimize.py` | Procurement MILP (supplier choice, MOQ, capacity, escalation vs holding cost), solved offline with HiGHS | Deterministic optimisation |
| `dq.py` | Data-quality checks and a 0–100 score that gates forecasts | — |
| `validation.py` | Leave-one-project-out, time-aware back-test; MAPE, bias, coverage, pinball, bootstrap | The only honest validation with grouped, repeated-measure data |
| `pipeline.py`, `report.py` | Orchestration and the explainable brief | — |
| `cashflow.py` (v0.2) | Payment logics (advance, RA cycle, credit days, retention), schedule-driven cash-out, CLP/OTP cash-in with catch-up demands, fund flow, fund input to a floor, minimum sales velocity, TVM (Precision's simple-to-end method + variants) | Arithmetic on contract terms and the MSP schedule |
| `msp.py` (v0.2) | MS Project MSPDI XML read/write (defusedxml), Text1/Text2 budget links, orphan report, conversion to CPM | Deterministic |
| `sql_source.py` + `mappings/*.toml` (v0.2) | Read-only incremental SQL sync (watermark or row hash, tombstones, schema-drift detection) through a declarative mapping; buyer PII is never mapped | Any SQLAlchemy database |
| `commitments.py` (v0.2) | Budget–WO–Billed–Paid, irregularities (WO above budget, duplicate bills), missed customer demands, WO billed-vs-physical reconciliation | Arithmetic and rules |
| `mis_synth.py` (v0.2) | Synthetic client MIS + MSP files with planted findings, and a next-month update | Test data only |
| `sql/schema_postgres.sql` | Canonical data model (70 tables; 16 added in v2.0): provenance, bitemporal mappings, append-only facts, immutable snapshots, forecast ledger, rules, hash-chained audit, RLS | Tested by `scripts/pg_roundtrip_test.sh` |

## Results on synthetic data (illustrative only)

From `out/backtest_report.md`, with 12 evaluable projects and 60 forecasts:

| Method | MAPE | Bias | P10–P90 coverage (target 80%) |
|---|---|---|---|
| Approved budget | 13.1% | −13.1% | 0% |
| CPI formula | 3.8% | −3.1% | 60% |
| Reference class | 6.4% | +0.9% | 92% |
| **Bayesian blend** | **2.9%** | **−0.5%** | **75%** |

The blend beat CPI-alone in 91% of bootstrap resamples, but the 90% CI of the difference crosses zero. With 12 projects it is "likely better", not proven. The product should speak with that level of honesty.

## v0.2 results on synthetic Project Q (illustrative only)

- **TVM parity:** the TVM method reproduces a client case-study figure to the rupee. That test uses a private fixture that is not in the public repository, so it is skipped there.
- **Findings:** the engine finds all planted issues:
  - WO-MEP-T2 is 8% above budget;
  - an uncertified duplicate RA bill;
  - five slab-5 demands never raised (₹0.81 Cr);
  - over-billing on WO-STR-T3 and WO-FIN-T2 (₹3.3 Cr each);
  - under-billing on WO-LIFT-T2.
- **Scenarios:** simultaneous building (B) shortens cash-out from 47 to 36 months and lowers TVM from ₹545 Cr to ₹518 Cr, but raises the peak deficit from ₹110 Cr to ₹186 Cr. This is the same trade-off the deck describes.
- **Incremental sync:** next month's sync re-reads only rows at or after each table's watermark. It finds 5 new bills, 7 payments, 20 updated receipts, 11 bookings and a V3 budget line, and records the deleted duplicate bill as a tombstone.

## Not in this prototype (see the blueprint, D06/D10)

FastAPI service, React UI, Keycloak SSO/MFA, ingestion adapters (Excel BOQ, Tally XML/JSON, XER via
MPXJ, IFC via IfcOpenShell), backups, packaging.

## v0.3 modules (D18, the intelligence layer on the firm's internal CCS system)

| Module | Technique | Why |
|---|---|---|
| `drivers.py` | Distributed-lag regression of purchase rates on Brent (with a non-oil control); shock propagation over the uncommitted exposure; Monte Carlo P10/P50/P90; levers (rate lock, forward-buy with storage cap, defer, price on unsold stock) | "Oil up because of a war: what happens and what do we do?" with Precision's own pass-through |
| `cases.py` | Case-based reasoning: weighted z-distance with consultant situation profiles; repeated-pattern counts; outcomes by action; takeaways; leave-one-project-out validation | "Has this happened before, and what worked?"; the answer is the past cases |
| `sales_drivers.py` | Discrete-time survival (logistic hazard) on all flats, with project effects; speed multipliers and price equivalents; slow-tower gap split (explained vs unexplained); leave-one-project-out C-index | "Why is this tower's 2BHK slow?", on thousands of flats, not 15 projects |
| `intel_synth.py` | Synthetic drivers, purchase rates, case base and flats with PLANTED effects | So every estimate can be checked against the truth |

