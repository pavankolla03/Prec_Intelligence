# Project Intelligence Brief — Villa, Kokapet B (live) [SYNTHETIC]

> **SYNTHETIC DEMONSTRATION DATA.** Numbers show how the method works. They are not Hyderabad market data.

**As of** 2026-11-01 · engine 0.1.0 · forecast model `bayes-eac-1.0.0` · norms `precision-norms v1.0 (draft)` · data-quality score **90/100** · inputs SHA-256 `90ddffb480373c6b…`

## 1. Headline

| Metric | Value | Kind | Basis |
|---|---|---|---|
| Approved budget (BAC) | ₹1.31 Cr | ACTUAL | budget version ORIGINAL, approved 2026-03-01 |
| Contingency | ₹6.54 L (5.0%) | ACTUAL | approved with budget |
| Actual cost to date (AC) | ₹87.83 L | ACTUAL | cost ledger (invoices, RA bills, payroll) to as-of date |
| Earned value (EV) | ₹78.26 L (59.9% complete) | CALCULATED | Σ budget × physical % complete per cost code |
| Planned value (PV) | ₹93.59 L (71.6% planned) | CALCULATED | baseline budget phasing |
| CPI / SPI | 0.891 / 0.836 | CALCULATED | EV/AC, EV/PV |
| SPI(t) / schedule slip | 0.840 / -1.3 months | CALCULATED | earned schedule (Lipke) |
| EAC by CPI formula | ₹1.47 Cr | CALCULATED | AC + (BAC − EV)/CPI (historically a floor, not a forecast) |
| **Forecast final cost P10 / P50 / P90** | **₹1.45 Cr / ₹1.51 Cr / ₹1.57 Cr** | FORECAST | bayes-eac-1.0.0 |
| **P(final cost > approved budget)** | **>99%** | FORECAST | posterior distribution |
| P(final cost > budget + contingency) | >99% | FORECAST | posterior distribution |
| Forecast completion | 2027-03-01 (+37 d vs schedule baseline, +28 d vs contract date 2027-02-01) | FORECAST | CPM status update at data date 2026-11-01 |

**Why this forecast.** At 60% complete the project's CPI is 0.891. Back-tests of past projects at this stage show CPI-based forecasts err by about ±3.3% (log scale) with a systematic bias of +2.6%; comparable projects alone predict +17.6% ±7.2%. The forecast therefore puts 83% weight on current performance and 17% on history.

**Cross-check (bottom-up).** A Monte Carlo of the remaining work, using only comparable projects' cost-code history (partial pooling, correlation ρ = 0.35), gives P50 ₹1.50 Cr (P10–P90 ₹1.45 Cr–₹1.56 Cr). It ignores this project's own CPI, so a gap between the two views shows how far current performance departs from history.

## 2. Alerts (rules fired), ranked by severity and ₹ impact

| # | Rule | Severity | Subject | Impact | Finding and recommended action |
|---|---|---|---|---|---|
| 1 | COST-003 v1 | critical | project:P16 | ₹20.42 L | *critical: contingency likely exhausted.* Probability the final cost exceeds the approved budget is 100%; probability it also consumes the full contingency is 100% (P50 ₹1.51 Cr, P90 ₹1.57 Cr). Inform the owner now; prepare a budget revision with scope/cost options. |
| 2 | COST-002 v1 | high | project:P16 | ₹20.42 L | *high: CPI < 0.90.* CPI is 0.891 at 60% complete. Forecast final cost P50 ₹1.51 Cr vs approved ₹1.31 Cr. Largest overruns to date: 03.STEEL, 02.CONC, 01.SUB. Freeze discretionary scope, re-negotiate open packages, and review the cost-to-complete bottom-up. |
| 3 | PRC-002 v1 | high | invoice_line:INV-P16-STL-FE500D-05 | ₹3.71 L | *high: duplicate of material value.* Document INV-P16-STL-FE500D-05 from SUP-STL-2 (STL-FE500D, ₹3.71 L) appears 2 times. Hold payment of the duplicate, verify against the delivery challan and the accounts payable ledger (Tally voucher). |
| 4 | MAT-002 v1 | high | material:STL-FE500D | ₹3.62 L | *high: material quantity unaccounted.* 17.5% of STL-FE500D received (₹3.62 L) is not accounted for by issues or the stock count. 4,700 kg of it matches a suspected duplicate invoice (see PRC-002). Verify GRNs against weighbridge/delivery challans, recount stock, and check gate-pass records. |
| 5 | SCH-003 v1 | high | activity:A10 | ₹2.48 L | *high: completion slips 10+ days.* Internal plastering is critical and forecast 37 days late; completion moves 37 days. Affected next: Flooring & tiling, Doors & windows, Painting & finishes, External works, snagging & handover. Cheapest recovery found: Painting & finishes -6d, Internal plastering -8d, External works, snagging & handover -5d, Flooring & tiling -6d (25 days for ₹2.48 L; time-related site overheads saved ≈ ₹77,567). Compare with liquidated damages and client commitments before approving. |

**Watch list (14 medium/low alerts, grouped to avoid alert fatigue):**

| Rule | Severity | Subject | Impact | Finding |
|---|---|---|---|---|
| MAT-003 v1 | medium | material:STL-FE500D | ₹4.26 L | medium: material cash tied up |
| COST-001 v1 | medium | cost_code:03.STEEL | ₹2.88 L | medium: CPI < 0.95 |
| COST-001 v1 | medium | cost_code:02.CONC | ₹2.48 L | medium: CPI < 0.95 |
| COST-001 v1 | medium | cost_code:01.SUB | ₹1.48 L | medium: CPI < 0.95 |
| COST-001 v1 | medium | cost_code:04.MAS | ₹1.02 L | medium: CPI < 0.95 |
| MAT-001 v2 | medium | material:STL-FE500D | ₹61,762 | medium: above tolerance and worse than 3 in 4 past projects |
| MAT-001 v2 | medium | material:SND-MSAND | ₹27,022 | medium: above tolerance and worse than 3 in 4 past projects |
| MAT-001 v2 | medium | material:BRK-RED | ₹20,452 | medium: above tolerance and worse than 3 in 4 past projects |
| MAT-002 v1 | medium | material:CEM-OPC53 | ₹19,149 | medium: above 1% of receipts |
| PRC-001 v1 | medium | invoice_line:INV-P16-CEM-OPC53-07 | ₹5,862 | medium: price outlier |
| MAT-001 v2 | low | material:CEM-OPC53 | ₹17,758 | low: above tolerance |
| MAT-003 v1 | low | material:AGG-20 | ₹11,028 | low: surplus above 15% of remaining need |
| MAT-001 v2 | low | material:AGG-20 | ₹2,573 | low: above tolerance |
| DQ-001 v1 | low | project:P16 | — | low: minor data issues open |

31 rule evaluations were recorded with inputs and evidence hashes (rules.rule_evaluation).

## 3. Cost by cost code

| Code | Name | Budget | % done | EV | AC | CPI | Overrun to date | History (pooled) |
|---|---|---|---|---|---|---|---|---|
| 01.SUB | Substructure & foundations | ₹13.07 L | >99% | ₹13.07 L | ₹14.55 L | 0.90 | ₹1.48 L | +11.2% |
| 02.CONC | Superstructure concrete | ₹19.61 L | >99% | ₹19.61 L | ₹22.08 L | 0.89 | ₹2.48 L | +11.1% |
| 03.STEEL | Reinforcement steel | ₹18.30 L | >99% | ₹18.30 L | ₹21.18 L | 0.86 | ₹2.88 L | +15.3% |
| 04.MAS | Masonry | ₹9.15 L | 88% | ₹8.09 L | ₹9.12 L | 0.89 | ₹1.02 L | +12.7% |
| 05.PLAS | Plastering | ₹6.54 L | 46% | ₹3.00 L | ₹3.53 L | 0.85 | ₹52,972 | +11.0% |
| 06.FLR | Flooring & tiling | ₹11.76 L | 0% | ₹0 | ₹0 | n/a | ₹0 | +22.9% |
| 07.DW | Doors, windows & joinery | ₹9.15 L | 1% | ₹5,151 | ₹5,246 | 0.98 | ₹95 | +20.4% |
| 08.PLB | Plumbing & sanitary | ₹7.84 L | 45% | ₹3.52 L | ₹4.00 L | 0.88 | ₹48,039 | +12.4% |
| 09.ELE | Electrical | ₹9.15 L | 41% | ₹3.79 L | ₹3.78 L | 1.00 | -₹210 | +12.9% |
| 10.FIN | Painting & finishes | ₹7.84 L | 0% | ₹0 | ₹0 | n/a | ₹0 | +22.0% |
| 11.WPF | Waterproofing | ₹2.61 L | 70% | ₹1.84 L | ₹1.96 L | 0.94 | ₹12,013 | +9.6% |
| 12.EXT | External works | ₹5.23 L | 0% | ₹0 | ₹0 | n/a | ₹0 | +25.9% |
| 13.PRE | Preliminaries & site overheads | ₹10.46 L | 67% | ₹7.01 L | ₹7.58 L | 0.92 | ₹57,822 | +13.4% |

*History (pooled)* = comparable projects' final overrun for that code, shrunk toward the all-code mean (empirical Bayes); codes with few or noisy observations borrow more strength from the others.

## 4. Materials: should-have-used vs issued vs received vs in stock

| Material | Theoretical | Allowed | Issued | Wastage | Past P75 | Excess value | Received | Stock (count date) | Unaccounted | Surplus vs remaining need |
|---|---|---|---|---|---|---|---|---|---|---|
| AGG-20 | 142.5 m3 | 146.7 (+3.0%) | 148.3 | 4.1% | 8.5% | ₹2,573 | 155.0 | 6.7 (2026-11-01) | 0.0 = ₹16 | ₹11,028 |
| BRK-RED | 41,293.3 nos | 42,532.1 (+3.0%) | 44,631.5 | 8.1% | 5.7% | ₹20,452 | 51,000.0 | 6,349.2 (2026-11-01) | 19.3 = ₹188 | ₹8,034 |
| CEM-OPC53 | 76,140.7 kg | 77,663.5 (+2.0%) | 80,003.2 | 5.1% | 5.6% | ₹17,758 | 84,600.0 | 2,073.9 (2026-11-01) | 2,522.9 = ₹19,149 | — |
| SND-MSAND | 103.4 m3 | 108.5 (+5.0%) | 123.2 | 19.2% | 12.7% | ₹27,022 | 134.5 | 11.2 (2026-11-01) | 0.0 = ₹24 | — |
| STL-FE500D | 19,487.6 kg | 20,462.0 (+5.0%) | 21,263.8 | 9.1% | 3.8% | ₹61,762 | 26,800.0 | 835.8 (2026-11-01) | 4,700.4 = ₹3.62 L | ₹4.26 L |

Theoretical = executed quantities (site survey / RA bills) × consumption norms (CPWD DSR 2023 / IS 10067 based, status *draft*, kind ASSUMPTION until calibrated). Allowed adds the material tolerance (CPWD GCC 2023 Cl. 38 for cement and steel).

## 5. Schedule

Baseline finish day 328 (2027-01-23); forecast finish day 365 (2027-03-01) → **37 days late** against the schedule baseline. Critical path now: Internal plastering → Flooring & tiling → Painting & finishes → External works, snagging & handover.

| Activity | Baseline finish (day) | Forecast finish (day) | Delay (days) | Critical now | Total float |
|---|---|---|---|---|---|
| Mobilisation & excavation | 20 | 22 | 2 | done | — |
| Foundations: PCC, footings, pedestals | 50 | 56 | 6 | done | — |
| Plinth beam & backfilling | 65 | 73 | 8 | done | — |
| Ground-floor columns & slab | 95 | 106 | 11 | done | — |
| First-floor columns & slab | 123 | 138 | 15 | done | — |
| Second-floor columns & slab | 151 | 170 | 19 | done | — |
| Terrace slab & headroom | 171 | 192 | 21 | done | — |
| Masonry, all floors | 183 | 215 | 32 | done | — |
| Waterproofing: toilets & terrace | 186 | 210 | 24 | done | — |
| Concealed electrical & plumbing | 203 | 240 | 37 | done | — |
| External plastering | 218 | 257 | 39 | no | 48 |
| Internal plastering | 228 | 265 | 37 | yes | 0 |
| Doors & windows | 253 | 290 | 37 | no | 15 |
| Flooring & tiling | 268 | 305 | 37 | yes | 0 |
| Painting & finishes | 303 | 340 | 37 | yes | 0 |
| External works, snagging & handover | 328 | 365 | 37 | yes | 0 |

**Recovery options (time-cost crashing, cheapest effective day first):**

| Activity | Days bought back | ₹ per day | Cost |
|---|---|---|---|
| Painting & finishes | 6 | ₹7,000 | ₹42,000 |
| Internal plastering | 8 | ₹9,000 | ₹72,000 |
| External works, snagging & handover | 5 | ₹10,000 | ₹50,000 |
| Flooring & tiling | 6 | ₹14,000 | ₹84,000 |

Recovers 25 of 37 days for ₹2.48 L; time-related site overheads saved ≈ ₹77,567 (at ₹3,103/day). Full recovery is not possible with the listed crash options. Approve only after checking curing times, safety and liquidated-damages exposure.

## 6. Procurement plan (mixed-integer optimisation, solved offline)

Material **CEM-OPC53**, remaining allowable requirement ≈ 96 bags over 4 months; price trend -0.14%/month (CALCULATED from the price index).

| Supplier | M+1 | M+2 | M+3 | M+4 |
|---|---|---|---|---|
| SUP-CEM-3 | 0 | 0 | 0 | 0 |
| SUP-CEM-1 | 0 | 0 | 0 | 0 |
| SUP-CEM-2 | 74 | 0 | 0 | 0 |
| closing stock | 92 | 68 | 44 | 20 |

Optimised cost ₹29,432 vs buy-as-needed from the incumbent ₹33,903 → **saving ₹4,471**. Assumptions (ASSUMPTION): remaining requirement split evenly over remaining months; supplier capacity/MOQ/delivery-cost terms are illustrative; holding cost 1.5% of value per month; site storage 400 bags; safety stock 20 bags; price escalation -0.14%/month = log-linear trend of the last 12 months of the price index. A planner approves the plan: supplier quality, credit terms and site logistics are only partly in the model. On a single villa at 60% complete the stakes are small. The same model pays off at portfolio scale (several sites, apartment blocks, steel bought months ahead).

## 7. Price and invoice anomalies

| Document | Material | Supplier | Robust z | Excess paid |
|---|---|---|---|---|
| INV-P16-CEM-OPC53-07 | CEM-OPC53 | SUP-CEM-3 | 5.36 | ₹5,862 |

| Duplicate group | Supplier | Material | Amount | Records |
|---|---|---|---|---|
| INV-P16-STL-FE500D-05 | SUP-STL-2 | STL-FE500D | ₹3.71 L | 2 |

Rates are divided by the material price index before comparison, so a market-wide rise is not mistaken for overpricing.

## 8. Reference class (comparable past projects)

12 of 15 completed projects passed the comparability gates (structural system, contract scope); effective sample size n_eff = 6.8. Prior for log(final/budget): mean +0.163 (≈ +17.6% overrun), predictive SD 0.072.

| Project | Similarity | Weight | Final vs budget |
|---|---|---|---|
| P12 | 1.00 | 20% | +11.5% |
| P01 | 0.99 | 19% | +21.4% |
| P05 | 0.98 | 19% | +16.3% |
| P15 | 0.88 | 11% | +23.8% |
| P02 | 0.87 | 11% | +28.6% |
| P09 | 0.83 | 9% | +14.8% |
| P08 | 0.79 | 7% | +10.1% |
| P11 | 0.56 | 2% | +21.9% |
| P03 | 0.42 | 1% | +10.3% |
| P14 | 0.34 | 1% | +3.1% |
| P10 | 0.30 | 1% | +17.8% |
| P04 | 0.19 | 0% | +6.9% |

Excluded: P06 (structural_system differs (load_bearing vs rcc_frame)); P07 (contract_scope differs (labour_only vs turnkey)); P13 (contract_scope differs (labour_only vs turnkey)).

Caveats: (1) tails: the worst of 12 comparables exceeds the true P90 with probability only 72%, so P90 relies on a log-normal assumption.

## 9. How much to trust current CPI at each stage (back-test calibration)

| % complete | Projects | Bias of CPI forecast (log) | Error SD (log) |
|---|---|---|---|
| 10% | 12 | +0.029 | 0.067 |
| 20% | 12 | +0.025 | 0.056 |
| 30% | 12 | +0.022 | 0.042 |
| 40% | 12 | +0.026 | 0.038 |
| 50% | 12 | +0.026 | 0.036 |
| 60% | 12 | +0.026 | 0.033 |
| 70% | 12 | +0.025 | 0.028 |
| 80% | 12 | +0.020 | 0.020 |
| 90% | 12 | +0.012 | 0.020 |

Positive bias means the CPI formula under-forecast final cost at that stage. Error SD is non-increasing by construction.

## 10. Data quality

| Check | Severity | Entity | Message |
|---|---|---|---|
| DQ-DUP-DOC | error | SUP-STL-2/INV-P16-STL-FE500D-05 | document INV-P16-STL-FE500D-05 from SUP-STL-2 recorded 2 times for STL-FE500D |

## 11. Lineage and reproducibility

- Training projects for the forecast: P01, P02, P03, P04, P05, P06, P07, P08, P09, P10, P11, P12, P13, P14, P15 (all completed, excluding this project).
- Rules evaluated: COST-001 v1, COST-002 v1, COST-003 v1, DQ-001 v1, MAT-001 v2, MAT-002 v1, MAT-003 v1, PRC-001 v1, PRC-002 v1, SCH-003 v1.
- Inputs hash `90ddffb480373c6b86ee9ddce01dfbc9869a3b5c75869408ffeb69611e0596e8` → re-running with the same data and versions reproduces every number.
- No LLM, AI API, RAG or network call was used to produce this brief.
