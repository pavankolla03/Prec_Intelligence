# Intelligence layer v0.3: three questions (Project P15, SYNTHETIC)

> All data is synthetic (`pi_engine/intel_synth.py`): it is not client data or any real project. The Brent path follows the broad shape of real history. The effects the engine must find are planted, so each estimate can be checked against the truth. No LLM, AI API or RAG is used.

## 1. "Oil rises because of a US–Iran conflict: what happens to our budget, and what do we do?"

### 1a. Pass-through learned from purchase history (Jan 2015 – Nov 2026)

Each material's monthly purchase-rate change is regressed on Brent's change at lags 0–2 months, with a control for its own non-oil factor. The long-run elasticity is the % change in the rate per 1% change in Brent.

| Material | Lag 0 | Lag 1 | Lag 2 | Long-run elasticity (±1 s.e.) | Planted | R² | Months |
|---|---:|---:|---:|---:|---:|---:|---:|
| steel | -0.003 | 0.092 | 0.065 | 0.155 ± 0.019 | 0.18 | 0.77 | 140 |
| cement | 0.002 | 0.065 | 0.041 | 0.107 ± 0.014 | 0.10 | 0.44 | 140 |
| bitumen | 0.576 | 0.204 | 0.031 | 0.811 ± 0.035 | 0.80 | 0.84 | 140 |
| diesel | 0.344 | 0.007 | 0.010 | 0.362 ± 0.017 | 0.35 | 0.86 | 140 |

### 1b. Two scenarios on P15's remaining materials (Dec 2026 – Jun 2028)

Remaining spend on these four materials at today's rates: ₹23.51 Cr. Steel has 40% locked at a fixed rate until Mar 2027 (rate contract). The baseline is flat rates (an assumption).

- **A. Oil only:** Brent +30% from Jan 2027, held 6 months, fading over 4.
- **B. War:** A, plus steel's raw materials (coking coal, freight) +15% over the same window.

| Scenario | P10 | P50 | P90 | P50 as % of remaining material spend |
|---|---:|---:|---:|---:|
| A · oil only | ₹34.8 L | ₹57.5 L | ₹81.2 L | 2.4% |
| B · war (oil + steel inputs) | ₹73.3 L | ₹121.9 L | ₹173.5 L | 5.2% |

| Material (scenario B) | P10 | P50 | P90 |
|---|---:|---:|---:|
| steel | ₹54.7 L | ₹91.0 L | ₹130.2 L |
| cement | ₹5.2 L | ₹8.8 L | ₹12.8 L |
| bitumen | ₹2.2 L | ₹3.7 L | ₹5.3 L |
| diesel | ₹10.9 L | ₹18.2 L | ₹25.8 L |

When it lands (scenario B, point estimate): 2027 Q1 ₹30.6 L; 2027 Q2 ₹53.8 L; 2027 Q3 ₹31.5 L; 2027 Q4 ₹6.8 L.

Reading: an oil shock reaches building cost mainly through diesel, bitumen and freight. Steel responds more to its own raw materials, which a war also moves, so scenario B is the one to plan for.

### 1c. What can we do? Levers ranked by expected (P50) net effect, scenario B

| Lever | Net effect | Working |
|---|---:|---|
| Rate contract on steel, next 9 months, at a 2% premium | ₹75.3 L | avoids ₹90.0 L, premium ₹14.7 L |
| Forward-buy steel for the next 3 months in January (site storage cap 300 MT) | ₹18.9 L | 216 MT; avoided rise ₹22.0 L, carry and handling ₹3.2 L |
| Defer bitumen road works by 3 months | −₹2.3 L | impact ₹3.7 L → ₹0.0 L, minus delay cost ₹6.0 L |

- **Recover through pricing instead:** a 0.44% rise on P15's 167 unsold flats (₹279.93 Cr) would recover the P50 cost. The sales model (section 3) says this slows bookings to 98.9% of the current pace, a small but real trade-off.
- A negative net effect means the lever costs more than it saves: the engine recommends against it.

## 2. "Has this happened before? What did we do, and what worked?"

P15's situation entering scenario B: 45% complete, steel +12% and Brent +30% over 3 months, sales at 55% of plan, collections 58 days.

**Repeated?** Yes: 10 similar steel-spike episodes in 7 past projects (P02, P03, P08, P10, P11, P12, P13), similarity ≥ 0.55.

| Past case | Action taken | Outcome (cost change, % of remaining budget) | Similarity | Matches on | Differs on |
|---|---|---:|---:|---|---|
| P03 2017-03 | no action | +0.71 | 0.73 | steel_3m, brent_3m, stage | — |
| P10 2019-07 | forward-buy steel | -0.16 | 0.71 | stage, steel_3m, brent_3m | — |
| P13 2020-05 | forward-buy steel | -0.29 | 0.66 | brent_3m, steel_3m, stage | — |
| P11 2019-08 | rate contract | -0.04 | 0.64 | stage, steel_3m | brent_3m |
| P13 2020-06 | rate contract | +0.01 | 0.64 | brent_3m, steel_3m, stage | — |
| P13 2020-02 | no action | +0.44 | 0.62 | steel_3m, stage, brent_3m | — |
| P08 2018-01 | no action | +0.48 | 0.61 | brent_3m, stage, steel_3m | — |
| P02 2016-07 | rate contract | -0.05 | 0.58 | steel_3m, brent_3m, stage | — |

| What we did | Cases | Median outcome | Range | Takeaway recorded (closest case) |
|---|---:|---:|---|---|
| forward-buy steel | 2 | -0.23 | -0.29 to -0.16 | Buy only the next 2–3 months of slab steel; beyond that, storage, theft and rust losses ate the gain. (P10 2019-07) |
| rate contract | 3 | -0.04 | -0.05 to +0.01 | A 6-month rate contract at a small premium capped the risk; the vendor honoured it because the PO quantity was firm. (P11 2019-08) |
| no action | 3 | +0.48 | +0.44 to +0.71 | Waiting for prices to fall cost more than any hedge; structure-stage steel is not deferrable. (P03 2017-03) |

The same situation also matches past **sales slowdowns** (sales at 55% of plan with slow collections):

| What we did | Cases | Median outcome (% change in bookings) | Takeaway recorded |
|---|---:|---:|---|
| no action | 3 | +4.9 | Bookings did not recover on their own; the fund gap had to be bridged with promoter funds. |
| price revision | 3 | +36.3 | A targeted 3% revision on slow stacks restored bookings within two months; a blanket cut gave away margin on units that were selling. |

### Is the pattern search trustworthy? Leave-one-project-out check

Each past case's outcome is predicted from the 3 most similar same-action cases in *other* projects, and compared with the plain same-action average.

| Pattern | Cases | Error reduction, equal weights | Error reduction, consultant profile | Cases predicted better (profile) |
|---|---:|---:|---:|---:|
| sales-slowdown | 41 | -6% | +25% | 56% |
| slab-cycle-slip | 40 | +17% | +33% | 72% |
| steel-spike | 33 | +1% | +3% | 58% |

Reading: similarity search helps only when it compares the features that matter for that pattern. Consultant-set situation profiles do that; equal weights let irrelevant features drown the signal. Where the check shows little gain (steel spikes here), the engine shows the cases as evidence but does not claim a sharper prediction.

## 3. "Why is Tower T3's 2BHK selling slowly, and what would fix it?"

Time-to-sale model on 5,760 flats of 15 projects (76,063 flat-months on sale, 5,065 bookings), with a project effect for market and timing.

| Attribute | Booking speed × (95% interval) | Price equivalent | Planted |
|---|---:|---:|---:|
| East-facing (vs south) | 1.60 (1.48–1.74) | +19.5% | 1.57 |
| North-facing (vs south) | 1.27 (1.17–1.38) | +9.5% | 1.28 |
| West-facing (vs south) | 0.73 (0.67–0.80) | -11.1% | 0.70 |
| Corner flat | 1.25 (1.16–1.34) | +8.8% | 1.22 |
| Bedroom width (+1 ft) | 1.21 (1.15–1.26) | +7.3% | 1.20 |
| Cross-ventilation (windows on two sides) | 1.21 (1.14–1.28) | +7.6% | 1.16 |
| Park / open view | 1.32 (1.23–1.41) | +11.0% | 1.28 |
| Road-facing view | 0.95 (0.88–1.02) | -2.0% | 0.90 |
| Floor (+1, up to 10th) | 1.04 (1.03–1.05) | +1.4% | 1.04 |
| Price +10% (vs similar flats) | 0.78 (0.72–0.83) | — | 0.79 |
| 3BHK (vs 2BHK) | 0.94 (0.86–1.03) | -2.2% | 0.90 |

Price equivalent: the price change with the same effect on booking speed. For example, an east-facing flat sells like a south-facing one priced that much lower.

**Diagnosis.** P15 T3 2BHK (96 flats) books at **54%** of the pace of 2BHKs in T1–T2 (192 flats). Split of the gap:

- **Explained by the flats' attributes: × 0.65**

| Attribute | T3 2BHK | T1–T2 2BHK | Effect on speed |
|---|---:|---:|---:|
| Bedroom width (+1 ft) | -0.98 | 0.02 | × 0.83 |
| East-facing (vs south) | 0.00 | 0.30 | × 0.87 |
| West-facing (vs south) | 0.53 | 0.18 | × 0.90 |
| North-facing (vs south) | 0.25 | 0.27 | × 1.00 |

- **Not explained by attributes: × 0.81** (planted: × 0.74). Something outside the flat is holding T3 back. Check: lost-lead reasons, site-visit conversion for T3 vs T1–T2, approach and view from T3, the show flat and broker coverage. These are the CRM fields the engine needs (D18 §6).

**What would fix it (estimates, not promises):**
- Price alone is an expensive fix: a cut of about **21%** on all T3 2BHKs would be needed to match T1–T2's pace. Target the west-facing, narrow-bedroom stacks first, not the whole tower (the recorded takeaway from past slowdowns says the same), and find the unexplained cause before cutting further.
- Design brief for the next project, from the price equivalents above:
  - bedrooms at least 11 ft wide;
  - avoid west-facing 2BHK stacks, or plan them as 3BHK or price them lower from launch;
  - cross-ventilation in every 2BHK.

### Is the sales model trustworthy? Leave-one-project-out check

Concordance (C-index) of the attribute score on each held-out project: mean **0.60**, lowest 0.56. 0.5 = no better than chance; 1 = perfect ordering of which flats sell first.

