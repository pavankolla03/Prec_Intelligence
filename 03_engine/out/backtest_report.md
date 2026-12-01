# Leave-one-project-out back-test of final-cost forecasts

> **SYNTHETIC DEMONSTRATION DATA.** Numbers show how the method works. They are not Hyderabad market data.

**What this shows.** The harness that any forecasting method must pass before it reaches a client. Each fold holds out one completed project, re-fits the reference-class prior and the CPI-error calibration on the others, then forecasts the held-out project at fixed % complete checkpoints using only data available at that point.

**What it does not show.** That the method will be this accurate on real Hyderabad projects. The data here is synthetic, generated from a stated model. Real accuracy is only known after running this same harness on the 15 real projects.

Projects evaluated: 12 (P01, P02, P03, P04, P05, P08, P09, P10, P11, P12, P14, P15). Skipped: P06 (fewer than 2 comparable projects after comparability gates); P07 (fewer than 2 comparable projects after comparability gates); P13 (fewer than 2 comparable projects after comparability gates).

## Overall (all checkpoints)

| Method | n | MAPE of P50 | Median APE | Bias | P10–P90 coverage (target 80%) | Mean width (× budget) | Pinball loss |
|---|---|---|---|---|---|---|---|
| approved_budget | 60 | 13.1% | 13.5% | -13.1% | 0% | 0.000 | 0.0777 |
| cpi_eac | 60 | 3.8% | 4.0% | -3.1% | 60% | 0.107 | 0.0132 |
| reference_class | 60 | 6.4% | 6.8% | +0.9% | 92% | 0.296 | 0.0221 |
| bayes_blend | 60 | 2.9% | 2.8% | -0.5% | 75% | 0.100 | 0.0098 |

## By stage

| Checkpoint | Method | n | MAPE | Bias | Coverage | Width |
|---|---|---|---|---|---|---|
| 20% | approved_budget | 12 | 13.1% | -13.1% | 0% | 0.000 |
| 20% | bayes_blend | 12 | 4.1% | -0.3% | 67% | 0.145 |
| 20% | cpi_eac | 12 | 5.1% | -3.2% | 75% | 0.166 |
| 20% | reference_class | 12 | 6.4% | +0.9% | 92% | 0.296 |
| 35% | approved_budget | 12 | 13.1% | -13.1% | 0% | 0.000 |
| 35% | bayes_blend | 12 | 3.3% | -0.4% | 75% | 0.110 |
| 35% | cpi_eac | 12 | 3.8% | -2.9% | 75% | 0.118 |
| 35% | reference_class | 12 | 6.4% | +0.9% | 92% | 0.296 |
| 50% | approved_budget | 12 | 13.1% | -13.1% | 0% | 0.000 |
| 50% | bayes_blend | 12 | 3.0% | -0.6% | 75% | 0.099 |
| 50% | cpi_eac | 12 | 3.8% | -3.3% | 58% | 0.104 |
| 50% | reference_class | 12 | 6.4% | +0.9% | 92% | 0.296 |
| 65% | approved_budget | 12 | 13.1% | -13.1% | 0% | 0.000 |
| 65% | bayes_blend | 12 | 2.6% | -0.8% | 75% | 0.086 |
| 65% | cpi_eac | 12 | 3.6% | -3.4% | 50% | 0.088 |
| 65% | reference_class | 12 | 6.4% | +0.9% | 92% | 0.296 |
| 80% | approved_budget | 12 | 13.1% | -13.1% | 0% | 0.000 |
| 80% | bayes_blend | 12 | 1.7% | -0.6% | 83% | 0.061 |
| 80% | cpi_eac | 12 | 2.7% | -2.6% | 42% | 0.061 |
| 80% | reference_class | 12 | 6.4% | +0.9% | 92% | 0.296 |

## Is the Bayesian blend really better? (project-level bootstrap, 2,000 resamples)

| Compared with | Mean MAPE difference (blend − other) | 90% CI | Share of resamples where blend is better |
|---|---|---|---|
| cpi_eac | -0.85% | -1.84% … +0.26% | 91% |
| reference_class | -3.44% | -4.75% … -2.00% | >99% |
| approved_budget | -10.17% | -12.58% … -7.66% | >99% |

## How to read this

- *approved_budget* assumes no overrun. It is the bar every method must clear.
- *cpi_eac* is the textbook EAC = BAC/CPI. Christensen & Heise (1993) and Terry & Vanderburgh (1993) found it behaves like a floor on DoD contracts, so it tends to under-forecast final cost (negative bias here).
- *reference_class* uses comparable projects only and ignores current performance.
- *bayes_blend* combines both, with the weight on current performance learned from back-tests.
- With about 12 evaluable projects the confidence intervals are wide. Precision Consulting should publish forecasts as ranges and re-run this harness every time a project closes.
