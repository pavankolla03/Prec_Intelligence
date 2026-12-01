"""Markdown renderers: the project intelligence brief and the back-test report.

The brief is what a project manager / owner would receive. Every headline number shows its kind
(ACTUAL / CALCULATED / FORECAST / ASSUMPTION) and its basis, so it can be audited line by line.
"""
from __future__ import annotations

import math
from datetime import timedelta

from .lineage import inr, pct

BANNER = "> **SYNTHETIC DEMONSTRATION DATA.** Numbers show how the method works. They are not Hyderabad market data."


def _t(headers: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(headers) + " |", "|" + "|".join("---" for _ in headers) + "|"]
    for r in rows:
        out.append("| " + " | ".join("" if v is None else str(v) for v in r) + " |")
    return "\n".join(out)


def _f(x: float | None, d: int = 3) -> str:
    return "n/a" if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else f"{x:.{d}f}"


def brief(res: dict, names: dict[str, str]) -> str:
    p, E, fc, rc, mc, sch = res["project"], res["evm"], res["forecast"], res["reference_class"], res["montecarlo"], res["schedule"]
    b, now = res["budget"], res["now"]
    start = p["start_date"]
    L = [f"# Project Intelligence Brief — {p['name']}", "", BANNER, "",
         f"**As of** {res['as_of']} · engine {res['engine_version']} · forecast model `{fc.model_version}` · norms `{res['norm_set']}` · "
         f"data-quality score **{res['dq_score']:.0f}/100** · inputs SHA-256 `{res['inputs_sha256'][:16]}…`", ""]
    es = now["es"] or {}
    fin_txt = "n/a"
    if sch:
        fin_date = start + timedelta(days=round(sch["forecast"].finish))
        fin_txt = (f"{fin_date} (+{sch['project_delay_days']:.0f} d vs schedule baseline, "
                   f"{sch['delay_vs_contract_days']:+.0f} d vs contract date {p['planned_finish_date']})")
    L += ["## 1. Headline", "", _t(["Metric", "Value", "Kind", "Basis"], [
        ["Approved budget (BAC)", inr(b["total"]), "ACTUAL", f"budget version ORIGINAL, approved {start}"],
        ["Contingency", f"{inr(b['contingency'])} ({pct(b['contingency'] / b['total'])})", "ACTUAL", "approved with budget"],
        ["Actual cost to date (AC)", inr(E.ac), "ACTUAL", "cost ledger (invoices, RA bills, payroll) to as-of date"],
        ["Earned value (EV)", f"{inr(E.ev)} ({pct(E.pct_complete)} complete)", "CALCULATED", "Σ budget × physical % complete per cost code"],
        ["Planned value (PV)", f"{inr(E.pv)} ({pct(E.pct_planned)} planned)", "CALCULATED", "baseline budget phasing"],
        ["CPI / SPI", f"{E.cpi:.3f} / {E.spi:.3f}", "CALCULATED", "EV/AC, EV/PV"],
        ["SPI(t) / schedule slip", f"{_f(es.get('spi_t'))} / {es.get('sv_t', float('nan')):.1f} months", "CALCULATED", "earned schedule (Lipke)"],
        ["EAC by CPI formula", inr(E.eac_cpi), "CALCULATED", "AC + (BAC − EV)/CPI (historically a floor, not a forecast)"],
        ["**Forecast final cost P10 / P50 / P90**", f"**{inr(fc.p10)} / {inr(fc.p50)} / {inr(fc.p90)}**", "FORECAST", fc.model_version],
        ["**P(final cost > approved budget)**", f"**{pct(fc.prob_over_budget, 0)}**", "FORECAST", "posterior distribution"],
        ["P(final cost > budget + contingency)", pct(fc.prob_over_contingency, 0), "FORECAST", "posterior distribution"],
        ["Forecast completion", fin_txt, "FORECAST", "CPM status update at data date " + (str(sch["data_date"]) if sch else "")],
    ]), ""]
    L += ["**Why this forecast.** " + fc.explanation()["sentence"], "",
          f"**Cross-check (bottom-up).** A Monte Carlo of the remaining work, using only comparable projects' cost-code history "
          f"(partial pooling, correlation ρ = {mc['rho']}), gives P50 {inr(mc['p50'])} (P10–P90 {inr(mc['p10'])}–{inr(mc['p90'])}). "
          f"It ignores this project's own CPI, so a gap between the two views shows how far current performance departs from history.", ""]
    L += ["## 2. Alerts (rules fired), ranked by severity and ₹ impact", ""]
    top = [e for e in res["alerts"] if e.severity in ("critical", "high")]
    rest = [e for e in res["alerts"] if e.severity not in ("critical", "high")]
    if top:
        L.append(_t(["#", "Rule", "Severity", "Subject", "Impact", "Finding and recommended action"],
                    [[i + 1, f"{e.rule_id} v{e.version}", e.severity, e.subject_ref, inr(e.impact_inr) if e.impact_inr else "—",
                      f"*{e.row_label}.* {e.recommendation}"] for i, e in enumerate(top)]))
    else:
        L.append("No critical or high alerts.")
    if rest:
        L += ["", f"**Watch list ({len(rest)} medium/low alerts, grouped to avoid alert fatigue):**", "",
              _t(["Rule", "Severity", "Subject", "Impact", "Finding"],
                 [[f"{e.rule_id} v{e.version}", e.severity, e.subject_ref, inr(e.impact_inr) if e.impact_inr else "—", e.row_label]
                  for e in rest])]
    n_eval = len(res["evaluations"])
    L += ["", f"{n_eval} rule evaluations were recorded with inputs and evidence hashes (rules.rule_evaluation).", ""]
    L += ["## 3. Cost by cost code", "", _t(["Code", "Name", "Budget", "% done", "EV", "AC", "CPI", "Overrun to date", "History (pooled)"],
          [[r["cost_code"], names.get(r["cost_code"], ""), inr(r["budget"]), pct(r["pct"], 0), inr(r["ev"]), inr(r["ac"]),
            _f(r["cpi"], 2), inr(r["overrun_to_date"]), (f"{r['pooled_ratio']:+.1%}" if not math.isnan(r["pooled_ratio"]) else "n/a")]
           for r in res["cost_codes"]]), "",
          "*History (pooled)* = comparable projects' final overrun for that code, shrunk toward the all-code mean "
          "(empirical Bayes); codes with few or noisy observations borrow more strength from the others.", ""]
    L += ["## 4. Materials: should-have-used vs issued vs received vs in stock", "", _t(
        ["Material", "Theoretical", "Allowed", "Issued", "Wastage", "Past P75", "Excess value", "Received", "Stock (count date)",
         "Unaccounted", "Surplus vs remaining need"],
        [[m.material, f"{m.theoretical:,.1f} {m.uom}", f"{m.allowable:,.1f} (+{m.allowable_pct:.1%})", f"{m.issued:,.1f}",
          pct(m.wastage_pct), pct(res["material_benchmark"].get(m.material, {}).get("p75")), inr(m.excess_value_inr),
          f"{m.received:,.1f}", (f"{m.stock:,.1f} ({m.stock_date})" if m.stock is not None else "not counted"),
          (f"{m.unaccounted_qty:,.1f} = {inr(m.unaccounted_value_inr)}" if m.unaccounted_qty is not None else "n/a"),
          (inr(m.surplus_value_inr) if m.surplus_qty is not None and m.surplus_qty > 0 else "—")]
         for m in res["materials"] if m.theoretical > 0]), "",
        "Theoretical = executed quantities (site survey / RA bills) × consumption norms (CPWD DSR 2023 / IS 10067 based, "
        "status *draft*, kind ASSUMPTION until calibrated). Allowed adds the material tolerance (CPWD GCC 2023 Cl. 38 for cement and steel).", ""]
    if sch:
        base, fcs, crash = sch["baseline"], sch["forecast"], sch["crash"]
        acts = sch["acts"]
        late = sorted(((a, sch["activity_delay"][a]) for a in acts if sch["activity_delay"][a] > 0.5), key=lambda kv: base.ef[kv[0]])
        L += ["## 5. Schedule", "",
              f"Baseline finish day {base.finish:.0f} ({start + timedelta(days=round(base.finish))}); forecast finish day {fcs.finish:.0f} "
              f"({start + timedelta(days=round(fcs.finish))}) → **{sch['project_delay_days']:.0f} days late** against the schedule baseline. "
              f"Critical path now: {' → '.join(acts[a].name for a in fcs.critical if acts[a].actual_finish is None)}.", "",
              _t(["Activity", "Baseline finish (day)", "Forecast finish (day)", "Delay (days)", "Critical now", "Total float"],
                 [[acts[a].name, f"{base.ef[a]:.0f}", f"{fcs.ef[a]:.0f}", f"{d:.0f}",
                   "done" if acts[a].actual_finish is not None else ("yes" if a in fcs.critical else "no"),
                   "—" if acts[a].actual_finish is not None else f"{fcs.tf[a]:.0f}"] for a, d in late]), "",
              "**Recovery options (time-cost crashing, cheapest effective day first):**", ""]
        if crash["plan"]:
            L.append(_t(["Activity", "Days bought back", "₹ per day", "Cost"],
                        [[acts[a].name, f"{d:.0f}", inr(acts[a].crash_cost_per_day), inr(d * acts[a].crash_cost_per_day)]
                         for a, d in crash["plan"].items()]))
        rec_days = fcs.finish - crash["achieved_finish"]
        L += ["", f"Recovers {rec_days:.0f} of {sch['project_delay_days']:.0f} days for {inr(crash['cost'])}; "
                  f"time-related site overheads saved ≈ {inr(rec_days * sch['daily_time_related_cost'])} "
                  f"(at {inr(sch['daily_time_related_cost'])}/day). "
                  + ("Full recovery is possible." if crash["fully_recovered"] else "Full recovery is not possible with the listed crash options.")
                  + " Approve only after checking curing times, safety and liquidated-damages exposure.", ""]
    proc = res["procurement"]
    if proc and proc.get("status") == "optimal":
        T = len(proc["demand"])
        L += ["## 6. Procurement plan (mixed-integer optimisation, solved offline)", "",
              f"Material **{proc['material']}**, remaining allowable requirement ≈ {sum(proc['demand']):,.0f} {proc['unit']}s over {T} months; "
              f"price trend {proc['escalation_per_month']:+.2%}/month (CALCULATED from the price index).", "",
              _t(["Supplier"] + [f"M+{t + 1}" for t in range(T)],
                 [[s] + [f"{max(0.0, q):,.0f}" for q in qs] for s, qs in proc["plan"].items()] +
                 [["closing stock"] + [f"{max(0.0, q):,.0f}" for q in proc["inventory"]]]), "",
              f"Optimised cost {inr(proc['total_cost'])} vs buy-as-needed from the incumbent {inr(proc['baseline_cost'])} → "
              f"**saving {inr(proc['saving'])}**. Assumptions (ASSUMPTION): " + "; ".join(proc["assumptions"]) + ". "
              "A planner approves the plan: supplier quality, credit terms and site logistics are only partly in the model. "
              "On a single villa at 60% complete the stakes are small. The same model pays off at portfolio scale "
              "(several sites, apartment blocks, steel bought months ahead).", ""]
    L += ["## 7. Price and invoice anomalies", ""]
    if res["price_outliers"]:
        L.append(_t(["Document", "Material", "Supplier", "Robust z", "Excess paid"],
                    [[o["doc_no"], o["material"], o["supplier"], o["robust_z"], inr(o["excess_paid_inr"])] for o in res["price_outliers"]]))
    else:
        L.append("No price outliers.")
    if res["duplicates"]:
        L += ["", _t(["Duplicate group", "Supplier", "Material", "Amount", "Records"],
                     [[g[0]["doc_no"], g[0]["supplier"], g[0]["material"], inr(g[0]["amount"]), len(g)] for g in res["duplicates"]])]
    L += ["", "Rates are divided by the material price index before comparison, so a market-wide rise is not mistaken for overpricing.", ""]
    L += ["## 8. Reference class (comparable past projects)", "",
          f"{rc.n_used} of {rc.n_total} completed projects passed the comparability gates (structural system, contract scope); "
          f"effective sample size n_eff = {rc.n_eff:.1f}. Prior for log(final/budget): mean {rc.mean:+.3f} "
          f"(≈ {math.exp(rc.mean) - 1:+.1%} overrun), predictive SD {rc.predictive_sd:.3f}.", "",
          _t(["Project", "Similarity", "Weight", "Final vs budget"],
             [[pid, f"{rc.similarity[pid]:.2f}", f"{rc.weights[pid] / sum(rc.weights.values()):.0%}",
               f"{math.exp(rc.values[pid]) - 1:+.1%}"] for pid in sorted(rc.weights, key=lambda k: -rc.weights[k])]), ""]
    if rc.excluded:
        L += ["Excluded: " + "; ".join(f"{pid} ({why})" for pid, why in rc.excluded) + ".", ""]
    L += ["Caveats: " + " ".join(f"({i + 1}) {w}." for i, w in enumerate(rc.warnings)), ""]
    cal = res["calibration"]
    L += ["## 9. How much to trust current CPI at each stage (back-test calibration)", "",
          _t(["% complete", "Projects", "Bias of CPI forecast (log)", "Error SD (log)"],
             [[f"{g:.0%}", n, f"{bb:+.3f}", f"{math.sqrt(v):.3f}"] for g, n, bb, v in zip(cal.grid, cal.n, cal.bias, cal.var)]), "",
          "Positive bias means the CPI formula under-forecast final cost at that stage. Error SD is non-increasing by construction.", ""]
    L += ["## 10. Data quality", ""]
    if res["dq_issues"]:
        L.append(_t(["Check", "Severity", "Entity", "Message"], [[i.check_code, i.severity, i.entity_ref, i.message] for i in res["dq_issues"]]))
    else:
        L.append("No data-quality issues.")
    L += ["", "## 11. Lineage and reproducibility", "",
          f"- Training projects for the forecast: {', '.join(res['training_projects'])} (all completed, excluding this project).",
          f"- Rules evaluated: {', '.join(sorted({f'{e.rule_id} v{e.version}' for e in res['evaluations']}))}.",
          f"- Inputs hash `{res['inputs_sha256']}` → re-running with the same data and versions reproduces every number.",
          "- No LLM, AI API, RAG or network call was used to produce this brief.", ""]
    return "\n".join(L)


def backtest_report(bt: dict) -> str:
    L = ["# Leave-one-project-out back-test of final-cost forecasts", "", BANNER, "",
         "**What this shows.** The harness that any forecasting method must pass before it reaches a client. Each fold holds out one "
         "completed project, re-fits the reference-class prior and the CPI-error calibration on the others, then forecasts the held-out "
         "project at fixed % complete checkpoints using only data available at that point.",
         "",
         "**What it does not show.** That the method will be this accurate on real Hyderabad projects. The data here is synthetic, "
         "generated from a stated model. Real accuracy is only known after running this same harness on the 15 real projects.", "",
         f"Projects evaluated: {len(bt['projects'])} ({', '.join(bt['projects'])}). "
         + (f"Skipped: {'; '.join(f'{p} ({why})' for p, why in bt['skipped'])}." if bt["skipped"] else ""), "",
         "## Overall (all checkpoints)", "",
         _t(["Method", "n", "MAPE of P50", "Median APE", "Bias", "P10–P90 coverage (target 80%)", "Mean width (× budget)", "Pinball loss"],
            [[m, a["n"], pct(a["mape"]), pct(a["mdape"]), f"{a['bias']:+.1%}", pct(a["coverage_80"], 0), f"{a['mean_width']:.3f}",
              f"{a['pinball']:.4f}"] for m, a in bt["overall"].items()]), "",
         "## By stage", ""]
    rows = []
    for (x, m), a in sorted(bt["summary"].items()):
        rows.append([f"{x:.0%}", m, a["n"], pct(a["mape"]), f"{a['bias']:+.1%}", pct(a["coverage_80"], 0), f"{a['mean_width']:.3f}"])
    L += [_t(["Checkpoint", "Method", "n", "MAPE", "Bias", "Coverage", "Width"], rows), "",
          "## Is the Bayesian blend really better? (project-level bootstrap, 2,000 resamples)", "",
          _t(["Compared with", "Mean MAPE difference (blend − other)", "90% CI", "Share of resamples where blend is better"],
             [[b, f"{v['mean_diff']:+.2%}", f"{v['ci90'][0]:+.2%} … {v['ci90'][1]:+.2%}", pct(v["share_resamples_better"], 0)]
              for b, v in bt["bootstrap"].items()]), "",
          "## How to read this", "",
          "- *approved_budget* assumes no overrun. It is the bar every method must clear.",
          "- *cpi_eac* is the textbook EAC = BAC/CPI. Christensen & Heise (1993) and Terry & Vanderburgh (1993) found it behaves like a "
          "floor on DoD contracts, so it tends to under-forecast final cost (negative bias here).",
          "- *reference_class* uses comparable projects only and ignores current performance.",
          "- *bayes_blend* combines both, with the weight on current performance learned from back-tests.",
          "- With about 12 evaluable projects the confidence intervals are wide. Precision Consulting should publish forecasts as ranges and "
          "re-run this harness every time a project closes.", ""]
    return "\n".join(L)
