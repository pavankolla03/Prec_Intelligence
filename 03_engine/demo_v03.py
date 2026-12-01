"""Prototype v0.3: the intelligence layer's three questions on SYNTHETIC data (D18).

    .venv/bin/python demo_v03.py      ->  out/v03/intelligence_v03.md

1. "If a US–Iran conflict pushes oil up, what happens to the live project's budget, and what should we do?"
2. "Has this happened before? What did we do, and what worked?"
3. "Why is Tower T3's 2BHK selling slowly, and what would fix it?"
No LLM, AI API or RAG: regression, arithmetic, Monte Carlo and nearest-neighbour search over recorded cases.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from pi_engine import cases as C  # noqa: E402
from pi_engine import drivers as D  # noqa: E402
from pi_engine import intel_synth as S  # noqa: E402
from pi_engine import sales_drivers as SD  # noqa: E402

OUT = HERE / "out" / "v03"
CR, LAKH = 1e7, 1e5


def cr(x: float) -> str:
    return f"₹{x / CR:,.2f} Cr"


def lk(x: float) -> str:
    return f"{'−' if x < 0 else ''}₹{abs(x) / LAKH:,.1f} L"


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    md = ["# Intelligence layer v0.3: three questions (Project P15, SYNTHETIC)", "",
          "> All data is synthetic (`pi_engine/intel_synth.py`): it is not client data or any real project. "
          "The Brent path follows the broad shape of real history. The effects the engine must find are planted, so "
          "each estimate can be checked against the truth. No LLM, AI API or RAG is used.", ""]

    # ------------------------------------------------------------------ 1. external driver
    drv = S.drivers()
    rates = S.purchase_rates(drv)
    ctrl = {"steel": drv["steel_raw"], "cement": drv["cement_dem"], "bitumen": None, "diesel": None}
    pts = {m: D.estimate(rates[m], drv["brent"], ctrl[m], 2, m) for m in rates}
    md += ["## 1. \"Oil rises because of a US–Iran conflict: what happens to our budget, and what do we do?\"", "",
           "### 1a. Pass-through learned from purchase history (Jan 2015 – Nov 2026)", "",
           "Each material's monthly purchase-rate change is regressed on Brent's change at lags 0–2 months, with a "
           "control for its own non-oil factor. The long-run elasticity is the % change in the rate per 1% change in "
           "Brent.", "",
           "| Material | Lag 0 | Lag 1 | Lag 2 | Long-run elasticity (±1 s.e.) | Planted | R² | Months |",
           "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for m, pt in pts.items():
        md.append(f"| {m} | {pt.lags[0]:.3f} | {pt.lags[1]:.3f} | {pt.lags[2]:.3f} | {pt.long_run:.3f} ± {pt.long_run_se:.3f} | "
                  f"{sum(S.TRUE_LAGS[m]):.2f} | {pt.r2:.2f} | {pt.n} |")
    months = S.month_list("2026-12", "2028-06")
    exp = S.live_exposure(months)
    cur = {m: float(rates[m][-1]) for m in rates}
    remaining = sum(float((exp["qty"][m] * cur[m]).sum()) for m in rates)
    lvl = D.shock_path(months, "2027-01", 0.30, 6, 4)
    steel_lvl = D.shock_path(months, "2027-01", 0.15, 6, 4)
    a_mc = D.simulate(pts, exp, cur, lvl)
    b_mc = D.simulate(pts, exp, cur, lvl, control_lvl={"steel": steel_lvl})
    b_pt = D.scenario(pts, exp, cur, lvl, control_lvl={"steel": steel_lvl})
    md += ["", "### 1b. Two scenarios on P15's remaining materials (Dec 2026 – Jun 2028)", "",
           f"Remaining spend on these four materials at today's rates: {cr(remaining)}. Steel has 40% locked at a fixed rate "
           "until Mar 2027 (rate contract). The baseline is flat rates (an assumption).", "",
           "- **A. Oil only:** Brent +30% from Jan 2027, held 6 months, fading over 4.",
           "- **B. War:** A, plus steel's raw materials (coking coal, freight) +15% over the same window.", "",
           "| Scenario | P10 | P50 | P90 | P50 as % of remaining material spend |", "|---|---:|---:|---:|---:|",
           f"| A · oil only | {lk(a_mc['p10'])} | {lk(a_mc['p50'])} | {lk(a_mc['p90'])} | {a_mc['p50'] / remaining:.1%} |",
           f"| B · war (oil + steel inputs) | {lk(b_mc['p10'])} | {lk(b_mc['p50'])} | {lk(b_mc['p90'])} | {b_mc['p50'] / remaining:.1%} |",
           "", "| Material (scenario B) | P10 | P50 | P90 |", "|---|---:|---:|---:|"]
    for m, q in b_mc["by_material"].items():
        md.append(f"| {m} | {lk(q[0])} | {lk(q[1])} | {lk(q[2])} |")
    qtr = {}
    for mo, v in zip(months, b_pt["monthly"]):
        key = f"{mo[:4]} Q{(int(mo[5:]) - 1) // 3 + 1}"
        qtr[key] = qtr.get(key, 0.0) + v
    md += ["", "When it lands (scenario B, point estimate): " + "; ".join(f"{k} {lk(v)}" for k, v in qtr.items() if abs(v) > 1) + ".",
           "", "Reading: an oil shock reaches building cost mainly through diesel, bitumen and freight. Steel responds more "
           "to its own raw materials, which a war also moves, so scenario B is the one to plan for.", ""]

    resp = {m: D.response(pts[m].lags, lvl) + (pts[m].control * steel_lvl if m == "steel" else 0) for m in pts}
    q, f = exp["qty"], exp["fixed"]
    fb = D.lever_forward_buy(q["steel"], cur["steel"], resp["steel"], f["steel"], start=1, storage_cap=300)
    lock = D.lever_rate_lock(q["steel"], cur["steel"], resp["steel"], f["steel"], 1, 9, 0.02)
    defer = D.lever_defer(q["bitumen"], cur["bitumen"], resp["bitumen"], f["bitumen"], 3, 2e5)
    us = S.units()
    model = SD.fit(us)
    bp, _ = model.coef("rel_price")
    unsold = [u for u in us if u["project"] == "P15" and u["sold_month"] is None]
    unsold_value = sum(1.6 * CR * math.exp(u["x"]["rel_price"]) for u in unsold)
    pr = D.price_rise_to_recover(b_pt["total"], unsold_value, bp)
    levers = [("Rate contract on steel, next 9 months, at a 2% premium", lock["net"],
               f"avoids {lk(lock['avoided'])}, premium {lk(lock['premium_paid'])}"),
              (f"Forward-buy steel for the next {fb['best']['months']} months in January (site storage cap 300 MT)", fb["best"]["net"],
               f"{fb['best']['qty']:.0f} MT; avoided rise {lk(fb['best']['gain'])}, carry and handling {lk(fb['best']['carry'])}"),
              ("Defer bitumen road works by 3 months", defer["net"],
               f"impact {lk(defer['impact_before'])} → {lk(defer['impact_after'])}, minus delay cost {lk(defer['delay_cost'])}")]
    md += ["### 1c. What can we do? Levers ranked by expected (P50) net effect, scenario B", "",
           "| Lever | Net effect | Working |", "|---|---:|---|"]
    md += [f"| {name} | {lk(net)} | {how} |" for name, net, how in sorted(levers, key=lambda r: -r[1])]
    md += ["", f"- **Recover through pricing instead:** a {pr['price_rise']:.2%} rise on P15's {len(unsold)} unsold flats "
           f"({cr(unsold_value)}) would recover the P50 cost. The sales model (section 3) says this slows bookings to "
           f"{pr['hazard_multiplier']:.1%} of the current pace, a small but real trade-off.",
           "- A negative net effect means the lever costs more than it saves: the engine recommends against it.", ""]

    # ------------------------------------------------------------------ 2. has this happened before?
    cb = C.CaseBase(S.case_base(), S.CASE_FEATURES)
    now = {"stage": 0.45, "steel_3m": 0.12, "brent_3m": 0.30, "cpi": 0.97, "spi": 0.93, "sales_vs_plan": 0.55,
           "collection_delay": 58, "labour_gap": 0.06, "monsoon": 0.0}
    prof = S.SITUATION_PROFILES["steel-spike"]
    nb = cb.search(now, k=8, kind="steel-spike", profile=prof)
    rep = cb.repeated(now, kind="steel-spike", profile=prof)
    md += ["## 2. \"Has this happened before? What did we do, and what worked?\"", "",
           f"P15's situation entering scenario B: {now['stage']:.0%} complete, steel +{now['steel_3m']:.0%} and Brent "
           f"+{now['brent_3m']:.0%} over 3 months, sales at {now['sales_vs_plan']:.0%} of plan, collections {now['collection_delay']} days.", "",
           f"**Repeated?** Yes: {rep['cases']} similar steel-spike episodes in {len(rep['projects'])} past projects "
           f"({', '.join(rep['projects'])}), similarity ≥ 0.55.", "",
           "| Past case | Action taken | Outcome (cost change, % of remaining budget) | Similarity | Matches on | Differs on |",
           "|---|---|---:|---:|---|---|"]
    md += [f"| {n['project']} {n['month']} | {n['action']} | {n['outcome']:+.2f} | {n['similarity']:.2f} | "
           f"{', '.join(n['matches_on'])} | {', '.join(n['differs_on']) or '—'} |" for n in nb]
    md += ["", "| What we did | Cases | Median outcome | Range | Takeaway recorded (closest case) |", "|---|---:|---:|---|---|"]
    md += [f"| {r['action']} | {r['n']} | {r['median']:+.2f} | {r['min']:+.2f} to {r['max']:+.2f} | {r['takeaway']} ({r['closest']}) |"
           for r in C.CaseBase.by_action(nb)]
    sales_now = cb.search(now, k=6, kind="sales-slowdown", profile=S.SITUATION_PROFILES["sales-slowdown"])
    md += ["", "The same situation also matches past **sales slowdowns** (sales at 55% of plan with slow collections):", "",
           "| What we did | Cases | Median outcome (% change in bookings) | Takeaway recorded |", "|---|---:|---:|---|"]
    md += [f"| {r['action']} | {r['n']} | {r['median']:+.1f} | {r['takeaway']} |" for r in C.CaseBase.by_action(sales_now)]
    v_eq = C.lopo_validation(cb)
    v_pr = C.lopo_validation(cb, profiles=S.SITUATION_PROFILES)
    md += ["", "### Is the pattern search trustworthy? Leave-one-project-out check", "",
           "Each past case's outcome is predicted from the 3 most similar same-action cases in *other* projects, and "
           "compared with the plain same-action average.", "",
           "| Pattern | Cases | Error reduction, equal weights | Error reduction, consultant profile | Cases predicted better (profile) |",
           "|---|---:|---:|---:|---:|"]
    for kind in sorted(v_pr["by_kind"]):
        e, p = v_eq["by_kind"][kind], v_pr["by_kind"][kind]
        md.append(f"| {kind} | {p['n']} | {e['improvement']:+.0%} | {p['improvement']:+.0%} | {p['share_better']:.0%} |")
    md += ["", "Reading: similarity search helps only when it compares the features that matter for that pattern. "
           "Consultant-set situation profiles do that; equal weights let irrelevant features drown the signal. Where "
           "the check shows little gain (steel spikes here), the engine shows the cases as evidence but does not claim "
           "a sharper prediction.", ""]

    # ------------------------------------------------------------------ 3. sales drivers
    md += ["## 3. \"Why is Tower T3's 2BHK selling slowly, and what would fix it?\"", "",
           f"Time-to-sale model on {model.n_units:,} flats of 15 projects ({model.n_rows:,} flat-months on sale, "
           f"{model.n_events:,} bookings), with a project effect for market and timing.", "",
           "| Attribute | Booking speed × (95% interval) | Price equivalent | Planted |", "|---|---:|---:|---:|"]
    for feat in SD.FEATURES:
        e = model.effect(feat)
        if feat == "rel_price":                                       # show per +10% price, not per unit log price
            c10 = lambda b: math.exp(b * math.log(1.1))                # noqa: E731
            md.append(f"| Price +10% (vs similar flats) | {c10(e['coef']):.2f} ({c10(e['coef'] - 1.96 * e['se']):.2f}–"
                      f"{c10(e['coef'] + 1.96 * e['se']):.2f}) | — | {c10(S.TRUE_HAZARD[feat]):.2f} |")
            continue
        pe = f"{e['price_equivalent']:+.1%}" if "price_equivalent" in e else "—"
        md.append(f"| {e['label']} | {e['speed']:.2f} ({e['lo']:.2f}–{e['hi']:.2f}) | {pe} | {math.exp(S.TRUE_HAZARD[feat]):.2f} |")
    md += ["", "Price equivalent: the price change with the same effect on booking speed. For example, an east-facing "
           "flat sells like a south-facing one priced that much lower.", ""]
    grp = [u for u in us if u["project"] == "P15" and u["tower"] == "T3" and u["typology"] == "2BHK"]
    ref = [u for u in us if u["project"] == "P15" and u["tower"] != "T3" and u["typology"] == "2BHK"]
    gap = SD.explain_gap(model, grp, ref)
    md += [f"**Diagnosis.** P15 T3 2BHK ({gap['group_n']} flats) books at **{gap['observed_ratio']:.0%}** of the pace of "
           f"2BHKs in T1–T2 ({gap['reference_n']} flats). Split of the gap:", "",
           f"- **Explained by the flats' attributes: × {gap['explained_factor']:.2f}**", "",
           "| Attribute | T3 2BHK | T1–T2 2BHK | Effect on speed |", "|---|---:|---:|---:|"]
    for c in gap["contributions"][:4]:
        md.append(f"| {c['label']} | {c['group']:.2f} | {c['reference']:.2f} | × {math.exp(c['log_effect']):.2f} |")
    cut = math.exp(math.log(1 / gap["observed_ratio"]) / bp) - 1
    md += ["", f"- **Not explained by attributes: × {gap['unexplained_factor']:.2f}** (planted: × {math.exp(S.SLOW_TOWER[2]):.2f}). "
           "Something outside the flat is holding T3 back. Check: lost-lead reasons, site-visit conversion for T3 vs T1–T2, "
           "approach and view from T3, the show flat and broker coverage. These are the CRM fields the engine needs (D18 §6).", "",
           "**What would fix it (estimates, not promises):**",
           f"- Price alone is an expensive fix: a cut of about **{-cut:.0%}** on all T3 2BHKs would be needed to match T1–T2's pace. "
           "Target the west-facing, narrow-bedroom stacks first, not the whole tower (the recorded takeaway from past slowdowns says the same), "
           "and find the unexplained cause before cutting further.",
           "- Design brief for the next project, from the price equivalents above:",
           "  - bedrooms at least 11 ft wide;",
           "  - avoid west-facing 2BHK stacks, or plan them as 3BHK or price them lower from launch;",
           "  - cross-ventilation in every 2BHK.", ""]
    lv = SD.lopo(us)
    md += ["### Is the sales model trustworthy? Leave-one-project-out check", "",
           f"Concordance (C-index) of the attribute score on each held-out project: mean **{lv['mean']:.2f}**, lowest "
           f"{lv['min']:.2f}. 0.5 = no better than chance; 1 = perfect ordering of which flats sell first.", ""]
    (OUT / "intelligence_v03.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    print("\n".join(md))


if __name__ == "__main__":
    main()
