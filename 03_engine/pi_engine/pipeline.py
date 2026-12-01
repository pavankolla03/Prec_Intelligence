"""End-to-end analysis of a live project against the historical reference class (fully offline).

Order of operations (each step's output is tagged ACTUAL / CALCULATED / FORECAST / ASSUMPTION):
  1. snapshots (EV, PV, AC per month)            6. anomalies (index-normalised price outliers, duplicates)
  2. data-quality score and gate                 7. schedule: CPM baseline vs status, delay, crash options
  3. EVM + earned schedule                       8. procurement MILP for a material with remaining demand
  4. reference class -> prior; back-test calibration -> Bayesian EAC; Monte Carlo cross-check
  5. material reconciliation + benchmark         9. rules over all contexts -> ranked, explained alerts
"""
from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import date
from statistics import median, quantiles

from . import ENGINE_VERSION
from .anomalies import duplicate_invoices, price_outliers
from .bayes import BayesianEAC, calibrate_cpi_errors, partial_pool
from .cpm import Activity, cpm, crash_plan, downstream, status_update
from .dq import check_project
from .evm import earned_schedule, evm
from .io_csv import Dataset
from .lineage import inr, sha256_of
from .materials import reconcile
from .montecarlo import simulate_final_cost
from .norms import NormSet
from .optimize import SupplierOffer, optimise_procurement
from .reference_class import Comparable, reference_class
from .rules import SEVERITIES, RuleBook, evaluate

_SNAP_CACHE: dict[tuple[int, str], list[dict]] = {}


def _at(series: list[tuple[date, float]], d: date, default: float = 0.0) -> float:
    val = default
    for t, v in series:
        if t <= d:
            val = v
        else:
            break
    return val


def snapshots(ds: Dataset, code: str) -> list[dict]:
    key = (id(ds), code)
    if key in _SNAP_CACHE:
        return _SNAP_CACHE[key]
    p, b = ds.projects[code], ds.budgets[code]
    lines, bac = b["lines"], b["total"]
    dates = sorted({d for s in ds.progress_codes.get(code, {}).values() for d, _ in s})
    periods = sorted({d for s in b["phasing"].values() for d, _ in s})
    pv_curve = [sum(lines[c] * _at(b["phasing"].get(c, []), t) for c in lines) for t in periods]
    txns = sorted(ds.cost_txns.get(code, []))
    out = []
    for d in dates:
        ev_c = {c: lines[c] * _at(ds.progress_codes[code].get(c, []), d) for c in lines}
        ac_c = {c: 0.0 for c in lines}
        for t, c, amt in txns:
            if t > d:
                break
            ac_c[c] = ac_c.get(c, 0.0) + amt
        pv = sum(lines[c] * _at(b["phasing"].get(c, []), d) for c in lines)
        ev, ac = sum(ev_c.values()), sum(ac_c.values())
        months = (d - p["start_date"]).days / 30.4375
        es = earned_schedule(pv_curve, ev, months) if ev > 0 else None
        out.append({"as_of": d, "months": months, "bac": bac, "pv": pv, "ev": ev, "ac": ac,
                    "cpi": ev / ac if ac > 0 else float("nan"), "spi": ev / pv if pv > 0 else float("nan"),
                    "spi_t": es["spi_t"] if es else float("nan"), "es": es,
                    "pct_complete": ev / bac, "pct_planned": pv / bac, "ev_c": ev_c, "ac_c": ac_c})
    _SNAP_CACHE[key] = out
    return out


@dataclass
class History:
    comparables: list[Comparable]
    trajectories: dict[str, list[tuple[float, float]]]
    finals: dict[str, float]
    code_ratios: dict[str, dict[str, float]]


def history(ds: Dataset, include: list[str]) -> History:
    comps, traj, finals, ratios = [], {}, {}, {}
    for code in include:
        snaps = snapshots(ds, code)
        b = ds.budgets[code]
        r = math.log(ds.outcomes[code]["final_cost"] / b["total"])
        comps.append(Comparable(code, ds.attrs(code), r))
        traj[code] = [(s["pct_complete"], -math.log(s["cpi"])) for s in snaps
                      if s["ev"] > 0 and s["ac"] > 0 and s["pct_complete"] < 0.999]
        finals[code] = r
        last = snaps[-1]
        ratios[code] = {c: math.log(last["ac_c"][c] / amt) for c, amt in b["lines"].items() if amt > 0 and last["ac_c"].get(c, 0) > 0}
    return History(comps, traj, finals, ratios)


def material_wastage_benchmark(ds: Dataset, norms: NormSet, include: list[str]) -> dict[str, dict]:
    per: dict[str, list[float]] = {}
    for code in include:
        executed = {a: s[-1][1] for a, s in ds.progress_acts.get(code, {}).items() if s}
        for ln in reconcile(norms.requirement(executed), ds.material_txns.get(code, [])):
            if ln.theoretical > 0 and not math.isnan(ln.wastage_pct):
                per.setdefault(ln.material, []).append(ln.wastage_pct)
    out = {}
    for m, v in per.items():
        out[m] = {"n": len(v), "p50": median(v), "p75": quantiles(v, n=4, method="inclusive")[2] if len(v) >= 2 else v[0]}
    return out


def _index_at(series: dict[date, float], d: date) -> float:
    keys = [k for k in series if k <= d]
    return series[max(keys)] if keys else 1.0


def _trend_per_month(series: dict[date, float], as_of: date, months: int = 12) -> float:
    pts = sorted((k, v) for k, v in series.items() if k <= as_of)[-months:]
    if len(pts) < 3:
        return 0.0
    xs = list(range(len(pts)))
    ys = [math.log(v) for _, v in pts]
    xb, yb = sum(xs) / len(xs), sum(ys) / len(ys)
    return sum((x - xb) * (y - yb) for x, y in zip(xs, ys)) / sum((x - xb) ** 2 for x in xs)


def schedule_analysis(ds: Dataset, code: str) -> dict | None:
    s = ds.schedules.get(code)
    if not s:
        return None
    start = ds.projects[code]["start_date"]
    preds: dict[str, list[tuple[str, float]]] = {}
    for dpd in s["deps"]:
        preds.setdefault(dpd["succ_activity_id"], []).append((dpd["pred_activity_id"], float(dpd["lag_days"])))
    acts = {}
    for r in s["activities"]:
        a_s = (date.fromisoformat(r["actual_start"]) - start).days if r["actual_start"] else None
        a_f = (date.fromisoformat(r["actual_finish"]) - start).days if r["actual_finish"] else None
        acts[r["activity_id"]] = Activity(r["activity_id"], r["name"], float(r["original_duration_days"]),
                                          preds.get(r["activity_id"], []), float(r["pct_complete"]),
                                          float(r["remaining_duration_days"]), a_s, a_f,
                                          float(r["crash_days_max"] or 0), float(r["crash_cost_per_day_inr"]) if r["crash_cost_per_day_inr"] else None,
                                          r["cost_code"])
    base = cpm(acts)
    data_day = (s["data_date"] - start).days
    durs, floors, fixed = status_update(acts, data_day)
    fc = cpm(acts, durs, floors, fixed)
    crash = crash_plan(acts, durs, floors, base.finish, data_day, fixed)
    proj = ds.projects[code]
    contract_days = (proj["planned_finish_date"] - start).days
    daily_overhead = ds.budgets[code]["lines"].get("13.PRE", 0.0) / max(1, contract_days)
    return {"acts": acts, "baseline": base, "forecast": fc, "data_day": data_day, "data_date": s["data_date"],
            "project_delay_days": fc.finish - base.finish, "contract_finish_day": contract_days,
            "delay_vs_contract_days": fc.finish - contract_days,
            "activity_delay": {a: fc.ef[a] - base.ef[a] for a in acts}, "crash": crash,
            "daily_time_related_cost": daily_overhead, "start": start}


def procurement_plan(ds: Dataset, code: str, req_rem: dict, txns: list[dict], as_of: date, months_left: int,
                     material: str = "CEM-OPC53") -> dict | None:
    rem = req_rem.get(material, {}).get("allowable", 0.0)
    rec = [t for t in txns if t["material"] == material and t["txn_type"] == "RECEIPT" and t["rate"]]
    if rem <= 0 or not rec:
        return None
    mat = ds.materials[material]
    per_unit = mat["props"].kg_per_bag or 1.0            # plan in bags for cement
    unit = "bag" if mat["props"].kg_per_bag else mat["base_uom"]
    horizon = max(2, min(6, months_left))
    demand = [rem / per_unit / horizon] * horizon       # even split over remaining months [ASSUMPTION]
    series = ds.price_index.get(material, {})
    g = _trend_per_month(series, as_of)                 # CALCULATED from the price index
    idx_now = _index_at(series, as_of)
    norm = {}
    for t in rec:
        norm.setdefault(t["supplier"], []).append(t["rate"] / _index_at(series, t["txn_date"]))
    base_norm = median([v for vs in norm.values() for v in vs])
    suppliers = sorted(norm, key=lambda s: -len(norm[s]))   # most-used supplier first = incumbent
    terms = [(600, 50, 1500.0), (800, 200, 2500.0), (300, 25, 800.0)]   # capacity/month, MOQ, fixed cost [ASSUMPTION]
    offers = []
    for i, sup in enumerate(suppliers[:3]):
        prem = median(norm[sup]) / base_norm
        price_now = base_norm * idx_now * prem * per_unit
        cap, moq, fixed = terms[i % 3]
        offers.append(SupplierOffer(sup, tuple(price_now * math.exp(g * (t + 1)) for t in range(horizon)),
                                    tuple(float(cap) for _ in range(horizon)), float(moq), fixed))
    counts = sorted((t for t in txns if t["material"] == material and t["txn_type"] == "STOCK_COUNT"), key=lambda t: t["txn_date"])
    opening = counts[-1]["qty"] / per_unit if counts else 0.0
    safety = 20.0
    holding = 0.015 * offers[0].prices[0]               # 1.5% of value per month [ASSUMPTION]
    res = optimise_procurement(demand, offers, holding, storage_cap=400.0, opening_stock=max(opening, safety), safety_stock=safety)
    res.update({"material": material, "unit": unit, "demand": demand, "escalation_per_month": g,
                "assumptions": ["remaining requirement split evenly over remaining months",
                                "supplier capacity/MOQ/delivery-cost terms are illustrative",
                                "holding cost 1.5% of value per month; site storage 400 bags; safety stock 20 bags",
                                f"price escalation {g:+.2%}/month = log-linear trend of the last 12 months of the price index"]})
    return res


def _severity_rank(s: str | None) -> int:
    return SEVERITIES.index(s) if s in SEVERITIES else -1


def analyse(ds: Dataset, code: str, norms: NormSet, rulebook: RuleBook, as_of: date | None = None) -> dict:
    p, b = ds.projects[code], ds.budgets[code]
    bac = b["total"]
    cont_pct = b["contingency"] / bac
    snaps = [s for s in snapshots(ds, code) if as_of is None or s["as_of"] <= as_of]
    now = snaps[-1]
    as_of = now["as_of"]
    E = evm(bac, now["pv"], now["ev"], now["ac"])
    hist_codes = [c for c in ds.completed() if c != code]
    H = history(ds, hist_codes)
    rc = reference_class(ds.attrs(code), H.comparables)
    pool_ids = [c for c in hist_codes if c in rc.weights]          # comparability gates apply to calibration too
    cal = calibrate_cpi_errors({k: H.trajectories[k] for k in pool_ids}, {k: H.finals[k] for k in pool_ids})
    fc = BayesianEAC(cal).forecast(bac, now["ev"], now["ac"], rc.mean, rc.predictive_sd ** 2, cont_pct)
    pooled = partial_pool({cc: [H.code_ratios[pid][cc] for pid in pool_ids if cc in H.code_ratios[pid]] for cc in b["lines"]})
    remaining = {cc: max(0.0, b["lines"][cc] - now["ev_c"][cc]) for cc in b["lines"]}
    mc = simulate_final_cost(now["ac"], remaining, {cc: (pooled[cc].shrunk_mean, pooled[cc].predictive_sd) for cc in remaining},
                             bac, contingency_pct=cont_pct)
    code_rows = []
    for cc in ds.cost_codes:
        bud, ev_c, ac_c = b["lines"].get(cc, 0.0), now["ev_c"].get(cc, 0.0), now["ac_c"].get(cc, 0.0)
        code_rows.append({"cost_code": cc, "budget": bud, "ev": ev_c, "ac": ac_c, "pct": ev_c / bud if bud else 0.0,
                          "cpi": ev_c / ac_c if ac_c > 0 else float("nan"), "overrun_to_date": ac_c - ev_c,
                          "pooled_ratio": math.exp(pooled[cc].shrunk_mean) - 1 if cc in pooled else float("nan")})
    # ---- materials
    executed = {a: _at(s, as_of) for a, s in ds.progress_acts.get(code, {}).items()}
    boq = ds.boq.get(code, {})
    req_now = norms.requirement(executed)
    req_rem = norms.requirement({a: max(0.0, boq[a] - executed.get(a, 0.0)) for a in boq})
    txns = [t for t in ds.material_txns.get(code, []) if t["txn_date"] <= as_of]
    mat_lines = reconcile(req_now, txns, req_rem)
    bench = material_wastage_benchmark(ds, norms, pool_ids)
    # ---- anomalies across the whole invoice history (index-normalised rates)
    receipts_all = []
    for pc, ts in ds.material_txns.items():
        for t in ts:
            if t["txn_type"] == "RECEIPT" and t["rate"]:
                idx = _index_at(ds.price_index.get(t["material"], {}), t["txn_date"])
                receipts_all.append({**t, "project": pc, "norm_rate": t["rate"] / idx, "index": idx})
    outliers = [o for o in price_outliers(receipts_all, rate_key="norm_rate") if o["project"] == code and o["txn_date"] <= as_of]
    dups = duplicate_invoices([{**t, "amount": t["qty"] * t["rate"]} for t in txns if t["txn_type"] == "RECEIPT" and t["rate"]])
    dup_qty: dict[str, float] = {}
    for grp in dups:
        dup_qty[grp[0]["material"]] = dup_qty.get(grp[0]["material"], 0.0) + sum(g["qty"] for g in grp[1:])
    # ---- data quality
    dq_issues, dq_score = check_project(p, bac, b["lines"], txns, ds.progress_codes.get(code, {}), as_of)
    # ---- schedule & procurement
    sch = schedule_analysis(ds, code)
    months_left = max(2, round((sch["forecast"].finish - sch["data_day"]) / 30.4375)) if sch else 4
    proc = procurement_plan(ds, code, req_rem, txns, as_of, months_left)
    # ---- rule contexts
    contexts: dict[str, list[tuple[str, dict]]] = {"project": [], "cost_code": [], "material": [], "activity": [], "invoice_line": []}
    contexts["project"].append((code, {
        "cpi": E.cpi, "pct_complete": E.pct_complete, "eac_p50_inr": fc.p50, "bac_inr": bac,
        "prob_over_budget": fc.prob_over_budget, "prob_over_contingency": fc.prob_over_contingency,
        "dq_score": dq_score, "blocker_count": sum(1 for i in dq_issues if i.severity == "blocker"),
        "eac_p50_fmt": inr(fc.p50), "bac_fmt": inr(bac), "eac_p90_fmt": inr(fc.p90),
        "top_codes": ", ".join(r["cost_code"] for r in sorted(code_rows, key=lambda r: -r["overrun_to_date"])[:3])}))
    for r in code_rows:
        if r["ev"] > 0 and r["ac"] > 0:
            contexts["cost_code"].append((r["cost_code"], {"cpi_code": r["cpi"], "ac_inr": r["ac"], "overrun_inr": r["overrun_to_date"],
                                                           "pct_complete_code": r["pct"], "cost_code": r["cost_code"],
                                                           "overrun_fmt": inr(r["overrun_to_date"])}))
    for ln in mat_lines:
        if ln.theoretical <= 0:
            continue
        rem = ln.remaining_allowable or 0.0
        contexts["material"].append((ln.material, {
            "material": ln.material, "wastage_pct": ln.wastage_pct, "allowable_pct": ln.allowable_pct,
            "excess_value_inr": ln.excess_value_inr,
            "benchmark_p75_wastage_pct": bench.get(ln.material, {}).get("p75", ln.allowable_pct),
            "unaccounted_pct": ln.unaccounted_pct, "unaccounted_value_inr": ln.unaccounted_value_inr,
            "stock_age_days": (as_of - ln.stock_date).days if ln.stock_date else None,
            "surplus_pct_of_remaining": (ln.surplus_qty / rem if rem > 0 else (10.0 if (ln.surplus_qty or 0) > 0 else 0.0)) if ln.surplus_qty is not None else None,
            "surplus_value_inr": ln.surplus_value_inr,
            "excess_value_fmt": inr(ln.excess_value_inr), "unaccounted_value_fmt": inr(ln.unaccounted_value_inr or 0),
            "surplus_value_fmt": inr(ln.surplus_value_inr or 0), "uom": ln.uom,
            "dup_note": (f" {dup_qty[ln.material]:,.0f} {ln.uom} of it matches a suspected duplicate invoice (see PRC-002)."
                         if ln.material in dup_qty else "")}))
    if sch:
        fcs, crash = sch["forecast"], sch["crash"]
        plan_txt = ", ".join(f"{sch['acts'][a].name} -{d:.0f}d" for a, d in crash["plan"].items()) or "none available"
        recovered = sch["forecast"].finish - crash["achieved_finish"]
        for a in fcs.critical:
            act = sch["acts"][a]
            if sch["activity_delay"][a] <= 0.5 or act.actual_finish is not None:
                continue
            if act.actual_start is None and not all(sch["acts"][pp].actual_finish is not None for pp, _ in act.preds):
                continue   # a downstream consequence, not a driver: it is listed inside the driver's alert
            contexts["activity"].append((a, {
                "is_critical": True, "activity_delay_days": sch["activity_delay"][a], "project_delay_days": sch["project_delay_days"],
                "recovery_cost_inr": crash["cost"], "activity": sch["acts"][a].name,
                "downstream": ", ".join(sch["acts"][x].name for x in downstream(sch["acts"], [a])) or "none",
                "recovery_plan": plan_txt, "recovered_days": recovered, "recovery_cost_fmt": inr(crash["cost"]),
                "overhead_saving_fmt": inr(recovered * sch["daily_time_related_cost"])}))
    for o in outliers:
        contexts["invoice_line"].append((o["doc_no"], {"robust_z": o["robust_z"], "excess_paid_inr": o["excess_paid_inr"],
                                                        "doc_no": o["doc_no"], "material": o["material"], "supplier": o["supplier"],
                                                        "excess_paid_fmt": inr(o["excess_paid_inr"])}))
    for grp in dups:
        contexts["invoice_line"].append((grp[0]["doc_no"], {"duplicate_count": len(grp), "amount_inr": grp[0]["amount"],
                                                             "doc_no": grp[0]["doc_no"], "material": grp[0]["material"],
                                                             "supplier": grp[0]["supplier"], "amount_fmt": inr(grp[0]["amount"])}))
    evaluations = []
    for subject, ctxs in contexts.items():
        for rule in rulebook.active(as_of.isoformat(), subject):
            for ref, ctx in ctxs:
                if all(k in ctx for k in rule.inputs):
                    evaluations.append(evaluate(rule, ctx, f"{subject}:{ref}"))
    fired = sorted((e for e in evaluations if e.fired), key=lambda e: (-_severity_rank(e.severity), -(e.impact_inr or 0)))
    inputs_hash = sha256_of({"project": code, "as_of": as_of, "bac": bac, "ev": now["ev"], "ac": now["ac"],
                             "prior": [rc.mean, rc.predictive_sd], "calibration": [cal.grid, cal.bias, cal.var]})
    return {"project": p, "as_of": as_of, "budget": b, "snapshots": snaps, "now": now, "evm": E,
            "reference_class": rc, "calibration": cal, "forecast": fc, "pooled": pooled, "montecarlo": mc,
            "cost_codes": code_rows, "materials": mat_lines, "material_benchmark": bench, "price_outliers": outliers,
            "duplicates": dups, "dq_issues": dq_issues, "dq_score": dq_score, "schedule": sch, "procurement": proc,
            "evaluations": evaluations, "alerts": fired, "inputs_sha256": inputs_hash,
            "engine_version": ENGINE_VERSION, "norm_set": f"{norms.name} v{norms.version} ({norms.status})",
            "training_projects": hist_codes}


def to_db_rows(ds: Dataset, res: dict, rulebook: RuleBook, backtest: dict | None = None) -> dict[str, tuple[list[str], list[list]]]:
    """DB-shaped rows (snapshots, model registry, forecast ledger, rules) for the PostgreSQL round-trip test."""
    from .synth import uid
    tables: dict[str, tuple[list[str], list[list]]] = {}
    snap_rows, code_rows = [], []
    for code in ds.projects:
        p = ds.projects[code]
        for s in snapshots(ds, code):
            if code == res["project"]["project_code"] and s["as_of"] > res["as_of"]:
                continue
            snap_rows.append([uid("snap", code, s["as_of"]), p["project_id"], s["as_of"].isoformat(), ds.budgets[code]["version_id"],
                              round(s["bac"], 2), round(s["pv"], 2), round(s["ev"], 2), round(s["ac"], 2), round(s["pct_planned"], 5),
                              round(s["pct_complete"], 5), _num(s["cpi"]), _num(s["spi"]), _num(s["spi_t"]),
                              res["dq_score"] if code == res["project"]["project_code"] else None, ENGINE_VERSION])
            for cc, bud in ds.budgets[code]["lines"].items():
                code_rows.append([p["project_id"], s["as_of"].isoformat(), cc, bud, round(s["ev_c"][cc], 2), round(s["ac_c"][cc], 2)])
    tables["snap.project_snapshot"] = (["snapshot_id", "project_id", "as_of", "budget_version_id", "bac_inr", "pv_inr", "ev_inr", "ac_inr",
                                        "pct_complete_planned", "pct_complete_actual", "cpi", "spi", "spi_t", "data_quality_score",
                                        "engine_version"], snap_rows)
    tables["snap.cost_code_snapshot"] = (["project_id", "as_of", "cost_code", "budget_inr", "ev_inr", "ac_inr"], code_rows)
    fc, rc, cal = res["forecast"], res["reference_class"], res["calibration"]
    models = [[fc.model_version, "bayesian-normal-update(reference-class prior, CPI observation, LOPO-calibrated error)",
               json.dumps({"grid": cal.grid, "bias": cal.bias, "var": cal.var, "bandwidth": 0.20}),
               "{" + ",".join(res["training_projects"]) + "}", sha256_of(res["training_projects"]),
               json.dumps(backtest["overall"].get("bayes_blend", {}) if backtest else {}), "candidate"]]
    fcst = [[uid("fc", res["project"]["project_code"], res["as_of"], fc.model_version), res["project"]["project_id"],
             res["as_of"].isoformat(), "final_cost", "total", fc.model_version, round(fc.p10, 2), round(fc.p50, 2), round(fc.p90, 2),
             round(fc.prob_over_budget, 4), "INR", "FORECAST", res["inputs_sha256"], json.dumps(fc.explanation(), default=str)]]
    if backtest:
        for fold, info in backtest["folds"].items():
            mv = f"{fc.model_version}+lopo-{fold}"
            models.append([mv, "same method, fold excludes the held-out project", json.dumps({"held_out": fold}),
                           "{" + ",".join(info["training"]) + "}", sha256_of(info["training"]), "{}", "candidate"])
            for f in info["forecasts"]:
                fcst.append([uid("fc", fold, f["as_of"], mv), ds.projects[fold]["project_id"], f["as_of"].isoformat(), "final_cost", "total",
                             mv, round(f["p10"], 2), round(f["p50"], 2), round(f["p90"], 2), round(f["prob_over_budget"], 4),
                             "INR", "FORECAST", sha256_of(f), json.dumps({"mode": "backtest", "x": f["x"]})])
    tables["snap.model_version"] = (["model_version_id", "method", "params", "training_projects", "training_sha256", "validation", "status"], models)
    tables["snap.forecast"] = (["forecast_id", "project_id", "as_of", "target", "subject", "model_version_id", "p10", "p50", "p90",
                                "prob_exceed_budget", "unit", "value_kind", "inputs_sha256", "explanation"], fcst)
    tables["rules.rule_definition"] = (["rule_id", "version", "title", "module", "subject", "body_toml", "body_sha256", "status",
                                        "effective_from", "owner"],
                                       [[r.id, r.version, r.title, r.module, r.subject, r.source_text, r.body_sha256, r.status,
                                         r.effective_from, r.owner] for r in rulebook.rules])
    tables["rules.rule_evaluation"] = (["evaluation_id", "rule_id", "version", "project_id", "as_of", "subject_ref", "fired", "severity",
                                        "inputs", "outputs", "evidence_sha256"],
                                       [[uid("ev", e.rule_id, e.version, e.subject_ref, res["as_of"]), e.rule_id, e.version,
                                         res["project"]["project_id"], res["as_of"].isoformat(), e.subject_ref, str(e.fired).lower(), e.severity,
                                         json.dumps(e.inputs, default=str), json.dumps({"row": e.row_label, "impact_inr": e.impact_inr,
                                                                                       "recommendation": e.recommendation}, default=str),
                                         e.evidence_sha256] for e in res["evaluations"]])
    return tables


def _num(x: float) -> float | None:
    return None if x is None or (isinstance(x, float) and (math.isnan(x) or math.isinf(x))) else round(x, 6)
