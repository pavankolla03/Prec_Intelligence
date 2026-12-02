"""External-driver stress test: what an oil (and steel raw-material) shock does to a project's remaining material cost.

Method in plain words (pi_engine.drivers, the same steps as the v0.3 demo):
  1. Pass-through, learned from purchase history. For each material, the monthly change in the firm's own purchase
     rate (GRNs) is regressed on Brent's change at lags 0–2 months, with a control for the material's own non-oil
     factor (steel raw materials for steel, cement demand for cement, none for bitumen and diesel). The long-run
     elasticity is the sum of the lag coefficients, with its standard error. Estimated once per process.
  2. The scenario is a level path for Brent (and, optionally, for steel's raw-material factor): the change is held
     for `hold_months` from `start_month`, then fades linearly over `fade_months`. Each material's rate moves by its
     lag polynomial; the cost impact applies only to quantities still to be bought and not locked at a fixed rate.
  3. Ranges: Monte Carlo (4,000 runs, seed 1) draws the lag coefficients from their estimated distribution and the
     shock size from a ±30% scenario uncertainty, giving P10/P50/P90. The point estimate (mean coefficients) gives
     the quarterly profile.
  4. Levers, each with its expected (P50) net effect: a 9-month steel rate lock at a 2% premium, forward-buying steel
     within a 300 MT storage cap, deferring the bitumen package by 3 months at ₹2 L per month of delay, and the price
     rise on unsold flats that would recover the P50 (with its effect on booking speed from the sales model).
  5. Combined figures, so nobody has to add numbers by hand:
       - loss after the shock (live projects): the forecast loss draws of loss_outlook (EAC − budget, 20,000 draws,
         seed 11) plus this scenario's impact draws, paired draw by draw; its P10/P50/P90 (not the sum of medians);
       - the 3-month changes the shock implies for each material's purchase rate (point response at the third month)
         and for Brent: the situation to search past steel-spike cases with (data.similar_cases_situation).
The baseline is flat rates at today's level (an assumption). A scenario is a stress test whose size the user sets,
not a forecast of the event.
"""
from __future__ import annotations

import math
import re

import numpy as np
from pi_engine import drivers as D

from pi_mvp import fmt
from pi_mvp.config import Settings
from pi_mvp.data.repository import Repository
from pi_mvp.services.loss import forecast_loss_draws
from pi_mvp.services.sales import all_units, price_coefficient

CONTROLS = {"steel": "steel_raw", "cement": "cement_dem"}     # each material's own non-oil factor; others have none
MAX_LAG = 2
SIM_RUNS, SIM_SEED = 4000, 1
CHANGE_RANGE = (-80.0, 300.0)                                 # accepted % change for Brent and steel inputs
MAX_WINDOW = 36                                               # months, for hold and fade
LOCK_MONTHS, LOCK_PREMIUM = 9, 0.02
STORAGE_CAP_MT = 300.0
DEFER_MONTHS, DEFER_COST_PER_MONTH = 3, 2e5
_MONTH = re.compile(r"^\d{4}-(0[1-9]|1[0-2])$")

_PASS_THROUGH: dict[str, dict[str, D.PassThrough]] = {}


def pass_through(repo: Repository) -> dict[str, D.PassThrough]:
    """Per-material pass-through from Brent, estimated once per process from GRN rates and the driver index."""
    key = str(repo.engine.url)
    if key not in _PASS_THROUGH:
        rates, drv = repo.purchase_rates(), repo.driver_index()
        at = {m: i for i, m in enumerate(drv["months"])}
        pts = {}
        for mat in sorted(k for k in rates if k != "months"):
            idx, series = zip(*[(at[mo], r) for mo, r in zip(rates["months"], rates[mat])
                                if r is not None and mo in at])
            ctrl = CONTROLS.get(mat)
            pts[mat] = D.estimate(list(series), [drv["brent"][i] for i in idx],
                                  [drv[ctrl][i] for i in idx] if ctrl else None, MAX_LAG, mat)
        _PASS_THROUGH[key] = pts
    return _PASS_THROUGH[key]


# ------------------------------------------------------------------ inputs
def _month_range(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    out = []
    while f"{y:04d}-{m:02d}" <= end:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def _number(name: str, value: object, lo: float, hi: float) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{name} must be a number, got {value!r}")
    if not lo <= value <= hi:
        raise ValueError(f"{name} = {value} is outside the accepted range {lo:g} … {hi:g}")
    return float(value)


def _months_arg(name: str, value: object) -> int:
    v = _number(name, value, 0, MAX_WINDOW)
    if v != int(v):
        raise ValueError(f"{name} must be a whole number of months, got {value!r}")
    return int(v)


def _plan(repo: Repository, project_id: str) -> tuple[list[str], dict, dict[str, float], dict[str, str]]:
    """Remaining quantities on a contiguous month axis, fixed-rate shares, current rates and units of measure."""
    try:
        repo.project(project_id)
    except KeyError as e:
        raise ValueError(f"unknown project {project_id!r}") from e
    plan = repo.material_plan(project_id)
    if not plan["months"]:
        raise ValueError(f"project {project_id} has no remaining material plan (completed or not loaded)")
    months = _month_range(plan["months"][0], plan["months"][-1])
    pos = {m: i for i, m in enumerate(plan["months"])}
    qty, fixed = {}, {}
    for mat in plan["qty"]:
        qty[mat] = np.array([plan["qty"][mat][pos[m]] if m in pos else 0.0 for m in months])
        fixed[mat] = np.array([plan["fixed"][mat][pos[m]] if m in pos else 0.0 for m in months])
    return months, {"qty": qty, "fixed": fixed}, dict(plan["current_rate"]), dict(plan["uom"])


def _shock(months: list[str], start: str, change: float, hold: int, fade: int) -> np.ndarray:
    """Log deviation of a driver over the plan months; a shock that started earlier is already partly through."""
    if change == 0:
        return np.zeros(len(months))
    axis = _month_range(min(start, months[0]), months[-1])
    lvl = dict(zip(axis, D.shock_path(axis, start, change, hold, fade)))
    return np.array([lvl[m] for m in months])


def _plain(d: dict) -> dict:
    """A lever's working with numpy scalars turned into plain JSON numbers."""
    def conv(v: object) -> object:
        if isinstance(v, (bool, str)) or v is None:
            return v
        return int(v) if isinstance(v, (int, np.integer)) else float(v)
    return {k: conv(v) for k, v in d.items()}


# ------------------------------------------------------------------ levers
def _levers(exposure: dict, rates: dict[str, float], resp: dict[str, np.ndarray], start: int) -> list[dict]:
    """Deterministic what-ifs on the point response, ranked by expected net effect (negative = do not do it)."""
    q, f = exposure["qty"], exposure["fixed"]
    out = []
    if "steel" in resp:
        lock = D.lever_rate_lock(q["steel"], rates["steel"], resp["steel"], f["steel"], start, LOCK_MONTHS,
                                 LOCK_PREMIUM)
        out.append({"lever": f"Rate contract on steel for the next {LOCK_MONTHS} months at a "
                              f"{fmt.pct(LOCK_PREMIUM, 0)} premium", "material": "steel", "net": lock["net"],
                    "detail": f"avoids {fmt.inr(lock['avoided'])}, premium {fmt.inr(lock['premium_paid'])}",
                    "working": _plain(lock)})
        fb = D.lever_forward_buy(q["steel"], rates["steel"], resp["steel"], f["steel"], start,
                                 storage_cap=STORAGE_CAP_MT)["best"]
        horizon = (f"for the next {fb['months']} months" if fb["months"] else "(no horizon beats buying as needed)")
        out.append({"lever": f"Forward-buy steel {horizon} at today's rate (site storage cap {STORAGE_CAP_MT:.0f} MT)",
                    "material": "steel", "net": fb["net"], "working": _plain(fb),
                    "detail": f"{fb['qty']:.0f} MT; avoided rise {fmt.inr(fb['gain'])}, carry and handling "
                              f"{fmt.inr(fb['carry'])}"})
    if "bitumen" in resp:
        dfr = D.lever_defer(q["bitumen"], rates["bitumen"], resp["bitumen"], f["bitumen"], DEFER_MONTHS,
                            DEFER_COST_PER_MONTH)
        out.append({"lever": f"Defer bitumen road works by {DEFER_MONTHS} months", "material": "bitumen",
                    "net": dfr["net"], "working": _plain(dfr),
                    "detail": f"impact {fmt.inr(dfr['impact_before'])} → {fmt.inr(dfr['impact_after'])}, minus delay "
                              f"cost {fmt.inr(dfr['delay_cost'])}"})
    for lv in out:
        lv["net"] = float(lv["net"])
        lv["recommended"] = lv["net"] > 0
    return sorted(out, key=lambda r: -r["net"])


def _price_recovery(repo: Repository, project_id: str, cost: float) -> dict | None:
    """Price rise on the project's unsold flats that recovers `cost`, and its booking-speed multiplier."""
    unsold = [u for u in all_units(repo) if u["project"] == project_id and u["sold_month"] is None]
    value = float(sum(u["price"] for u in unsold))
    if cost <= 0 or value <= 0:
        return None
    pr = D.price_rise_to_recover(cost, value, price_coefficient(repo))
    return {"price_rise": pr["price_rise"], "hazard_multiplier": pr["hazard_multiplier"], "unsold_units": len(unsold),
            "unsold_value": value, "cost_recovered": cost}


# ------------------------------------------------------------------ combined figures
def _implied_changes(resp: dict[str, np.ndarray], lvl: np.ndarray, start: int) -> tuple[dict[str, float], float]:
    """Each material's purchase-rate change and Brent's level change over the shock's first 3 months (point path):
    the change from the month before the shock to its third month, as the case base measures steel_3m and brent_3m."""
    i = min(start + 2, len(lvl) - 1)
    return {m: float(np.exp(r[i]) - 1) for m, r in resp.items()}, float(np.exp(lvl[i]) - 1)


def similar_cases_situation(repo: Repository, project_id: str, brent_change_pct: float,
                            steel_inputs_change_pct: float = 0, start_month: str = "2027-01", hold_months: int = 6,
                            fade_months: int = 4) -> dict[str, float]:
    """The past-case situation a shock implies (steel_3m from the steel purchase-rate response, brent_3m from the
    Brent path, over the shock's first 3 months; rises only), without running the Monte Carlo. The same figures as
    run_scenario's data.similar_cases_situation."""
    brent = _number("brent_change_pct", brent_change_pct, *CHANGE_RANGE)
    steel = _number("steel_inputs_change_pct", steel_inputs_change_pct, *CHANGE_RANGE)
    hold, fade = _months_arg("hold_months", hold_months), _months_arg("fade_months", fade_months)
    months, _, rates, _ = _plan(repo, project_id)
    start_month = start_month if start_month <= months[-1] else months[-1]
    pts = {m: pt for m, pt in pass_through(repo).items() if m in rates}
    lvl = _shock(months, start_month, brent / 100, hold, fade)
    ctrl = _shock(months, start_month, steel / 100, hold, fade) if steel and "steel" in pts else np.zeros(len(months))
    resp = {m: D.response(pt.lags, lvl) + (pt.control * ctrl if m == "steel" else 0) for m, pt in pts.items()}
    implied, brent_3m = _implied_changes(resp, lvl, months.index(max(start_month, months[0])))
    return _situation(implied, brent_3m)


def _situation(implied: dict[str, float], brent_3m: float) -> dict[str, float]:
    return {k: round(v, 4) for k, v in (("steel_3m", implied.get("steel")), ("brent_3m", brent_3m))
            if v is not None and v > 0}                       # a rise is what a past steel spike looks like


def _loss_after(repo: Repository, project_id: str, shock_draws: np.ndarray) -> dict | None:
    """Forecast loss after the shock: loss_outlook's loss draws + the shock's draws, paired draw by draw."""
    base = forecast_loss_draws(repo, project_id)
    if base is None:
        return None
    loss, budget = base
    shock = np.resize(np.asarray(shock_draws, float), loss.shape)       # independent draws, tiled to the same count
    combined = loss + shock
    q = lambda x: {f"p{p}": float(np.percentile(x, p)) for p in (10, 50, 90)}   # noqa: E731
    return {**q(combined), "before": q(loss), "budget": budget,
            "p_loss": float((combined > 0).mean()), "p_loss_before": float((loss > 0).mean())}


# ------------------------------------------------------------------ outputs
def _quarters(months: list[str], monthly: np.ndarray) -> list[dict]:
    q: dict[str, float] = {}
    for mo, v in zip(months, monthly):
        key = f"{mo[:4]} Q{(int(mo[5:]) - 1) // 3 + 1}"
        q[key] = q.get(key, 0.0) + float(v)
    return [{"quarter": k, "impact": v} for k, v in q.items()]


def _elasticity_rows(pts: dict[str, D.PassThrough]) -> list[dict]:
    return [{"material": m, "lags": [float(b) for b in pt.lags], "long_run": pt.long_run, "long_run_se": pt.long_run_se,
             "control": pt.control, "control_driver": CONTROLS.get(m), "r2": pt.r2, "months": pt.n}
            for m, pt in pts.items()]


def _tables(elast: list[dict], totals: dict, by_mat: dict, quarters: list[dict], levers: list[dict]) -> list[dict]:
    return [
        fmt.table("Pass-through learned from purchase history (Δlog rate on Δlog Brent)",
                  ["Material", "Lag 0", "Lag 1", "Lag 2", "Long-run elasticity", "s.e.", "Non-oil factor coef", "R²",
                   "Months"],
                  [[e["material"], *[f"{b:.3f}" for b in e["lags"]], f"{e['long_run']:.3f}", f"{e['long_run_se']:.3f}",
                    f"{e['control']:.3f}" if e["control_driver"] else "—", f"{e['r2']:.2f}", e["months"]]
                   for e in elast]),
        fmt.table(f"Cost impact on remaining materials (Monte Carlo, {SIM_RUNS:,} runs)", ["", "P10", "P50", "P90"],
                  [["Total", fmt.inr(totals["p10"]), fmt.inr(totals["p50"]), fmt.inr(totals["p90"])]]
                  + [[m, fmt.inr(v["p10"]), fmt.inr(v["p50"]), fmt.inr(v["p90"])] for m, v in by_mat.items()]),
        fmt.table("When it lands (point estimate)", ["Quarter", "Impact"],
                  [[q["quarter"], fmt.inr(q["impact"])] for q in quarters if abs(q["impact"]) >= 1]),
        fmt.table("Levers ranked by expected (P50) net effect", ["Lever", "Net effect", "Working", "Verdict"],
                  [[lv["lever"], fmt.inr(lv["net"]), lv["detail"], "do it" if lv["recommended"] else "don't"]
                   for lv in levers]),
    ]


def _describe(brent: float, steel: float, start: str, hold: int, fade: int) -> str:
    text = f"Brent {brent:+g}% from {start} for {hold} months, fading over {fade}"
    return text + (f", with steel raw materials {steel:+g}%" if steel else "")


def run_scenario(repo: Repository, settings: Settings, project_id: str, brent_change_pct: float,
                 steel_inputs_change_pct: float = 0, start_month: str = "2027-01", hold_months: int = 6,
                 fade_months: int = 4) -> dict:
    """Stress-test a project's remaining material cost for an external shock, with ranges, timing and levers."""
    brent = _number("brent_change_pct", brent_change_pct, *CHANGE_RANGE)
    steel = _number("steel_inputs_change_pct", steel_inputs_change_pct, *CHANGE_RANGE)
    hold, fade = _months_arg("hold_months", hold_months), _months_arg("fade_months", fade_months)
    if (brent or steel) and hold + fade == 0:
        raise ValueError("hold_months + fade_months must be at least 1 for a non-zero change")
    if not isinstance(start_month, str) or not _MONTH.match(start_month):
        raise ValueError(f"start_month must be YYYY-MM, got {start_month!r}")
    months, exposure, rates, uom = _plan(repo, project_id)
    if start_month > months[-1]:
        raise ValueError(f"start_month {start_month} is after the last planned purchase month {months[-1]}")
    pts = {m: pt for m, pt in pass_through(repo).items() if m in rates}
    lvl = _shock(months, start_month, brent / 100, hold, fade)
    control_lvl = {"steel": _shock(months, start_month, steel / 100, hold, fade)} if steel and "steel" in pts else None

    point = D.scenario(pts, exposure, rates, lvl, control_lvl=control_lvl)
    mc = D.simulate(pts, exposure, rates, lvl, n=SIM_RUNS, seed=SIM_SEED, control_lvl=control_lvl)
    totals = {"p10": mc["p10"], "p50": mc["p50"], "p90": mc["p90"], "point": point["total"],
              "peak_cumulative_p90": mc["peak_cum_p90"]}
    by_mat = {m: {"p10": float(v[0]), "p50": float(v[1]), "p90": float(v[2])} for m, v in mc["by_material"].items()}
    remaining = float(sum((exposure["qty"][m] * rates[m]).sum() for m in pts))
    share = totals["p50"] / remaining if remaining else 0.0
    quarters = _quarters(months, point["monthly"])
    resp = {m: D.response(pt.lags, lvl) + pt.control * (control_lvl or {}).get(m, np.zeros(len(months)))
            for m, pt in pts.items()}
    start = months.index(max(start_month, months[0]))
    levers = _levers(exposure, rates, resp, start)
    price = _price_recovery(repo, project_id, totals["p50"])
    elast = _elasticity_rows(pts)
    label = _describe(brent, steel, start_month, hold, fade)
    implied, brent_3m = _implied_changes(resp, lvl, start)
    situation = _situation(implied, brent_3m)
    after = _loss_after(repo, project_id, mc["total_draws"])

    summary = [
        "P50 by material: " + "; ".join(f"{m} {fmt.inr(v['p50'])}" for m, v in
                                        sorted(by_mat.items(), key=lambda kv: -kv[1]["p50"])) + ".",
        f"Remaining spend on these materials at today's rates: {fmt.inr(remaining)}; the P50 is "
        f"{fmt.pct(share)} of it.",
    ]
    landed = [q for q in quarters if abs(q["impact"]) >= 1]
    if landed:
        peak = max(landed, key=lambda q: abs(q["impact"]))
        summary.append(f"When it lands: the largest quarter is {peak['quarter']} ({fmt.inr(peak['impact'])} of a "
                       f"{fmt.inr(totals['point'])} point estimate).")
    good = [lv for lv in levers if lv["recommended"]]
    if good:
        summary.append(f"Best lever: {good[0]['lever']}, expected net {fmt.inr(good[0]['net'])}.")
    summary += [f"Not worth it: {lv['lever']} (net {fmt.inr(lv['net'])})." for lv in levers if not lv["recommended"]]
    if price:
        summary.append(f"Recovering the P50 through price needs a {fmt.pct(price['price_rise'], 2)} rise on "
                       f"{price['unsold_units']} unsold flats ({fmt.inr(price['unsold_value'])}); bookings would "
                       f"slow to {fmt.pct(price['hazard_multiplier'])} of the current pace.")
    if after:
        summary.insert(0, _loss_after_line(project_id, after))
    if implied:
        summary.append("Implied 3-month change in purchase rates (first 3 months of the shock): "
                       + "; ".join(f"{m} {v:+.1%}" for m, v in sorted(implied.items(), key=lambda kv: -kv[1]))
                       + (f"; Brent {brent_3m:+.1%}." if brent_3m else "."))
    if situation:
        summary.append("Past-case situation for this shock (find_similar_cases): "
                       + ", ".join(f"{k} {v:g}" for k, v in situation.items()) + ".")
    headline = (f"{label}: P50 cost impact {fmt.inr(totals['p50'])} on {project_id}'s remaining materials "
                f"(P10 {fmt.inr(totals['p10'])}, P90 {fmt.inr(totals['p90'])}), {fmt.pct(share)} of remaining "
                "material spend.")
    if after:
        headline += (f" Forecast {_loss_word(after['p50'])} after the shock {fmt.inr(abs(after['p50']))} at P50 "
                     f"({fmt.inr(abs(after['before']['p50']))} before it).")
    caveats_after = (["Loss after the shock = loss_outlook's forecast loss + this impact, combined draw by draw. Past "
                      "overrun in the loss forecast already includes the ordinary price escalation of completed "
                      "projects, so part of the shock may be counted twice: read it as leaning high."]
                     if after else [])
    return {
        "tool": "run_scenario", "project_id": project_id,
        "headline": headline,
        "summary": summary,
        "tables": _tables(elast, totals, by_mat, quarters, levers),
        "data": {"inputs": {"brent_change_pct": brent, "steel_inputs_change_pct": steel, "start_month": start_month,
                            "hold_months": hold, "fade_months": fade},
                 "months": months, "elasticities": elast, "totals": totals, "by_material": by_mat,
                 "by_quarter": quarters, "monthly_point": [float(v) for v in point["monthly"]],
                 "remaining_spend": remaining, "share_of_remaining": share,
                 "levers": levers,
                 "price_recovery": price, "current_rates": rates, "uom": uom,
                 "loss_after_shock": after, "implied_3m_change": {**implied, "brent": brent_3m},
                 "similar_cases_situation": situation},
        "evidence": [
            f"Pass-through regressions on {min(e['months'] for e in elast)} months of GRN purchase rates vs Brent "
            f"(lags 0–{MAX_LAG}), controlling for steel raw materials (steel) and cement demand (cement).",
            f"Monte Carlo: {SIM_RUNS:,} runs, seed {SIM_SEED}; lag coefficients drawn from their estimated covariance, "
            "shock size scaled by N(1, 0.3).",
            "Impact = remaining quantity × current rate × (rate change) × (1 − share locked at a fixed rate).",
            f"Levers: rate lock {LOCK_MONTHS} months at {fmt.pct(LOCK_PREMIUM, 0)} premium; forward-buy within "
            f"{STORAGE_CAP_MT:.0f} MT storage; bitumen deferral {DEFER_MONTHS} months at "
            f"{fmt.inr(DEFER_COST_PER_MONTH)} per month; price elasticity from the time-to-sale model on all flats.",
        ],
        "caveats": [
            "A stress test of the size you set, not a forecast of the event; the baseline is flat rates at today's "
            "level.",
            "Pass-through is learned from past purchase history and may differ in a new kind of shock.",
            "Only steel, cement, bitumen and diesel in the remaining material plan are covered; other inputs are not.",
            *caveats_after,
        ],
    }


def _loss_word(x: float) -> str:
    return "loss" if x >= 0 else "saving"


def _loss_after_line(project_id: str, after: dict) -> str:
    before = after["before"]
    return (f"Forecast {_loss_word(after['p50'])} after the shock (loss_outlook + this impact, combined draw by draw): "
            f"{fmt.inr(abs(after['p50']))} at P50 (P10 {fmt.inr(after['p10'])}, P90 {fmt.inr(after['p90'])}); "
            f"P(loss) {fmt.pct(after['p_loss'])}. Before the shock: {fmt.inr(abs(before['p50']))} at P50 "
            f"(P10 {fmt.inr(before['p10'])}, P90 {fmt.inr(before['p90'])}).")

