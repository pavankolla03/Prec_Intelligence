"""Multi-factor what-if for one project: several changes at once, propagated to sales, price, cost, schedule and cash.

How each kind of change propagates (all Monte Carlo over the uncertainty of the effect, `runs` draws, fixed seed):
  - A measurable variable (datamap.DATA_MAP): through the coefficient our data estimates (effects.fits), drawn from
    N(coef, se). Sales-panel variables move bookings (log-rate); price variables move price realisation; cost
    variables move the overrun fraction on the remaining budget; schedule variables move the slip on the remaining
    duration.
  - brent_pct and steel_pct: through the material driver engine (services.scenario.run_scenario, which uses
    pi_engine.drivers pass-through on the project's remaining material purchases).
  - cement_pct, sand_price_pct, labour_wage_pct: the change x the item's share of the remaining budget
    (COST_SHARE, an assumption to replace with the project's own cost breakdown), with a pass-through drawn from
    N(1, 0.25).
  - A catalogue factor id with no data variable ("research only"): the change is read as a shock in standard
    deviations of the factor; each target it affects moves by prior mean x shock x the target's portfolio spread,
    with the prior SD as uncertainty. Labelled "research prior": direction from research, size an assumption.

Cash over the horizon = extra receipts (change in bookings x average flat price x COLLECTED_IN_HORIZON) minus the
cost change spent inside the horizon (cost impact x the share of the remaining duration the horizon covers).
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np

from pi_mvp.factors import effects as E
from pi_mvp.factors import towers as TW
from pi_mvp.factors.datamap import ALIASES, DATA_MAP, MODELS, PRICE_INPUTS
from pi_mvp.knowledge import catalogue

COST_SHARE = {"cement_pct": 0.07, "sand_price_pct": 0.03, "labour_wage_pct": 0.25}     # [Assumption] of remaining
COLLECTED_IN_HORIZON = 0.30       # [Assumption] share of a new booking's price collected within the horizon (CLP)
RECENT_MONTHS = 6
SEED = 2026
_TARGET_KEYS = ("sales_velocity", "price_realisation", "cost", "schedule", "cash")


def _months_between(a: str, b: str) -> float:
    return max((date.fromisoformat(b) - date.fromisoformat(a)).days / 30.44, 0.0)


def baseline(repo, project_id: str) -> dict:
    """What the changes act on: recent bookings, flat price, remaining budget and remaining duration."""
    p = repo.project(project_id)
    sales = repo.sales_monthly(project_id)
    months = sorted({r["month"] for r in sales})[-RECENT_MONTHS:]
    recent = [r["bookings"] for r in sales if r["month"] in months]
    monthly = sum(recent) / max(len(months), 1)
    units = repo.units(project_id)
    price = float(np.mean([u["price"] for u in units])) if units else 0.0
    progress = repo.progress_by_head(project_id)
    remaining = sum(b["budget"] * (1 - progress.get((b["head"], b["location"]), 0.0))
                    for b in repo.budget_lines(project_id))
    data_date = p.get("data_date") or "2026-11-01"
    rem_months = _months_between(data_date, p["target_handover"]) if p.get("target_handover") else 12.0
    return {"project_id": project_id, "monthly_bookings": monthly, "avg_flat_price": price,
            "remaining_budget": float(remaining), "remaining_months": rem_months, "data_date": data_date,
            "unsold_units": sum(1 for u in units if u.get("sold_month") is None)}


def _resolve(name: str, value: float) -> tuple[str, float, str]:
    """(key, value, kind) for one change: kind is variable, marketing, price_input or research."""
    key = name.strip()
    if key in ALIASES:
        key, mult = ALIASES[key]
        value *= mult
    if key == "marketing_spend_pct":
        return "marketing_spend_lakh", math.log1p(value / 100.0), "variable"
    if key in DATA_MAP:
        return key, value, "variable"
    if key in PRICE_INPUTS:
        return key, value, "price_input"
    try:
        f = catalogue.factor(key)
    except KeyError:
        raise ValueError(f"unknown change {name!r}: use a measurable variable ({', '.join(sorted(DATA_MAP))}), one of "
                         f"{', '.join(sorted(PRICE_INPUTS))}, marketing_spend_pct, or a catalogue factor id") from None
    return f["id"], value, "research"


def _spread(repo) -> dict[str, float]:
    """Portfolio spread of each target, used to size research-only shocks."""
    table = TW.tower_table(repo)
    def sd(k):
        vals = [t[k] for t in table if t[k] is not None]
        return float(np.std(vals)) if vals else 0.0
    sv = [math.log(t["sales_velocity"]) for t in table if t["sales_velocity"]]
    return {"sales_velocity": float(np.std(sv)), "price_realisation": sd("price_realisation"),
            "cost": sd("cost_overrun"), "schedule": sd("slip")}


def what_if(repo, changes: dict[str, float], project_id: str = "P15", horizon_months: int = 12, runs: int = 2000,
            settings=None) -> dict:
    """Impacts of all `changes` together on the project, with P10/P50/P90 and per-change contributions."""
    if not changes:
        raise ValueError("give at least one change, e.g. {'home_loan_rate': 1.0}")
    horizon = int(max(1, min(int(horizon_months), 60)))
    base = baseline(repo, project_id)
    rng = np.random.default_rng(SEED)
    fits = E.fits(repo)
    spread = _spread(repo)
    # per target: draws of the change in log bookings / price realisation / overrun fraction / slip fraction
    acc = {k: np.zeros(runs) for k in ("sales_log", "price", "overrun", "slip", "cost_rupees")}
    parts, notes = [], []
    for name, raw in changes.items():
        key, value, kind = _resolve(name, float(raw))
        part = {"change": name, "input": float(raw), "key": key, "kind": kind, "basis": "", "impacts": {}}
        if kind == "variable":
            part["basis"] = "our data"
            for model in DATA_MAP[key]["models"]:
                b, se = fits[model]["coef"][key], fits[model]["se"][key]
                draw = rng.normal(b, se, runs) * value
                slot = {"sales_panel": "sales_log", "unit_hazard": None, "price_realisation": "price",
                        "cost_overrun": "overrun", "schedule_slip": "slip"}[model]
                if slot is None:
                    notes.append(f"{key} acts on single flats; use sales_diagnosis for flat-level effects")
                    continue
                acc[slot] += draw
                part["impacts"][MODELS[model]["target"]] = float(np.median(draw))
        elif kind == "price_input":
            part["basis"] = "material driver engine" if key in ("brent_pct", "steel_pct") else "cost share [Assumption]"
            if key in COST_SHARE:
                draw = base["remaining_budget"] * COST_SHARE[key] * value / 100 * rng.normal(1.0, 0.25, runs)
            else:
                draw = _driver_draws(repo, settings, project_id, key, value, runs, rng)
            acc["cost_rupees"] += draw
            part["impacts"]["cost_rupees"] = float(np.median(draw))
        else:
            part["basis"] = "research prior"
            f = catalogue.factor(key)
            for target, a in f.get("affects", {}).items():
                if target not in spread:
                    continue
                sign = {"+": 1, "-": -1}.get(a.get("direction"), 0)
                mean = sign * E.PRIOR_MEAN.get(a.get("strength") or "low", 0.05) * value * spread[target]
                draw = rng.normal(mean, E.PRIOR_SD * abs(value) * spread[target], runs)
                slot = {"sales_velocity": "sales_log", "price_realisation": "price", "cost": "overrun",
                        "schedule": "slip"}[target]
                acc[slot] += draw
                part["impacts"][target] = float(np.median(draw))
        parts.append(part)

    share_in_horizon = min(1.0, horizon / max(base["remaining_months"], 1.0))
    sales_mult = np.exp(acc["sales_log"])
    extra_bookings = base["monthly_bookings"] * horizon * (sales_mult - 1)
    extra_bookings = np.maximum(extra_bookings, -base["monthly_bookings"] * horizon)
    cost = acc["overrun"] * base["remaining_budget"] + acc["cost_rupees"]
    slip_days = acc["slip"] * base["remaining_months"] * 30.44
    cash = extra_bookings * base["avg_flat_price"] * COLLECTED_IN_HORIZON - cost * share_in_horizon
    q = lambda x: {"p10": float(np.percentile(x, 10)), "p50": float(np.percentile(x, 50)),
                   "p90": float(np.percentile(x, 90))}
    impacts = {
        "sales_velocity": {"unit": "fraction change in bookings per month", **q(sales_mult - 1),
                           "bookings_over_horizon": q(extra_bookings)},
        "price_realisation": {"unit": "change in achieved / list price (fraction)", **q(acc["price"])},
        "cost": {"unit": "rupees on the remaining budget", **q(cost)},
        "schedule": {"unit": "days on the remaining duration", **q(slip_days)},
        "cash": {"unit": "rupees over the horizon (receipts minus payments)", **q(cash)},
    }
    return {"project_id": project_id, "horizon_months": horizon, "runs": runs, "baseline": base,
            "changes": parts, "impacts": impacts, "notes": sorted(set(notes)),
            "assumptions": {"cost_share": COST_SHARE, "collected_in_horizon": COLLECTED_IN_HORIZON,
                            "share_of_remaining_duration_in_horizon": share_in_horizon}}


def _driver_draws(repo, settings, project_id: str, key: str, value: float, runs: int, rng) -> np.ndarray:
    """Cost draws for a Brent or steel change, from the scenario service's P10/P50/P90 (a fitted normal)."""
    from pi_mvp.services.scenario import run_scenario
    if settings is None:
        from pi_mvp.config import Settings
        settings = Settings.from_env(llm_provider="offline")
    out = run_scenario(repo, settings, project_id, value if key == "brent_pct" else 0.0,
                       value if key == "steel_pct" else 0.0)
    t = out["data"]["totals"]
    sd = max((t["p90"] - t["p10"]) / (2 * 1.2816), 1.0)
    return rng.normal(t["p50"], sd, runs)
