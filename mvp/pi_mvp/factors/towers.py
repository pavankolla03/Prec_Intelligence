"""The 45 towers side by side: their outcomes, their factor values, and why one tower differs from the portfolio.

Tower outcomes:
  - sales_velocity: bookings per month while the tower was on sale (pi_sales_monthly);
  - price_realisation: achieved / list price - 1 (pi_tower_profile);
  - slip: actual (or forecast) / planned construction duration - 1 (pi_tower_profile);
  - cost_overrun: final cost / budget - 1 of the tower's project (completed projects only; head outcomes are kept
    per project, not per tower).

Attribution of a tower's sales-velocity gap: gap = log(tower velocity) - mean over towers of log(velocity). Each
sales-panel variable contributes beta x (tower mean of x - portfolio mean of x), with beta from the joint Poisson
model (effects.fits). What the variables do not explain is the "unexplained" remainder (site-specific causes such as
an approach road, or noise).
"""
from __future__ import annotations

import math
from datetime import date

import numpy as np

from pi_mvp.factors import effects as E
from pi_mvp.factors.datamap import DATA_MAP, MODEL_VARIABLES

TOWER_TARGETS = {"sales_velocity": "bookings per month on sale", "price_realisation": "achieved / list price - 1",
                 "slip": "construction slip (actual / planned - 1)", "cost_overrun": "project cost overrun"}
ALIASES = {"schedule": "slip", "cost": "cost_overrun", "sales": "sales_velocity"}
HIGHER_IS_BETTER = {"sales_velocity": True, "price_realisation": True, "slip": False, "cost_overrun": False}
_CACHE: dict[str, list[dict]] = {}


def _days(a: str, b: str) -> int:
    return (date.fromisoformat(b) - date.fromisoformat(a)).days


def tower_table(repo) -> list[dict]:
    """All towers with their outcomes and key factor values (cached per database)."""
    key = E.cache_key(repo)
    if key in _CACHE:
        return _CACHE[key]
    panel = E.fits(repo)["sales_panel"]
    rows, cols = panel["rows"], panel["cols"]
    variables = MODEL_VARIABLES["sales_panel"]
    by_tower: dict[tuple, list[int]] = {}
    for i, r in enumerate(rows):
        by_tower.setdefault((r["project_id"], r["tower"]), []).append(i)
    overrun: dict[str, list[float]] = {}
    for h in repo.head_outcomes_v4():
        overrun.setdefault(h["project_id"], [0.0, 0.0])
        overrun[h["project_id"]][0] += h["final_cost"]
        overrun[h["project_id"]][1] += h["budget"]
    out = []
    for t in repo.tower_profiles():
        idx = by_tower.get((t["project_id"], t["tower"]), [])
        bookings = [rows[i]["bookings"] for i in idx]
        planned = _days(t["construction_start"], t["planned_finish"])
        fc = overrun.get(t["project_id"])
        out.append({
            "project_id": t["project_id"], "tower": t["tower"], "key": f"{t['project_id']}-{t['tower']}",
            "months_on_sale": len(idx), "bookings": int(sum(bookings)),
            "monthly_bookings": [int(b) for b in bookings],
            "sales_velocity": float(np.mean(bookings)) if bookings else None,
            "price_realisation": t["achieved_price_sft"] / t["list_price_sft"] - 1,
            "slip": _days(t["construction_start"], t["finish"]) / planned - 1 if planned > 0 else None,
            "slip_days": t["slip_days"], "cost_overrun": (fc[0] / fc[1] - 1) if fc else None,
            "floors": t["floors"], "launch_month": t["launch_month"], "list_price_sft": t["list_price_sft"],
            "factors": {v: float(np.mean(cols[v][idx])) for v in variables} if idx else {},
        })
    _CACHE[key] = out
    return out


def _target(target: str) -> str:
    t = ALIASES.get(target, target)
    if t not in TOWER_TARGETS:
        raise ValueError(f"unknown tower target {target!r}; use one of {', '.join(TOWER_TARGETS)}")
    return t


def _percentile(values: list[float], x: float) -> float:
    return float(np.mean([v <= x for v in values]))


def tower_compare(repo, target: str = "sales_velocity", project_id: str | None = None, k: int = 10) -> dict:
    """Towers ranked best first on `target`, each with its portfolio percentile (share of towers at or below it)."""
    target = _target(target)
    table = [t for t in tower_table(repo) if t[target] is not None]
    values = [t[target] for t in table]
    picked = [t for t in table if project_id in (None, t["project_id"])]
    if project_id and not picked:
        raise ValueError(f"no towers for project {project_id!r}")
    picked.sort(key=lambda t: t[target], reverse=HIGHER_IS_BETTER[target])
    ranked = [{"rank": i + 1, "project_id": t["project_id"], "tower": t["tower"], "value": t[target],
               "percentile": _percentile(values, t[target]), "months_on_sale": t["months_on_sale"],
               "bookings": t["bookings"]} for i, t in enumerate(picked)]
    return {"target": target, "definition": TOWER_TARGETS[target], "n_towers": len(table),
            "portfolio": {"mean": float(np.mean(values)), "p10": float(np.percentile(values, 10)),
                          "p50": float(np.median(values)), "p90": float(np.percentile(values, 90))},
            "higher_is_better": HIGHER_IS_BETTER[target],
            "towers": ranked if project_id else ranked[:max(1, int(k))]}


def _find(repo, project_id: str, tower: str) -> dict:
    for t in tower_table(repo):
        if t["project_id"] == project_id and t["tower"].upper() == str(tower).upper():
            return t
    raise ValueError(f"no tower {tower!r} in project {project_id!r}")


def attribution(repo, project_id: str, tower: str) -> dict:
    """Each sales-panel variable's share of the tower's log sales-velocity gap vs the portfolio mean."""
    table = [t for t in tower_table(repo) if t["sales_velocity"]]
    me = _find(repo, project_id, tower)
    coef = E.fits(repo)["sales_panel"]["coef"]
    logs = [math.log(t["sales_velocity"]) for t in table]
    gap = math.log(me["sales_velocity"]) - float(np.mean(logs))
    parts = []
    for v in MODEL_VARIABLES["sales_panel"]:
        mean_x = float(np.mean([t["factors"][v] for t in table]))
        dx = me["factors"][v] - mean_x
        parts.append({"variable": v, "label": DATA_MAP[v]["label"], "tower_value": me["factors"][v],
                      "portfolio_mean": mean_x, "beta": float(coef[v]), "contribution": float(coef[v] * dx)})
    parts.sort(key=lambda p: -abs(p["contribution"]))
    explained = sum(p["contribution"] for p in parts)
    return {"gap_log": gap, "gap_pct": math.exp(gap) - 1, "explained_log": explained,
            "unexplained_log": gap - explained, "parts": parts,
            "note": "log-rate units: a contribution of -0.10 means about 10% fewer bookings than an average tower"}


def tower_profile(repo, project_id: str, tower: str) -> dict:
    """Why one tower differs: outcomes vs portfolio, factor z-scores, attribution and its most similar towers."""
    me = _find(repo, project_id, tower)
    table = tower_table(repo)
    outcomes = {}
    for target in TOWER_TARGETS:
        values = [t[target] for t in table if t[target] is not None]
        if me[target] is not None and values:
            outcomes[target] = {"value": me[target], "portfolio_mean": float(np.mean(values)),
                                "percentile": _percentile(values, me[target])}
    variables = [v for v in MODEL_VARIABLES["sales_panel"] if me["factors"]]
    mat = np.array([[t["factors"][v] for v in variables] for t in table if t["factors"]])
    mu, sd = mat.mean(axis=0), mat.std(axis=0) + 1e-12
    z = {v: float((me["factors"][v] - m) / s) for v, m, s in zip(variables, mu, sd)}
    mine = (np.array([me["factors"][v] for v in variables]) - mu) / sd
    others = [t for t in table if t["key"] != me["key"] and t["factors"]]
    dist = [(float(np.linalg.norm((np.array([t["factors"][v] for v in variables]) - mu) / sd - mine)), t)
            for t in others]
    dist.sort(key=lambda d: d[0])
    similar = [{"project_id": t["project_id"], "tower": t["tower"], "distance": d,
                "sales_velocity": t["sales_velocity"], "price_realisation": t["price_realisation"], "slip": t["slip"]}
               for d, t in dist[:3]]
    return {"project_id": project_id, "tower": me["tower"], "tower_row": me, "outcomes": outcomes,
            "z_scores": dict(sorted(z.items(), key=lambda kv: -abs(kv[1]))),
            "attribution": attribution(repo, project_id, me["tower"]), "similar": similar}
