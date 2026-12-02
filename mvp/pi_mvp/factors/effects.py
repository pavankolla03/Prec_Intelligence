"""Effects of measurable factors on the five targets, estimated from our 45-tower data and set against the research.

One JOINT model per data grain (see datamap.MODELS), so each effect is adjusted for the others in its model:
  - sales_panel: Poisson regression of bookings per tower-month. Variables that change month to month are fitted with a
    fixed effect per tower (errors clustered by tower); tower and project variables are fitted pooled (errors
    clustered by project), because a tower fixed effect would absorb them.
  - unit_hazard: discrete-time logit hazard of a flat's booking (pi_engine.sales_drivers).
  - price_realisation, cost_overrun, schedule_slip: least squares.

Research prior. The catalogue gives a direction and a strength per factor and target. On the standardised scale
(effect of a one-standard-deviation change of the variable, in log-rate or logit units, or in standard deviations of
the outcome for least squares) the prior mean is sign x 0.30 / 0.15 / 0.05 (high / medium / low), sign 0 for "±",
with prior SD 0.20. The blend is the normal-normal posterior. Agreement: "supported" when the data's 95% interval
excludes 0 on the research side, "contradicted" when it excludes 0 on the other side, "inconclusive" otherwise.

Estimators and the analysis tables are shared with pi_mvp.factors.validation, so the engine and its validation use
the same arithmetic.
"""
from __future__ import annotations

import math

import numpy as np

from pi_engine import sales_drivers as SD
from pi_mvp.factors import validation as V
from pi_mvp.factors.datamap import DATA_MAP, MODEL_VARIABLES, MODELS
from pi_mvp.knowledge import catalogue

Z95 = V.Z95
PRIOR_MEAN = {"high": 0.30, "medium": 0.15, "low": 0.05}
PRIOR_SD = 0.20
TARGETS = ("cost", "schedule", "sales_velocity", "price_realisation", "cash")
_CACHE: dict[str, dict] = {}


def cache_key(repo) -> str:
    return str(repo.engine.url)


# ------------------------------------------------------------------------------------------------ fitting
def _panel_fit(repo) -> dict:
    rows, cols, tower_id, project_id = V._panel(repo)
    y = np.array([r["bookings"] for r in rows], float)
    monthly = [v for v in MODEL_VARIABLES["sales_panel"] if v in V.MONTHLY]
    fixed = [v for v in MODEL_VARIABLES["sales_panel"] if v not in V.MONTHLY]
    n_towers = int(tower_id.max()) + 1
    fe = np.eye(n_towers)[tower_id]
    b1, se1 = V.poisson_clustered(y, np.column_stack([fe] + [cols[v] for v in monthly]), tower_id)
    names = monthly + fixed
    b2, se2 = V.poisson_clustered(y, np.column_stack([np.ones(len(y))] + [cols[v] for v in names]), project_id)
    coef = dict(zip(monthly, b1[n_towers:])) | {v: b for v, b in zip(names, b2[1:]) if v in fixed}
    se = dict(zip(monthly, se1[n_towers:])) | {v: s for v, s in zip(names, se2[1:]) if v in fixed}
    return {"coef": coef, "se": se, "n": len(y), "sd_x": {v: float(np.std(cols[v])) for v in names},
            "sd_y": 1.0, "intercept": float(b2[0]), "cols": cols, "rows": rows, "y": y}


def _hazard_fit(repo) -> dict:
    features = MODEL_VARIABLES["unit_hazard"]
    units = repo.units_v4()
    model = SD.fit(units, features)
    x = np.array([[u["x"][f] for f in features] for u in units], float)
    coefs = {f: model.coef(f) for f in features}
    return {"coef": {f: c for f, (c, _) in coefs.items()}, "se": {f: s for f, (_, s) in coefs.items()},
            "n": model.n_rows, "sd_x": dict(zip(features, x.std(axis=0))), "sd_y": 1.0}


def _ols_fit(model: str, y: np.ndarray, cols: dict[str, np.ndarray]) -> dict:
    b, se = V.ols(y, np.column_stack(list(cols.values())))
    names = list(cols)
    keep = MODEL_VARIABLES[model]
    return {"coef": {v: float(c) for v, c in zip(names, b) if v in keep},
            "se": {v: float(s) for v, s in zip(names, se) if v in keep}, "n": len(y),
            "sd_x": {v: float(np.std(cols[v])) for v in keep}, "sd_y": float(np.std(y)), "y_mean": float(y.mean())}


def fits(repo) -> dict[str, dict]:
    """All five joint models for this database, cached by its URL."""
    key = cache_key(repo)
    if key not in _CACHE:
        price_y, price_cols = V._price_table(repo)
        cost_y, cost_cols, _, _ = V._cost_table(repo)
        slip_y, slip_cols, _ = V._slip_table(repo)
        _CACHE[key] = {"sales_panel": _panel_fit(repo), "unit_hazard": _hazard_fit(repo),
                       "price_realisation": _ols_fit("price_realisation", price_y, price_cols),
                       "cost_overrun": _ols_fit("cost_overrun", cost_y, cost_cols),
                       "schedule_slip": _ols_fit("schedule_slip", slip_y, slip_cols)}
    return _CACHE[key]


# ------------------------------------------------------------------------------------------------ research prior
def research_prior(model: str, variable: str) -> dict:
    """The research view of a variable's effect on its model's target, from the linked catalogue factor."""
    link = DATA_MAP[variable]["models"][model]
    target = MODELS[model]["target"]
    try:
        f = catalogue.factor(link["factor"])
    except KeyError:
        f = None
    affect = (f or {}).get("affects", {}).get(target)
    if not affect:
        return {"factor_id": link["factor"], "factor_name": (f or {}).get("name"), "direction": None,
                "strength": None, "sign": 0, "prior_mean": 0.0, "prior_sd": PRIOR_SD, "magnitude": None,
                "note": "the research does not claim an effect of this factor on this target"}
    direction = affect.get("direction")
    sign = {"+": 1, "-": -1}.get(direction, 0) * link["orient"]
    strength = affect.get("strength") or "low"
    return {"factor_id": f["id"], "factor_name": f["name"], "direction": direction, "strength": strength,
            "sign": sign, "prior_mean": sign * PRIOR_MEAN.get(strength, 0.05), "prior_sd": PRIOR_SD,
            "magnitude": affect.get("typical_magnitude"), "lag": affect.get("lag")}


def _agreement(sign: int, lo: float, hi: float) -> str:
    if sign == 0 or (lo <= 0 <= hi):
        return "inconclusive"
    data_sign = 1 if lo > 0 else -1
    return "supported" if data_sign == sign else "contradicted"


# ------------------------------------------------------------------------------------------------ one effect
def _effect_text(model: str, variable: str, b: float) -> str:
    d = DATA_MAP[variable]
    step = "+10% " + d["label"].replace(" (log)", "").lower() if d["transform"] == "log" else (
        f"{d['label']} (yes vs no)" if d["unit"] == "flag" else f"+1 {d['unit']} {d['label'].lower()}")
    dx = math.log(1.1) if d["transform"] == "log" else 1.0
    if model == "sales_panel":
        return f"{step} -> bookings x{math.exp(b * dx):.3f} ({(math.exp(b * dx) - 1) * 100:+.1f}%)"
    if model == "unit_hazard":
        return f"{step} -> monthly odds of booking a flat x{math.exp(b * dx):.3f}"
    what = {"price_realisation": "price realisation", "cost_overrun": "cost overrun",
            "schedule_slip": "schedule slip"}[model]
    return f"{step} -> {what} {b * dx * 100:+.2f} pp"


def _row(model: str, variable: str, fit: dict) -> dict:
    b, se, n = float(fit["coef"][variable]), float(fit["se"][variable]), fit["n"]
    lo, hi = b - Z95 * se, b + Z95 * se
    scale = fit["sd_x"][variable] / (fit["sd_y"] or 1.0)
    std, std_se = b * scale, max(se * scale, 1e-12)
    prior = research_prior(model, variable)
    prec = 1 / std_se ** 2 + 1 / PRIOR_SD ** 2
    post_mean = (std / std_se ** 2 + prior["prior_mean"] / PRIOR_SD ** 2) / prec
    spec = MODELS[model]
    return {"target": spec["target"], "model": model, "level": spec["level"], "variable": variable,
            "label": DATA_MAP[variable]["label"], "unit": DATA_MAP[variable]["unit"],
            "transform": DATA_MAP[variable]["transform"], "coef": b, "se": se, "ci95": [lo, hi], "n": n,
            "z": b / se if se > 0 else 0.0, "significant": not (lo <= 0 <= hi), "scale": spec["scale"],
            "effect_text": _effect_text(model, variable, b), "method": spec["method"],
            "std_effect": std, "std_se": std_se, "sd_x": fit["sd_x"][variable],
            "factor_id": prior["factor_id"], "factor_name": prior["factor_name"], "research": prior,
            "blended": {"mean": post_mean, "sd": prec ** -0.5}, "agreement": _agreement(prior["sign"], lo, hi)}


def models_for(target: str, variable: str) -> list[str]:
    return [m for m in DATA_MAP.get(variable, {}).get("models", {}) if MODELS[m]["target"] == target]


def effect_in_model(repo, model: str, variable: str) -> dict:
    """One variable's effect from one named joint model."""
    return _row(model, variable, fits(repo)[model])


def factor_effect(repo, target: str, variable: str) -> dict:
    """The data estimate of one variable's effect on one target (the first model that holds it for that target)."""
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; use one of {', '.join(TARGETS)}")
    if variable not in DATA_MAP:
        raise ValueError(f"{variable!r} is not a measurable variable; measurable: {', '.join(sorted(DATA_MAP))}")
    models = models_for(target, variable)
    if not models:
        raise ValueError(f"{variable!r} is not measured against {target!r} in our data; it affects "
                         f"{', '.join(sorted({MODELS[m]['target'] for m in DATA_MAP[variable]['models']}))}")
    return _row(models[0], variable, fits(repo)[models[0]])


def all_effects(repo, target: str) -> list[dict]:
    """Every measurable variable of `target`, from its joint model, strongest standardised effect first."""
    if target not in TARGETS:
        raise ValueError(f"unknown target {target!r}; use one of {', '.join(TARGETS)}")
    f = fits(repo)
    rows = [_row(m, v, f[m]) for m, spec in MODELS.items() if spec["target"] == target for v in MODEL_VARIABLES[m]]
    return sorted(rows, key=lambda r: (-abs(r["std_effect"]), r["variable"]))
