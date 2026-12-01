"""What makes units sell: a time-to-sale model on all units of all projects (D18 §5.4). No AI: a regression.

Discrete-time survival model. Each unit is "at risk" of being booked in every month it is on sale; a booked unit
leaves the risk set, and an unsold unit is censored at the data date. The monthly booking hazard h is modelled with
a logistic regression:
    logit h_(u,t) = project effect + Σ β_f x_(u,f) + γ·[on sale ≥ 12 months]
Attributes x include facing, corner position, bedroom width (room size), cross-ventilation (window placement), view,
floor and 3BHK vs 2BHK. Price enters as log price relative to the project's tower and typology, so the model
separates "this flat is priced high" from "this flat is liked".

Outputs:
  - exp(β) ≈ the speed multiplier of each attribute, with a 95% interval ("east-facing flats sell about 1.5× faster").
  - The price equivalent of each attribute, β_f / |β_price|: the price change with the same effect on speed.
    This is the number designers and pricing teams can act on.
  - Gap explanation for a slow group (e.g. one tower's 2BHKs) against a reference group (the rest of the project):
      - observed speed ratio;
      - the part the attributes explain, exp(Σ β_f Δx̄_f), feature by feature;
      - the unexplained remainder, from the ratio of observed to expected bookings. A large unexplained part means
        "look outside the attributes": approach road, view blocked, a poor show flat, a broker issue, lost-lead
        reasons.
  - Validation: leave-one-project-out concordance (C-index) of the attribute score on the held-out project.
These effects are associations from observational data, not proof of cause; price is partly set from the
attributes, which is why it is in the model.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.special import expit

FEATURES = ["facing_E", "facing_N", "facing_W", "corner", "bedroom_width", "cross_vent", "view_park", "view_road",
            "floor_low", "rel_price", "is_3bhk"]
LABELS = {"facing_E": "East-facing (vs south)", "facing_N": "North-facing (vs south)",
          "facing_W": "West-facing (vs south)", "corner": "Corner flat", "bedroom_width": "Bedroom width (+1 ft)",
          "cross_vent": "Cross-ventilation (windows on two sides)", "view_park": "Park / open view",
          "view_road": "Road-facing view", "floor_low": "Floor (+1, up to 10th)", "rel_price": "Relative price (log)",
          "is_3bhk": "3BHK (vs 2BHK)"}


def person_period(units: list[dict], features: list[str], projects: list[str] | None):
    rows, y = [], []
    proj_idx = {p: i for i, p in enumerate(projects[1:])} if projects else {}
    for u in units:
        last = u["sold_month"] if u["sold_month"] is not None else u["months_observed"] - 1
        base = [1.0] + [u["x"][f] for f in features]
        fe = [0.0] * len(proj_idx)
        if u["project"] in proj_idx:
            fe[proj_idx[u["project"]]] = 1.0
        for t in range(last + 1):
            rows.append(base + [float(t >= 12)] + fe)
            y.append(1.0 if (u["sold_month"] is not None and t == u["sold_month"]) else 0.0)
    return np.array(rows), np.array(y)


def fit_logit(X: np.ndarray, y: np.ndarray, ridge: float = 1e-4, iters: int = 50):
    b = np.zeros(X.shape[1])
    for _ in range(iters):
        p = expit(X @ b)
        H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1])
        g = X.T @ (y - p) - ridge * b
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-9:
            break
    p = expit(X @ b)
    H = (X * (p * (1 - p))[:, None]).T @ X + ridge * np.eye(X.shape[1])
    return b, np.linalg.inv(H)


@dataclass
class HazardModel:
    features: list[str]
    projects: list[str]
    beta: np.ndarray
    cov: np.ndarray
    n_units: int
    n_rows: int
    n_events: int

    def coef(self, f: str) -> tuple[float, float]:
        i = 1 + self.features.index(f)
        return float(self.beta[i]), float(math.sqrt(self.cov[i, i]))

    def effect(self, f: str) -> dict:
        c, se = self.coef(f)
        out = {"feature": f, "label": LABELS.get(f, f), "coef": c, "se": se, "speed": math.exp(c),
               "lo": math.exp(c - 1.96 * se), "hi": math.exp(c + 1.96 * se)}
        if f != "rel_price" and "rel_price" in self.features:
            bp, _ = self.coef("rel_price")
            out["price_equivalent"] = math.exp(c / abs(bp)) - 1 if bp else float("nan")
        return out

    def score(self, u: dict) -> float:
        return float(sum(self.beta[1 + i] * u["x"][f] for i, f in enumerate(self.features)))


def fit(units: list[dict], features: list[str] = FEATURES) -> HazardModel:
    projects = sorted({u["project"] for u in units})
    X, y = person_period(units, features, projects)
    b, cov = fit_logit(X, y)
    return HazardModel(features, projects, b, cov, len(units), len(y), int(y.sum()))


def _hazard_rows(model: HazardModel, units: list[dict]) -> tuple[float, float]:
    """Observed and model-expected bookings for a group of units (expected uses the project effect, not the group)."""
    X, y = person_period(units, model.features, model.projects)
    return float(y.sum()), float(expit(X @ model.beta).sum())


def explain_gap(model: HazardModel, group: list[dict], reference: list[dict]) -> dict:
    mean = lambda us, f: sum(u["x"][f] for u in us) / len(us)      # noqa: E731
    contrib = [{"feature": f, "label": LABELS.get(f, f), "group": mean(group, f), "reference": mean(reference, f),
                "log_effect": model.coef(f)[0] * (mean(group, f) - mean(reference, f))} for f in model.features]
    explained = sum(c["log_effect"] for c in contrib)
    og, eg = _hazard_rows(model, group)
    orf, erf = _hazard_rows(model, reference)
    rate = lambda us: (sum(1 for u in us if u["sold_month"] is not None)                 # noqa: E731
                       / sum((u["sold_month"] + 1) if u["sold_month"] is not None else u["months_observed"] for u in us))
    return {"observed_ratio": rate(group) / rate(reference), "explained_factor": math.exp(explained),
            "unexplained_factor": (og / eg) / (orf / erf), "contributions": sorted(contrib, key=lambda c: c["log_effect"]),
            "group_n": len(group), "reference_n": len(reference)}


def c_index(units: list[dict], scores: list[float]) -> float:
    """Harrell's C: among comparable pairs, the share where the unit booked earlier has the higher score."""
    t = [(u["sold_month"] if u["sold_month"] is not None else u["months_observed"]) for u in units]
    e = [u["sold_month"] is not None for u in units]
    conc = ties = total = 0
    order = sorted(range(len(units)), key=lambda i: t[i])
    for a_i, i in enumerate(order):
        if not e[i]:
            continue
        for j in order[a_i + 1:]:
            if t[j] <= t[i]:
                continue
            total += 1
            if scores[i] > scores[j]:
                conc += 1
            elif scores[i] == scores[j]:
                ties += 1
    return (conc + 0.5 * ties) / total if total else float("nan")


def lopo(units: list[dict], features: list[str] = FEATURES) -> dict:
    res = {}
    for p in sorted({u["project"] for u in units}):
        train = [u for u in units if u["project"] != p]
        test = [u for u in units if u["project"] == p]
        m = fit(train, features)
        res[p] = c_index(test, [m.score(u) for u in test])
    vals = list(res.values())
    return {"by_project": res, "mean": sum(vals) / len(vals), "min": min(vals)}
