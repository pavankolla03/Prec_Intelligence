"""Leave-one-project-out (LOPO), time-aware back-testing of final-cost forecasts.

Why grouped: monthly snapshots of one project are not independent. A random row split would put a
project's month 6 in training and month 7 in test and report fantasy accuracy. Each fold holds out a
whole project, re-fits EVERYTHING (reference-class prior, error calibration) on the remaining projects
only, then replays the held-out project at fixed % complete checkpoints using only data available then.
Baselines that any new method must beat: the approved budget itself, and the CPI formula alone.
Scores: MAPE of P50, bias, 80% interval coverage (P10-P90 should contain ~80% of outcomes), interval
width, and pinball (quantile) loss. A project-level bootstrap shows how uncertain the comparison is
with so few projects.
"""
from __future__ import annotations

import math
import random
from statistics import NormalDist, mean, median

from .bayes import BayesianEAC, calibrate_cpi_errors
from .io_csv import Dataset
from .pipeline import history, snapshots
from .reference_class import reference_class

ND = NormalDist()
Z10, Z90 = ND.inv_cdf(0.10), ND.inv_cdf(0.90)
METHODS = ("approved_budget", "cpi_eac", "reference_class", "bayes_blend")


def pinball(y: float, qs: dict[float, float]) -> float:
    return mean((y - v) * q if y >= v else (v - y) * (1 - q) for q, v in qs.items())


def _agg(rs: list[dict]) -> dict:
    return {"n": len(rs), "mape": mean(r["ape"] for r in rs), "mdape": median(r["ape"] for r in rs),
            "bias": mean(r["signed"] for r in rs), "coverage_80": mean(1.0 if r["covered"] else 0.0 for r in rs),
            "mean_width": mean(r["width"] for r in rs), "pinball": mean(r["pinball"] for r in rs)}


def lopo_backtest(ds: Dataset, checkpoints: tuple[float, ...] = (0.2, 0.35, 0.5, 0.65, 0.8), window: float = 0.08,
                  n_boot: int = 2000, seed: int = 11) -> dict:
    hist = ds.completed()
    records, skipped, folds = [], [], {}
    for h in hist:
        others = [c for c in hist if c != h]
        H = history(ds, others)                                   # nothing from h is used to fit the fold
        try:
            rc = reference_class(ds.attrs(h), H.comparables)
        except ValueError as e:
            skipped.append((h, str(e)))
            continue
        pool = [k for k in others if k in rc.weights]             # same comparability gates as the prior
        model = BayesianEAC(calibrate_cpi_errors({k: H.trajectories[k] for k in pool}, {k: H.finals[k] for k in pool}))
        bac = ds.budgets[h]["total"]
        y = ds.outcomes[h]["final_cost"] / bac
        snaps = [s for s in snapshots(ds, h) if s["ev"] > 0 and s["ac"] > 0]
        used, fold_fc = set(), []
        for x in checkpoints:
            s = min(snaps, key=lambda s: abs(s["pct_complete"] - x))
            if abs(s["pct_complete"] - x) > window or s["as_of"] in used:
                continue
            used.add(s["as_of"])
            r_obs = -math.log(s["cpi"])
            _, v = model.cal.at(s["pct_complete"])
            fc = model.forecast(bac, s["ev"], s["ac"], rc.mean, rc.predictive_sd ** 2)
            preds = {"approved_budget": (1.0, 1.0, 1.0),
                     "cpi_eac": (math.exp(r_obs + Z10 * math.sqrt(v)), math.exp(r_obs), math.exp(r_obs + Z90 * math.sqrt(v))),
                     "reference_class": (math.exp(rc.p10), math.exp(rc.p50), math.exp(rc.p90)),
                     "bayes_blend": (fc.p10 / bac, fc.p50 / bac, fc.p90 / bac)}
            for m, (lo, mid, hi) in preds.items():
                records.append({"project": h, "checkpoint": x, "x": s["pct_complete"], "method": m, "actual_ratio": y,
                                "pred_ratio": mid, "ape": abs(mid - y) / y, "signed": (mid - y) / y,
                                "covered": lo <= y <= hi, "width": hi - lo, "pinball": pinball(y, {0.1: lo, 0.5: mid, 0.9: hi}),
                                "weight_on_progress": fc.weight_on_progress if m == "bayes_blend" else None})
            fold_fc.append({"as_of": s["as_of"], "x": s["pct_complete"], "p10": fc.p10, "p50": fc.p50, "p90": fc.p90,
                            "prob_over_budget": fc.prob_over_budget})
        folds[h] = {"training": others, "forecasts": fold_fc, "prior_mean": rc.mean, "prior_sd": rc.predictive_sd, "n_eff": rc.n_eff}
    summary = {}
    for x in checkpoints:
        for m in METHODS:
            rs = [r for r in records if r["checkpoint"] == x and r["method"] == m]
            if rs:
                summary[(x, m)] = _agg(rs)
    overall = {m: _agg([r for r in records if r["method"] == m]) for m in METHODS if any(r["method"] == m for r in records)}
    return {"records": records, "summary": summary, "overall": overall, "skipped": skipped, "folds": folds,
            "projects": sorted(folds), "checkpoints": checkpoints,
            "bootstrap": _bootstrap(records, "bayes_blend", ("cpi_eac", "reference_class", "approved_budget"), n_boot, seed)}


def _bootstrap(records: list[dict], a: str, others: tuple[str, ...], n_boot: int, seed: int) -> dict:
    projects = sorted({r["project"] for r in records})
    per: dict[str, dict[str, float]] = {}
    for p in projects:
        per[p] = {m: mean(r["ape"] for r in records if r["project"] == p and r["method"] == m)
                  for m in {r["method"] for r in records if r["project"] == p}}
    rng = random.Random(seed)
    out = {}
    for b in others:
        diffs = []
        for _ in range(n_boot):
            sample = [rng.choice(projects) for _ in projects]
            diffs.append(mean(per[p][a] - per[p][b] for p in sample))
        diffs.sort()
        out[b] = {"mean_diff": mean(per[p][a] - per[p][b] for p in projects),
                  "ci90": (diffs[int(0.05 * n_boot)], diffs[int(0.95 * n_boot) - 1]),
                  "share_resamples_better": mean(1.0 if d < 0 else 0.0 for d in diffs)}
    return out
