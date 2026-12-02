"""Data-check for the factor engine: can we get back the effects that were planted in the synthetic data?

Two questions, answered with fixed, deterministic code (numpy and scipy only, no random draws):

1. Recovery. For every planted effect in `pi_mvp.data.synthetic_truth.PLANTED`, fit the model that matches its grain
   and compare the estimate with the truth: the estimate, its standard error and 95% interval, whether the interval
   covers the truth, whether the sign is right and how many standard errors away the estimate sits.
   Models: Poisson counts with tower fixed effects (monthly variables) or project-clustered errors (fixed
   variables), a discrete-time logit hazard for flats, and least squares for towers, heads and activities.
2. Leave-one-project-out. Hold one project out, fit on the rest, predict the held-out project and compare with a
   plain baseline: the sales panel against the average tower, the head overrun against the average of its head,
   the activity slip against the average of its activity type. A model that cannot beat that baseline on a project
   it has not seen is not worth trusting.

Everything here is synthetic data, so the planted truth is known; on real data only question 2 can be asked.
`validation_report` is the tool; `build_report` and `render_markdown` feed `scripts/validate_v4.py`.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from pi_engine import sales_drivers as SD
from pi_mvp import fmt
from pi_mvp.data import synthetic_truth as T

Z95 = 1.959964
MONTHLY = ("home_loan_rate", "festival_flag", "election_flag", "competitor_launches_nearby", "unsold_inventory_months",
           "it_hiring_index", "hydraa_news_index", "avg_discount_pct", "marketing_spend_lakh")   # vary within a tower
LOG_VARIABLES = ("it_hiring_index", "marketing_spend_lakh")
_CACHE: dict[tuple, dict] = {}


# ------------------------------------------------------------------------------------------------ estimators
def ols(y: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Least squares with an intercept: (coefficients without the intercept, their standard errors)."""
    A = np.column_stack([np.ones(len(y)), X])
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ b
    cov = (r @ r) / (len(y) - A.shape[1]) * np.linalg.pinv(A.T @ A)
    return b[1:], np.sqrt(np.diag(cov))[1:]


def poisson_fit(y: np.ndarray, A: np.ndarray, iters: int = 60) -> tuple[np.ndarray, np.ndarray]:
    """Poisson regression by iteratively reweighted least squares, with a tiny ridge for stability.
    A has to carry its own intercept (or fixed-effect columns). Returns (coefficients, Hessian)."""
    b = np.zeros(A.shape[1])
    b[0] = math.log(max(float(y.mean()), 1e-9)) if np.allclose(A[:, 0], 1.0) else 0.0
    ridge = 1e-8 * np.eye(A.shape[1])
    for _ in range(iters):
        mu = np.exp(np.clip(A @ b, -30, 30))
        H = (A * mu[:, None]).T @ A + ridge
        step = np.linalg.solve(H, A.T @ (y - mu))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    mu = np.exp(np.clip(A @ b, -30, 30))
    return b, (A * mu[:, None]).T @ A + ridge


def poisson_clustered(y: np.ndarray, A: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Poisson regression with standard errors robust to correlation inside a cluster (a tower or a project)."""
    b, H = poisson_fit(y, A)
    score = A * (y - np.exp(np.clip(A @ b, -30, 30)))[:, None]
    meat = sum(np.outer(s, s) for s in (score[clusters == g].sum(axis=0) for g in np.unique(clusters)))
    inv = np.linalg.inv(H)
    return b, np.sqrt(np.abs(np.diag(inv @ meat @ inv)))


def poisson_deviance(y: np.ndarray, mu: np.ndarray) -> float:
    """Mean Poisson deviance per row (lower is better)."""
    mu = np.maximum(mu, 1e-9)
    with np.errstate(divide="ignore", invalid="ignore"):
        term = np.where(y > 0, y * np.log(y / mu), 0.0)
    return float(2 * np.mean(term - (y - mu)))


# ------------------------------------------------------------------------------------------------ data tables
def _panel(repo) -> tuple[list[dict], dict[str, np.ndarray], np.ndarray, np.ndarray]:
    """The tower-month sales panel: rows, one column per planted variable, a tower key and a project key per row."""
    macro = {r["month"]: r for r in repo.macro_monthly()}
    profiles = repo.project_profiles()
    towers = {(t["project_id"], t["tower"]): t for t in repo.tower_profiles()}
    rows = repo.sales_monthly()
    cols = {}
    for v in T.effects("sales_panel"):
        values = [next(src[v] for src in (r, macro[r["month"]], profiles[r["project_id"]],
                                          towers[(r["project_id"], r["tower"])]) if v in src) for r in rows]
        cols[v] = np.log(values) if v in LOG_VARIABLES else np.array(values, float)
    tower_keys = [(r["project_id"], r["tower"]) for r in rows]
    order = sorted(set(tower_keys))
    tower_id = np.array([order.index(k) for k in tower_keys])
    project_id = np.array([int(r["project_id"][1:]) for r in rows])
    return rows, cols, tower_id, project_id


def _price_table(repo) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Per tower: achieved / list − 1, and the booking-weighted discount, brand score and unsold inventory."""
    inventory = {r["month"]: r["unsold_inventory_months"] for r in repo.macro_monthly()}
    brand = {p: v["brand_score"] for p, v in repo.project_profiles().items()}
    sales: dict = {}
    for r in repo.sales_monthly():
        sales.setdefault((r["project_id"], r["tower"]), []).append(r)
    cols: dict[str, list[float]] = {"avg_discount_pct": [], "brand_score": [], "unsold_inventory_months": []}
    towers = repo.tower_profiles()
    for t in towers:
        own = sales[(t["project_id"], t["tower"])]
        w = np.array([r["bookings"] for r in own], float) + 1e-9
        cols["avg_discount_pct"].append(np.average([r["avg_discount_pct"] for r in own], weights=w))
        cols["unsold_inventory_months"].append(np.average([inventory[r["month"]] for r in own], weights=w))
        cols["brand_score"].append(brand[t["project_id"]])
    y = np.array([t["achieved_price_sft"] / t["list_price_sft"] - 1 for t in towers])
    return y, {k: np.array(v) for k, v in cols.items()}


def _cost_table(repo) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray, list[dict]]:
    """Head outcomes: overrun fraction, the explanatory columns (head dummies first), the project ids, the rows."""
    rows = repo.head_outcomes_v4()
    heads = sorted({r["head"] for r in rows})[1:]
    cols = {f"head_{h}": np.array([r["head"] == h for r in rows], float) for h in heads}
    for v in ("escalation_clause", "vendor_rating", "design_changes", "wastage_pct", "procurement_delay_days"):
        cols[v] = np.array([r[v] for r in rows], float)
    for c in ("labour_only_free_issue", "lump_sum"):
        cols[f"contract_type_{c}"] = np.array([r["contract_type"] == c for r in rows], float)
    y = np.array([r["final_cost"] / r["budget"] - 1 for r in rows])
    return y, cols, np.array([r["project_id"] for r in rows]), rows


def _slip_table(repo) -> tuple[np.ndarray, dict[str, np.ndarray], np.ndarray]:
    """Activity history: slip fraction, the explanatory columns (activity-type dummies first), the project ids."""
    rows = repo.activity_history_v4()
    kinds = sorted({r["activity_type"] for r in rows})[1:]
    cols = {f"type_{k}": np.array([r["activity_type"] == k for r in rows], float) for k in kinds}
    cols["monsoon_overlap"] = np.array([r["monsoon_overlap"] * (r["activity_type"] in T.MONSOON_EXPOSED)
                                        for r in rows], float)
    for v in ("labour_shortfall_pct", "design_changes", "approval_wait_days"):
        cols[v] = np.array([r[v] for r in rows], float)
    cols["formwork_aluminium"] = np.array([r["formwork"] == "aluminium" for r in rows], float)
    y = np.array([r["actual_days"] / r["planned_days"] - 1 for r in rows])
    return y, cols, np.array([r["project_id"] for r in rows])


# ------------------------------------------------------------------------------------------------ recovery
def _entry(model: str, variable: str, est: float, se: float, n: int, method: str) -> dict:
    """One recovery row: compare an estimate with the planted truth of (model, variable)."""
    planted = next(e for e in T.PLANTED if e.model == model and e.variable == variable)
    lo, hi = est - Z95 * se, est + Z95 * se
    z = (est - planted.effect) / se if se > 0 else float("inf")
    return {"target": planted.target, "model": model, "variable": variable, "unit": planted.unit, "source": planted.source,
            "truth": planted.effect, "estimate": float(est), "se": float(se), "ci95": [float(lo), float(hi)],
            "covered": bool(lo <= planted.effect <= hi), "sign_ok": bool(np.sign(est) == np.sign(planted.effect)),
            "z": float(z), "within_3se": bool(abs(z) < 3), "n": n, "method": method}


def _recover(model: str, names: list[str], b: np.ndarray, se: np.ndarray, n: int, method: str) -> list[dict]:
    planted = T.effects(model)
    return [_entry(model, v, float(est), float(s), n, method) for v, est, s in zip(names, b, se) if v in planted]


def _recover_sales_panel(repo) -> list[dict]:
    """Monthly variables from a model with a fixed effect per tower; tower, project and market variables from a
    pooled model with errors clustered by project."""
    rows, cols, tower_id, project_id = _panel(repo)
    y = np.array([r["bookings"] for r in rows], float)
    n_towers = int(tower_id.max()) + 1
    fe = np.eye(n_towers)[tower_id]
    b, se = poisson_clustered(y, np.column_stack([fe] + [cols[v] for v in MONTHLY]), tower_id)
    out = _recover("sales_panel", list(MONTHLY), b[n_towers:], se[n_towers:], len(y),
                   "Poisson, tower fixed effects, errors clustered by tower")
    fixed = [v for v in cols if v not in MONTHLY]
    names = list(MONTHLY) + fixed
    b, se = poisson_clustered(y, np.column_stack([np.ones(len(y))] + [cols[v] for v in names]), project_id)
    pooled = _recover("sales_panel", names, b[1:], se[1:], len(y), "Poisson, pooled, errors clustered by project")
    return out + [p for p in pooled if p["variable"] in fixed]


def _recover_unit_hazard(repo) -> list[dict]:
    features = SD.FEATURES + list(T.effects("unit_hazard", "v4"))
    model = SD.fit(repo.units_v4(), features)
    coefs = [model.coef(f) for f in features]
    return _recover("unit_hazard", features, np.array([c for c, _ in coefs]), np.array([s for _, s in coefs]),
                    model.n_rows, "discrete-time logit hazard with a project effect")


def _recover_ols(model: str, y: np.ndarray, cols: dict[str, np.ndarray], method: str) -> list[dict]:
    b, se = ols(y, np.column_stack(list(cols.values())))
    return _recover(model, list(cols), b, se, len(y), method)


def recovery(repo) -> list[dict]:
    """One row per planted effect (see PLANTED), in the order they are planted."""
    price_y, price_cols = _price_table(repo)
    cost_y, cost_cols, _, _ = _cost_table(repo)
    slip_y, slip_cols, _ = _slip_table(repo)
    found = (_recover_sales_panel(repo) + _recover_unit_hazard(repo)
             + _recover_ols("price_realisation", price_y, price_cols, "least squares per tower")
             + _recover_ols("cost_overrun", cost_y, cost_cols, "least squares per project and head")
             + _recover_ols("schedule_slip", slip_y, slip_cols, "least squares per activity"))
    index = {(r["model"], r["variable"]): r for r in found}
    return [index[(e.model, e.variable)] for e in T.PLANTED if (e.model, e.variable) in index]


def recovery_summary(rows: list[dict]) -> dict:
    """Counts over the recovery rows: how many effects, covered, right sign, within 3 SE; the same per target."""
    def count(sub: list[dict]) -> dict:
        return {"n": len(sub), "covered": sum(r["covered"] for r in sub), "sign_ok": sum(r["sign_ok"] for r in sub),
                "within_3se": sum(r["within_3se"] for r in sub)}
    out = count(rows)
    out["by_target"] = {t: count([r for r in rows if r["target"] == t]) for t in sorted({r["target"] for r in rows})}
    out["missed"] = [f"{r['model']}.{r['variable']}" for r in rows if not r["covered"]]
    return out


# ------------------------------------------------------------------------------------------------ leave-one-project-out
def _lopo_sales(repo) -> dict:
    """Predict each project's monthly bookings from a pooled Poisson model fitted on the other projects, against the
    average tower (the mean of the other towers' mean monthly bookings)."""
    rows, cols, tower_id, project_id = _panel(repo)
    y = np.array([r["bookings"] for r in rows], float)
    X = np.column_stack([np.ones(len(y))] + [cols[v] for v in cols])
    folds, mu_model, mu_base = [], np.zeros(len(y)), np.zeros(len(y))
    for p in np.unique(project_id):
        test, train = project_id == p, project_id != p
        b, _ = poisson_fit(y[train], X[train])
        tower_means = [y[train & (tower_id == t)].mean() for t in np.unique(tower_id[train])]
        mu_model[test], mu_base[test] = np.exp(np.clip(X[test] @ b, -30, 30)), float(np.mean(tower_means))
        folds.append({"project": f"P{int(p):02d}", "n": int(test.sum()),
                      "model_mae": float(np.abs(y[test] - mu_model[test]).mean()),
                      "baseline_mae": float(np.abs(y[test] - mu_base[test]).mean()),
                      "model_deviance": poisson_deviance(y[test], mu_model[test]),
                      "baseline_deviance": poisson_deviance(y[test], mu_base[test])})
    return _lopo_summary("sales_panel", "bookings per tower-month", "average tower", folds,
                         ("model_mae", "baseline_mae"), ("model_deviance", "baseline_deviance"), len(y),
                         extra={"model_mae": float(np.abs(y - mu_model).mean()),
                                "baseline_mae": float(np.abs(y - mu_base).mean()),
                                "model_deviance": poisson_deviance(y, mu_model),
                                "baseline_deviance": poisson_deviance(y, mu_base)})


def _lopo_summary(name: str, unit: str, baseline: str, folds: list[dict], mae: tuple[str, str],
                  second: tuple[str, str], n: int, extra: dict) -> dict:
    """Pooled held-out errors, the skill (1 − model / baseline) and the number of projects the model wins."""
    wins = sum(f[mae[0]] < f[mae[1]] for f in folds)
    skill = {"mae": 1 - extra[mae[0]] / extra[mae[1]], "second": 1 - extra[second[0]] / extra[second[1]]}
    return {"model": name, "outcome": unit, "baseline": baseline, "n_rows": n, "n_projects": len(folds), **extra,
            "skill": skill, "projects_won": wins, "folds": folds}


def _lopo_ols(name: str, unit: str, baseline: str, y: np.ndarray, cols: dict[str, np.ndarray],
              groups: np.ndarray, base_key: np.ndarray) -> dict:
    """Held-out least-squares check: fit on the other projects, predict, compare with the mean of `base_key`."""
    X = np.column_stack(list(cols.values()))
    pred, base = np.zeros(len(y)), np.zeros(len(y))
    folds = []
    for p in sorted(set(groups)):
        test, train = groups == p, groups != p
        A = np.column_stack([np.ones(train.sum()), X[train]])
        b, *_ = np.linalg.lstsq(A, y[train], rcond=None)
        pred[test] = np.column_stack([np.ones(test.sum()), X[test]]) @ b
        for k in set(base_key[test]):
            base[test & (base_key == k)] = y[train & (base_key == k)].mean()
        folds.append({"project": p, "n": int(test.sum()),
                      "model_mae": float(np.abs(y[test] - pred[test]).mean()),
                      "baseline_mae": float(np.abs(y[test] - base[test]).mean()),
                      "model_rmse": float(np.sqrt(np.mean((y[test] - pred[test]) ** 2))),
                      "baseline_rmse": float(np.sqrt(np.mean((y[test] - base[test]) ** 2)))})
    extra = {"model_mae": float(np.abs(y - pred).mean()), "baseline_mae": float(np.abs(y - base).mean()),
             "model_rmse": float(np.sqrt(np.mean((y - pred) ** 2))),
             "baseline_rmse": float(np.sqrt(np.mean((y - base) ** 2)))}
    out = _lopo_summary(name, unit, baseline, folds, ("model_mae", "baseline_mae"), ("model_rmse", "baseline_rmse"),
                        len(y), extra)
    out["_pred"] = pred
    return out


def _lopo_cost(repo) -> dict:
    y, cols, groups, rows = _cost_table(repo)
    base_key = np.array([r["head"] for r in rows])
    out = _lopo_ols("cost_overrun", "final cost / budget − 1 per head", "average of the head", y, cols, groups,
                    base_key)
    pred = out.pop("_pred")
    budget = np.array([r["budget"] for r in rows], float)
    final = np.array([r["final_cost"] for r in rows], float)
    base_pred = np.array([y[(base_key == k) & (groups != g)].mean() for k, g in zip(base_key, groups)])
    out["project_final_cost_error"] = _project_cost_error(groups, budget, final, pred, base_pred)
    return out


def _project_cost_error(groups: np.ndarray, budget: np.ndarray, final: np.ndarray, pred: np.ndarray,
                        base: np.ndarray) -> dict:
    """Error of the predicted final cost of a whole project (all heads together), as a share of the actual."""
    model_err, base_err = [], []
    for p in sorted(set(groups)):
        m = groups == p
        actual = final[m].sum()
        model_err.append(abs(float((budget[m] * (1 + pred[m])).sum()) - actual) / actual)
        base_err.append(abs(float((budget[m] * (1 + base[m])).sum()) - actual) / actual)
    return {"model_mape": float(np.mean(model_err)), "baseline_mape": float(np.mean(base_err)),
            "projects_won": int(sum(a < b for a, b in zip(model_err, base_err))), "n_projects": len(model_err)}


def _lopo_slip(repo) -> dict:
    y, cols, groups = _slip_table(repo)
    rows = repo.activity_history_v4()
    out = _lopo_ols("schedule_slip", "actual / planned − 1 per activity", "average of the activity type", y, cols,
                     groups, np.array([r["activity_type"] for r in rows]))
    out.pop("_pred")
    return out


def lopo(repo) -> dict:
    """Leave-one-project-out checks for the sales panel, the head overrun and the activity slip."""
    return {"sales_panel": _lopo_sales(repo), "cost_overrun": _lopo_cost(repo), "schedule_slip": _lopo_slip(repo)}


# ------------------------------------------------------------------------------------------------ report
def build_report(repo) -> dict:
    """The full validation result: recovery rows, their summary and the leave-one-project-out checks."""
    rows = recovery(repo)
    return {"recovery": rows, "summary": recovery_summary(rows), "lopo": lopo(repo),
            "seed_note": "No random numbers are used: the same data gives the same report."}


def cached_report(repo) -> dict:
    """build_report, remembered per database (URL and modification time) because the fits take a few seconds."""
    url = str(repo.engine.url)
    path = Path(repo.engine.url.database or "")
    key = (url, path.stat().st_mtime_ns if path.is_file() else 0)
    if key not in _CACHE:
        _CACHE[key] = build_report(repo)
    return _CACHE[key]


def _num(x: float, digits: int = 3) -> str:
    return f"{x:+.{digits}f}"


def _ci(ci: list[float]) -> str:
    return f"[{ci[0]:+.3f}, {ci[1]:+.3f}]"


def recovery_table(rows: list[dict]) -> dict:
    return fmt.table("Planted effects: truth vs estimate", ["target", "variable", "truth", "estimate", "95% CI",
                                                           "covered", "sign", "SE away"],
                     [[r["target"], r["variable"], _num(r["truth"], 4), _num(r["estimate"], 4), _ci(r["ci95"]),
                       "yes" if r["covered"] else "NO", "ok" if r["sign_ok"] else "WRONG", f"{abs(r['z']):.1f}"]
                      for r in rows])


def lopo_table(checks: dict) -> dict:
    rows = []
    for c in checks.values():
        rows.append([c["model"], c["baseline"], f"{c['model_mae']:.4f}", f"{c['baseline_mae']:.4f}",
                     fmt.pct(c["skill"]["mae"]), fmt.pct(c["skill"]["second"]), f"{c['projects_won']} of {c['n_projects']}"])
    return fmt.table("Held-out projects: model vs baseline", ["model", "baseline", "model MAE", "baseline MAE",
                                                              "MAE skill", "deviance / RMSE skill", "projects won"], rows)


def verdict(report: dict) -> list[str]:
    """Plain-language findings, each built from the report numbers."""
    s, checks = report["summary"], report["lopo"]
    lines = [f"{s['covered']} of {s['n']} planted effects fall inside the 95% interval and {s['sign_ok']} have the "
             f"right sign; {s['within_3se']} are within 3 standard errors."]
    if s["missed"]:
        lines.append("Outside the interval (expected by chance for about 1 in 20): " + ", ".join(s["missed"]) + ".")
    for c in checks.values():
        lines.append(f"{c['model']}: on projects it had not seen, mean absolute error {c['model_mae']:.4f} vs "
                     f"{c['baseline_mae']:.4f} for the {c['baseline']} ({fmt.pct(c['skill']['mae'])} better); it wins "
                     f"on {c['projects_won']} of {c['n_projects']} projects.")
    cost = checks["cost_overrun"].get("project_final_cost_error")
    if cost:
        lines.append(f"Final cost of a whole project is predicted within {fmt.pct(cost['model_mape'])} on average "
                     f"vs {fmt.pct(cost['baseline_mape'])} for the head-average baseline.")
    return lines


def render_markdown(report: dict) -> str:
    """The report as Markdown (written to var/validation_v4.md)."""
    s = report["summary"]
    out = ["# Validation report: factor engine on the synthetic data", "",
           "All data are synthetic, so the effects the engine should find are known. " + report["seed_note"], "",
           "## Verdict", ""] + [f"- {line}" for line in verdict(report)]
    out += ["", "## Recovery by target", "", "| target | effects | covered | right sign | within 3 SE |", "|---|---|---|---|---|"]
    out += [f"| {t} | {c['n']} | {c['covered']} | {c['sign_ok']} | {c['within_3se']} |" for t, c in s["by_target"].items()]
    out += ["", "## Every planted effect", "", "| target | model | variable | unit | truth | estimate | 95% CI | covered | sign | SE away |",
            "|---|---|---|---|---|---|---|---|---|---|"]
    out += [f"| {r['target']} | {r['model']} | {r['variable']} | {r['unit']} | {_num(r['truth'], 4)} | "
            f"{_num(r['estimate'], 4)} | {_ci(r['ci95'])} | {'yes' if r['covered'] else 'NO'} | "
            f"{'ok' if r['sign_ok'] else 'WRONG'} | {abs(r['z']):.1f} |" for r in report["recovery"]]
    out += ["", "## Leave-one-project-out", ""]
    for c in report["lopo"].values():
        out += [f"### {c['model']} ({c['outcome']})", "",
                f"Baseline: {c['baseline']}. {c['n_rows']} rows, {c['n_projects']} projects held out in turn.", "",
                "| project | rows | model MAE | baseline MAE |", "|---|---|---|---|"]
        out += [f"| {f['project']} | {f['n']} | {f['model_mae']:.4f} | {f['baseline_mae']:.4f} |" for f in c["folds"]]
        out += [""]
    out += ["## Reading this report", "",
            "- Covered means the planted value lies inside the 95% interval. About 1 in 20 misses is normal.",
            "- Skill is 1 − model error / baseline error: positive means the model beats the baseline on unseen projects.",
            "- Recovery of a planted effect shows the engine can find a real effect when the data hold one; it does not "
            "show that real-world effects have the same size."]
    return "\n".join(out) + "\n"


def write_report(report: dict, path: Path) -> Path:
    """Write the Markdown report, creating the folder."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(render_markdown(report), encoding="utf-8")
    return path


def validation_report(repo, settings) -> dict:
    """Tool: how far to trust the factor engine (recovery of planted effects and held-out project checks)."""
    report = cached_report(repo)
    s, checks = report["summary"], report["lopo"]
    sales, cost = checks["sales_panel"], checks["cost_overrun"]
    return {"tool": "validation_report", "project_id": None,
            "headline": (f"{s['covered']} of {s['n']} planted effects recovered inside the 95% interval and "
                         f"{s['sign_ok']} with the right sign; on held-out projects the sales model is "
                         f"{fmt.pct(sales['skill']['mae'])} better than the average tower and the cost-overrun model "
                         f"{fmt.pct(cost['skill']['mae'])} better than the head average."),
            "summary": verdict(report), "tables": [recovery_table(report["recovery"]), lopo_table(checks)],
            "data": {"summary": s, "recovery": report["recovery"],
                     "lopo": {k: {kk: vv for kk, vv in v.items() if kk != "folds"} for k, v in checks.items()}},
            "evidence": ["Synthetic data with planted effects (pi_mvp.data.synthetic_truth.PLANTED).",
                         "Poisson, logit-hazard and least-squares fits matched to each effect's grain.",
                         "Leave-one-project-out: fit without a project, predict it, compare with a plain baseline."],
            "caveats": ["The data are synthetic: recovery shows the method works, not that real effects match.",
                        "About 1 in 20 effects is expected to fall outside its 95% interval by chance."]}
