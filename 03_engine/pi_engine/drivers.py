"""External drivers → material prices → budget, cash and margin (D18 §5.2). No AI: statistics and arithmetic.

Answers questions such as "if a US–Iran conflict pushes Brent up 30% for six months, what happens to this project's
budget, when, and what can we do about it?". It works in four steps.
  1. Pass-through, learned from history. For each material, regress the monthly change in Precision's own purchase
     rate (Δlog rate, from GRN/PO history) on the current and lagged changes in the driver (Δlog Brent), with a
     control for the material's own non-oil factor (iron ore/coal for steel, demand for cement):
         Δlog rate_t = a + Σ_k b_k Δlog driver_(t−k) + c Δlog control_t + e_t
     The long-run elasticity is Σ b_k, with its standard error from the coefficient covariance.
  2. Propagation. A scenario is a level path for the driver (log deviation from the baseline, e.g. +30% held for
     6 months, then fading). Each material's rate deviates by Σ_k b_k × shock_(t−k). The cost impact applies only to
     quantities still to be bought and not locked at a fixed rate:
         Δcost_m,t = qty_m,t × rate_m × (exp(Δlog rate_m,t) − 1) × (1 − fixed share_m,t)
  3. Ranges. Monte Carlo draws the lag coefficients from their estimated distribution, and the shock size from a
     scenario uncertainty, giving P10/P50/P90 of total cost impact and its monthly profile.
  4. Levers. Deterministic what-ifs, each with its expected (P50) net effect: forward-buying, a rate lock, deferring
     an oil-heavy package, and the price rise on unsold units needed to recover the cost.
The baseline is flat rates at today's level (an ASSUMPTION; a forward curve can replace it). The scenario is not a
forecast of the war: it is a stress test whose size the user sets.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class PassThrough:
    material: str
    driver: str
    lags: list[float]
    cov: np.ndarray
    control: float
    r2: float
    n: int

    @property
    def long_run(self) -> float:
        return float(sum(self.lags))

    @property
    def long_run_se(self) -> float:
        one = np.ones(len(self.lags))
        return float(math.sqrt(max(0.0, one @ self.cov @ one)))


def estimate(rate, driver, control=None, max_lag: int = 2, material: str = "", driver_name: str = "Brent") -> PassThrough:
    y = np.diff(np.log(np.asarray(rate, float)))
    d = np.diff(np.log(np.asarray(driver, float)))
    c = np.diff(np.log(np.asarray(control, float))) if control is not None else None
    rows = range(max_lag, len(y))
    X = np.array([[1.0] + [d[t - k] for k in range(max_lag + 1)] + ([c[t]] if c is not None else []) for t in rows])
    Y = y[max_lag:]
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    resid = Y - X @ beta
    dof = len(Y) - X.shape[1]
    cov = (resid @ resid / dof) * np.linalg.inv(X.T @ X)
    k = max_lag + 1
    r2 = 1 - (resid @ resid) / ((Y - Y.mean()) @ (Y - Y.mean()))
    return PassThrough(material, driver_name, beta[1:1 + k].tolist(), cov[1:1 + k, 1:1 + k],
                       float(beta[1 + k]) if c is not None else 0.0, float(r2), len(Y))


def shock_path(months: list[str], start: str, peak: float, hold: int, fade: int) -> np.ndarray:
    """Log deviation of the driver from its baseline: +peak from `start` for `hold` months, then a linear fade."""
    lvl = np.zeros(len(months))
    i0 = months.index(start)
    full = math.log(1 + peak)
    for i in range(i0, len(months)):
        j = i - i0
        if j < hold:
            lvl[i] = full
        elif j < hold + fade:
            lvl[i] = full * (1 - (j - hold + 1) / (fade + 1))
    return lvl


def response(lags, lvl: np.ndarray) -> np.ndarray:
    """Log deviation of the material rate, from the driver's log deviation and the lag polynomial."""
    out = np.zeros_like(lvl, dtype=float)
    for k, b in enumerate(lags):
        out[k:] += b * lvl[:len(lvl) - k]
    return out


def cost_impact(qty: np.ndarray, rate: float, resp: np.ndarray, fixed: np.ndarray) -> np.ndarray:
    return qty * rate * (np.exp(resp) - 1) * (1 - fixed)


def scenario(pts: dict[str, PassThrough], exposure: dict, rates: dict[str, float], lvl: np.ndarray,
             control_lvl: dict[str, np.ndarray] | None = None) -> dict:
    """Point (mean-coefficient) impact by material and month. control_lvl adds a shock to a material's own non-oil
    factor (e.g. coking coal and freight for steel), acting through its estimated control coefficient."""
    cl = control_lvl or {}
    by = {m: cost_impact(exposure["qty"][m], rates[m],
                         response(pt.lags, lvl) + pt.control * cl.get(m, np.zeros_like(lvl)), exposure["fixed"][m])
          for m, pt in pts.items()}
    return {"by_material": by, "total": float(sum(v.sum() for v in by.values())),
            "monthly": sum(by.values())}


def simulate(pts: dict[str, PassThrough], exposure: dict, rates: dict[str, float], lvl: np.ndarray, n: int = 4000,
             shock_sd: float = 0.3, seed: int = 1, control_lvl: dict[str, np.ndarray] | None = None) -> dict:
    """Monte Carlo: coefficient uncertainty (multivariate normal) x shock-size uncertainty (scale ~ N(1, shock_sd)).
    Returns the P10/P50/P90 of the total impact, and the n total draws themselves ("total_draws"), so a caller can
    combine the shock with another simulated quantity draw by draw instead of adding percentiles."""
    rng = np.random.default_rng(seed)
    scale = np.clip(rng.normal(1.0, shock_sd, n), 0.0, None)
    total = np.zeros(n)
    monthly = np.zeros((n, len(lvl)))
    by_mat = {}
    for m, pt in pts.items():
        b = rng.multivariate_normal(np.array(pt.lags), pt.cov, n)             # n x K
        resp = np.zeros((n, len(lvl)))
        for k in range(b.shape[1]):
            resp[:, k:] += b[:, [k]] * (scale[:, None] * lvl[None, :len(lvl) - k])
        if control_lvl and m in control_lvl:
            resp += pt.control * scale[:, None] * control_lvl[m][None, :]
        imp = exposure["qty"][m][None, :] * rates[m] * (np.exp(resp) - 1) * (1 - exposure["fixed"][m][None, :])
        by_mat[m] = np.percentile(imp.sum(axis=1), [10, 50, 90])
        total += imp.sum(axis=1)
        monthly += imp
    cum = np.cumsum(monthly, axis=1)
    return {"p10": float(np.percentile(total, 10)), "p50": float(np.percentile(total, 50)),
            "p90": float(np.percentile(total, 90)), "by_material": by_mat,
            "monthly_p50": np.percentile(monthly, 50, axis=0), "peak_cum_p90": float(np.percentile(cum.max(axis=1), 90)),
            "total_draws": total}


# ---------------------------------------------------------------- mitigation levers (P50, deterministic)
def lever_forward_buy(qty: np.ndarray, rate: float, resp: np.ndarray, fixed: np.ndarray, start: int,
                      max_months: int = 6, carry_per_month: float = 0.012, handling_loss: float = 0.005,
                      storage_cap: float | None = None) -> dict:
    """Buy the next n months' quantity at today's rate. Gain = avoided increase; cost = finance and storage carry for
    the months held, plus a handling/loss allowance. storage_cap (units, e.g. MT of steel the site can store safely)
    limits n: the lesson that beyond 2–3 months storage, theft and rust losses eat the gain. Returns the best n."""
    curve = []
    for n_m in range(0, max_months + 1):
        gain = cost = q = 0.0
        if storage_cap is not None and sum(qty[start + j] * (1 - fixed[start + j]) for j in range(n_m)
                                           if start + j < len(qty)) > storage_cap:
            break
        for j in range(n_m):
            i = start + j
            if i >= len(qty):
                break
            free = qty[i] * (1 - fixed[i])
            q += free
            gain += free * rate * (math.exp(resp[i]) - 1)
            cost += free * rate * (carry_per_month * j + handling_loss)
        curve.append({"months": n_m, "qty": q, "gain": gain, "carry": cost, "net": gain - cost})
    best = max(curve, key=lambda r: r["net"])
    return {"best": best, "curve": curve}


def lever_rate_lock(qty: np.ndarray, rate: float, resp: np.ndarray, fixed: np.ndarray, start: int, months: int,
                    premium: float) -> dict:
    """Lock the rate for `months` at today's rate plus a premium. Net = avoided increase − premium paid."""
    sl = slice(start, start + months)
    free = qty[sl] * (1 - fixed[sl])
    avoided = float((free * rate * (np.exp(resp[sl]) - 1)).sum())
    paid = float((free * rate * premium).sum())
    return {"months": months, "premium": premium, "avoided": avoided, "premium_paid": paid, "net": avoided - paid}


def lever_defer(qty: np.ndarray, rate: float, resp: np.ndarray, fixed: np.ndarray, shift: int,
                delay_cost_per_month: float) -> dict:
    """Move an oil-heavy package (e.g. bitumen roads) `shift` months later, if the shock is expected to fade."""
    # extend the horizon so no quantity falls off the end; beyond it the rate deviation stays at its last value
    resp_x = np.concatenate([resp, np.full(shift, resp[-1])])
    fixed_x = np.concatenate([fixed, np.full(shift, fixed[-1])])
    base = float(cost_impact(np.concatenate([qty, np.zeros(shift)]), rate, resp_x, fixed_x).sum())
    after = float(cost_impact(np.concatenate([np.zeros(shift), qty]), rate, resp_x, fixed_x).sum())
    return {"shift": shift, "impact_before": base, "impact_after": after, "delay_cost": delay_cost_per_month * shift,
            "net": base - after - delay_cost_per_month * shift}


def price_rise_to_recover(cost_increase: float, unsold_value: float, price_coef: float) -> dict:
    """Price rise on unsold stock that recovers the cost increase, and its effect on the monthly sale hazard.
    price_coef is the log-hazard per unit log relative price (from sales_drivers); exp(coef*log(1+x)) is the
    hazard multiplier."""
    x = cost_increase / unsold_value if unsold_value > 0 else float("nan")
    return {"price_rise": x, "hazard_multiplier": math.exp(price_coef * math.log1p(x)) if x == x else float("nan")}
