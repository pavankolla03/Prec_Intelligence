"""Monte Carlo simulation of cost-to-complete with correlated cost packages.

Each remaining cost package c costs  R_c x exp(mu_c + sigma_c z_c), with
  z_c = sqrt(rho) z_0 + sqrt(1 - rho) e_c      (one common project shock z_0; rho = correlation)
mu_c / sigma_c come from partially pooled historical overrun ratios of that cost code (bayes.partial_pool).
Ignoring correlation understates the spread: cost packages on one project share management, market
and weather. Contribution of package c to the variance of the total = cov(C_c, T) / var(T); the
contributions sum to 1 and drive the "where is the risk" tornado chart.
"""
from __future__ import annotations

import numpy as np


def simulate_final_cost(ac_to_date: float, remaining: dict[str, float], params: dict[str, tuple[float, float]],
                        bac: float, rho: float = 0.35, n: int = 20000, seed: int = 7,
                        contingency_pct: float = 0.0) -> dict:
    if not 0 <= rho < 1:
        raise ValueError("rho must be in [0, 1)")
    codes = [c for c in remaining if remaining[c] > 0]
    rng = np.random.default_rng(seed)
    R = np.array([remaining[c] for c in codes])
    mu = np.array([params[c][0] for c in codes])
    sig = np.array([params[c][1] for c in codes])
    z = np.sqrt(rho) * rng.standard_normal((n, 1)) + np.sqrt(1 - rho) * rng.standard_normal((n, len(codes)))
    costs = R * np.exp(mu + sig * z)
    total = ac_to_date + costs.sum(axis=1)
    var_t = total.var()
    contrib = {c: (float(np.cov(costs[:, i], total, bias=True)[0, 1] / var_t) if var_t > 0 else 0.0)
               for i, c in enumerate(codes)}
    q10, q50, q90 = np.quantile(total, [0.1, 0.5, 0.9])
    return {"p10": float(q10), "p50": float(q50), "p90": float(q90), "mean": float(total.mean()),
            "prob_over_budget": float((total > bac).mean()),
            "prob_over_contingency": float((total > bac * (1 + contingency_pct)).mean()),
            "variance_contribution": dict(sorted(contrib.items(), key=lambda kv: -kv[1])),
            "n": n, "rho": rho, "seed": seed}
