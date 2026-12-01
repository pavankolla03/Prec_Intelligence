"""Procurement optimisation as a mixed-integer linear programme (MILP), solved offline with HiGHS.

Sets: suppliers s, periods t.   Decision: x[s,t] quantity bought, y[s,t] in {0,1} order placed,
I[t] closing inventory.
  minimise   sum p[s,t] x[s,t]  +  sum f[s] y[s,t]  +  sum h I[t]
  subject to I[t] = I[t-1] + sum_s x[s,t] - d[t]           (stock balance; I[-1] = opening stock)
             moq[s] y[s,t] <= x[s,t] <= cap[s,t] y[s,t]   (minimum order and supplier capacity)
             safety <= I[t] <= storage                    (buffer and site storage limit)
Price escalation (e.g. steel WPI trend) makes forward-buying attractive; holding cost (capital,
storage, pilferage risk) and storage limits push the other way. The optimiser proposes; a human
approves (supplier quality, credit terms and site logistics are not fully in the model).
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import Bounds, LinearConstraint, milp


@dataclass(frozen=True)
class SupplierOffer:
    code: str
    prices: tuple[float, ...]        # price per unit in each period (forecast, incl. escalation)
    capacity: tuple[float, ...]      # max quantity per period
    moq: float                       # minimum order quantity when ordering
    fixed_cost: float                # delivery / order handling cost per order


def optimise_procurement(demand: list[float], offers: list[SupplierOffer], holding_cost: float,
                         storage_cap: float, opening_stock: float = 0.0, safety_stock: float = 0.0) -> dict:
    T, S = len(demand), len(offers)
    nx = S * T
    n = 2 * nx + T
    ix = lambda s, t: s * T + t          # noqa: E731
    iy = lambda s, t: nx + s * T + t     # noqa: E731
    ii = lambda t: 2 * nx + t            # noqa: E731
    c = np.zeros(n)
    for s, o in enumerate(offers):
        for t in range(T):
            c[ix(s, t)] = o.prices[t]
            c[iy(s, t)] = o.fixed_cost
    for t in range(T):
        c[ii(t)] = holding_cost
    rows_eq, b_eq = [], []
    for t in range(T):
        r = np.zeros(n)
        r[ii(t)] = 1
        if t > 0:
            r[ii(t - 1)] = -1
        for s in range(S):
            r[ix(s, t)] = -1
        rows_eq.append(r)
        b_eq.append((opening_stock if t == 0 else 0.0) - demand[t])
    rows_cap, rows_moq = [], []
    for s, o in enumerate(offers):
        for t in range(T):
            r = np.zeros(n)
            r[ix(s, t)], r[iy(s, t)] = 1, -o.capacity[t]
            rows_cap.append(r)
            r2 = np.zeros(n)
            r2[ix(s, t)], r2[iy(s, t)] = 1, -o.moq
            rows_moq.append(r2)
    lb = np.zeros(n)
    ub = np.full(n, np.inf)
    for s, o in enumerate(offers):
        for t in range(T):
            ub[ix(s, t)] = o.capacity[t]
            ub[iy(s, t)] = 1
    for t in range(T):
        lb[ii(t)], ub[ii(t)] = safety_stock, storage_cap
    integrality = np.zeros(n)
    integrality[nx:2 * nx] = 1
    res = milp(c, constraints=[LinearConstraint(np.array(rows_eq), b_eq, b_eq),
                               LinearConstraint(np.array(rows_cap), -np.inf, 0),
                               LinearConstraint(np.array(rows_moq), 0, np.inf)],
               integrality=integrality, bounds=Bounds(lb, ub))
    if not res.success:
        return {"status": "infeasible", "message": res.message}
    x = res.x
    plan = {o.code: [round(float(x[ix(s, t)]), 3) for t in range(T)] for s, o in enumerate(offers)}
    inventory = [round(float(x[ii(t)]), 3) for t in range(T)]
    # Baseline: buy each period's demand from the first (incumbent) supplier, no forward buying.
    inc = offers[0]
    stock = opening_stock
    base_cost = 0.0
    for t in range(T):
        need = max(0.0, demand[t] - max(0.0, stock - safety_stock))
        stock = stock + need - demand[t]
        base_cost += inc.prices[t] * need + (inc.fixed_cost if need > 0 else 0.0) + holding_cost * stock
    return {"status": "optimal", "total_cost": float(res.fun), "baseline_cost": base_cost,
            "saving": base_cost - float(res.fun), "plan": plan, "inventory": inventory,
            "orders": {o.code: [int(round(x[iy(s, t)])) for t in range(T)] for s, o in enumerate(offers)}}
