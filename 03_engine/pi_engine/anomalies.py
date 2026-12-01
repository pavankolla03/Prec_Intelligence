"""Anomaly detection that works on small data: robust statistics, duplicate logic and SPC.

* Modified z-score (Iglewicz & Hoaglin): z = 0.6745 (x - median) / MAD; |z| > 3.5 flags an outlier.
  Medians/MADs are not dragged by the outliers they are meant to find, unlike mean/SD.
* Duplicate invoices: same supplier + same document number, or same supplier + same amount within 3 days.
* EWMA control chart (Roberts 1959; Montgomery): z_t = lam x_t + (1 - lam) z_{t-1};
  limits mu0 +/- L sigma sqrt(lam/(2-lam) (1-(1-lam)^(2t))). Detects slow drifts in consumption rates.
Transaction-level problems (thousands of invoice lines) are where data volume supports statistics/ML;
project-level outcomes (15 projects) are not.
"""
from __future__ import annotations

import math
from statistics import median


def robust_z(values: list[float]) -> list[float]:
    med = median(values)
    mad = median([abs(v - med) for v in values])
    if mad == 0:
        return [0.0 for _ in values]
    return [0.6745 * (v - med) / mad for v in values]


def price_outliers(lines: list[dict], group_keys: tuple[str, ...] = ("material",), rate_key: str = "rate",
                   threshold: float = 3.5, min_group: int = 5) -> list[dict]:
    """lines: dicts with the group keys, rate_key, qty and optional 'index' (market price index).
    Use rate_key='norm_rate' (= rate / market index) to compare suppliers across months without the
    market trend (e.g. steel WPI) masquerading as overpricing. Returns flagged lines with excess paid."""
    groups: dict[tuple, list[dict]] = {}
    for ln in lines:
        groups.setdefault(tuple(ln[k] for k in group_keys), []).append(ln)
    flagged = []
    for key, grp in groups.items():
        if len(grp) < min_group:
            continue
        rates = [g[rate_key] for g in grp]
        med = median(rates)
        for g, z in zip(grp, robust_z(rates)):
            if z > threshold:
                flagged.append({**g, "robust_z": round(z, 2), "peer_median_rate": med,
                                "excess_paid_inr": (g[rate_key] - med) * g.get("index", 1.0) * g["qty"],
                                "peer_group": key, "peer_n": len(grp)})
    return flagged


def duplicate_invoices(lines: list[dict], day_window: int = 3) -> list[list[dict]]:
    """lines: dicts with supplier, doc_no, amount, txn_date (date). Returns groups of suspected duplicates."""
    groups: list[list[dict]] = []
    by_doc: dict[tuple, list[dict]] = {}
    for ln in lines:
        by_doc.setdefault((ln["supplier"], ln["doc_no"]), []).append(ln)
    seen = set()
    for grp in by_doc.values():
        if len(grp) > 1:
            groups.append(grp)
            seen.update(id(g) for g in grp)
    rest = sorted((ln for ln in lines if id(ln) not in seen), key=lambda r: (r["supplier"], round(r["amount"], 2), r["txn_date"]))
    for a, b in zip(rest, rest[1:]):
        if a["supplier"] == b["supplier"] and abs(a["amount"] - b["amount"]) < 0.5 and abs((b["txn_date"] - a["txn_date"]).days) <= day_window:
            groups.append([a, b])
    return groups


def ewma_chart(series: list[float], target: float | None = None, sigma: float | None = None,
               lam: float = 0.2, L: float = 3.0, phase1: int = 6) -> list[dict]:
    if len(series) < 2:
        return []
    base = series[:phase1] if len(series) > phase1 else series
    mu0 = target if target is not None else sum(base) / len(base)
    s = sigma if sigma is not None else (math.sqrt(sum((x - mu0) ** 2 for x in base) / max(len(base) - 1, 1)) or 1e-9)
    z, out = mu0, []
    for t, x in enumerate(series, start=1):
        z = lam * x + (1 - lam) * z
        half = L * s * math.sqrt(lam / (2 - lam) * (1 - (1 - lam) ** (2 * t)))
        out.append({"t": t, "x": x, "ewma": z, "ucl": mu0 + half, "lcl": mu0 - half,
                    "signal": z > mu0 + half or z < mu0 - half})
    return out
