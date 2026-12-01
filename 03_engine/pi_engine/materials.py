"""Material reconciliation: should-have-used vs issued vs received vs in stock.

For each material (quantities in its base unit):
  theoretical   = sum executed_qty x norm                         (CALCULATED from ACTUAL progress)
  allowable     = theoretical x (1 + allowable wastage)           (norm tolerance, e.g. CPWD GCC Cl.38)
  wastage %     = issued / theoretical - 1
  excess        = max(0, issued - allowable)        excess value = excess x weighted average rate
  unaccounted   = received - issued - counted stock (needs a recent stock count)
  surplus       = received - issued - remaining allowable requirement   (> 0 => over-procured)
  price var.    = (average paid rate - budget rate) x received
Variance decomposition follows standard costing: usage variance at budget rate + price variance.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
from datetime import date


@dataclass
class MaterialLine:
    material: str
    uom: str
    theoretical: float
    allowable: float
    allowable_pct: float
    issued: float
    received: float
    stock: float | None
    stock_date: date | None
    wastage_pct: float
    excess_qty: float
    avg_rate: float | None
    excess_value_inr: float
    unaccounted_qty: float | None
    unaccounted_pct: float | None
    unaccounted_value_inr: float | None
    remaining_allowable: float | None
    surplus_qty: float | None
    surplus_value_inr: float | None
    budget_rate: float | None
    price_variance_inr: float | None
    sources: list[str]

    def as_dict(self) -> dict:
        return asdict(self)


def reconcile(requirement: dict[str, dict], txns: list[dict],
              remaining_requirement: dict[str, dict] | None = None,
              budget_rates: dict[str, float] | None = None) -> list[MaterialLine]:
    """txns: dicts with material, txn_type, qty (base unit), rate (receipts), txn_date."""
    by_mat: dict[str, list[dict]] = {}
    for t in txns:
        by_mat.setdefault(t["material"], []).append(t)
    lines = []
    for mat in sorted(set(requirement) | set(by_mat)):
        req = requirement.get(mat, {"theoretical": 0.0, "allowable": 0.0, "allowable_pct": 0.0, "uom": "", "sources": []})
        ts = by_mat.get(mat, [])
        receipts = [t for t in ts if t["txn_type"] in ("RECEIPT", "TRANSFER_IN")]
        received = sum(t["qty"] for t in receipts) - sum(t["qty"] for t in ts if t["txn_type"] == "TRANSFER_OUT")
        issued = sum(t["qty"] for t in ts if t["txn_type"] == "ISSUE") - sum(t["qty"] for t in ts if t["txn_type"] == "RETURN")
        counts = sorted((t for t in ts if t["txn_type"] == "STOCK_COUNT"), key=lambda t: t["txn_date"])
        stock = counts[-1]["qty"] if counts else None
        stock_date = counts[-1]["txn_date"] if counts else None
        paid = [(t["qty"], t["rate"]) for t in receipts if t.get("rate") is not None]
        qty_paid = sum(q for q, _ in paid)
        avg_rate = sum(q * r for q, r in paid) / qty_paid if qty_paid > 0 else None
        theo, allow = req["theoretical"], req["allowable"]
        wastage = issued / theo - 1 if theo > 0 else float("nan")
        excess = max(0.0, issued - allow)
        unacc = received - issued - stock if stock is not None else None
        rem = (remaining_requirement or {}).get(mat, {}).get("allowable") if remaining_requirement is not None else None
        surplus = (received - issued - rem) if rem is not None else None
        brate = (budget_rates or {}).get(mat)
        lines.append(MaterialLine(
            material=mat, uom=req.get("uom", ""), theoretical=theo, allowable=allow,
            allowable_pct=req.get("allowable_pct", 0.0), issued=issued, received=received,
            stock=stock, stock_date=stock_date, wastage_pct=wastage, excess_qty=excess, avg_rate=avg_rate,
            excess_value_inr=excess * (avg_rate or 0.0),
            unaccounted_qty=unacc,
            unaccounted_pct=(unacc / received) if (unacc is not None and received > 0) else None,
            unaccounted_value_inr=(max(0.0, unacc) * (avg_rate or 0.0)) if unacc is not None else None,
            remaining_allowable=rem, surplus_qty=surplus,
            surplus_value_inr=(max(0.0, surplus) * (avg_rate or 0.0)) if surplus is not None else None,
            budget_rate=brate,
            price_variance_inr=((avg_rate - brate) * received) if (avg_rate is not None and brate is not None) else None,
            sources=list(req.get("sources", []))))
    return lines
