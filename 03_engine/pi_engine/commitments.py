"""Budget–Work order–Billed–Paid control and work-order reconciliation (Precision's monthly steps 10–13).

Status table, by budget head and location:
  budget       latest approved budget version (V0, V1, V2 or V3)
  committed    total value of work orders issued against the head
  balance      budget - committed: positive = still to be awarded, negative = deficit in issued WOs
  billed       gross certified bills       paid  payments made
  payable      net certified - paid        retention held  sum of retention deducted
Work-order reconciliation (billed vs physical progress):
  physical %   duration-weighted % complete of the MSP activities that carry the WO's budget code and location
  billed %     gross billed / WO value
  over-billing billed - physical% x WO value  (> 0: paid ahead of work done, a recovery or overrun risk)
  forecast     billed + (1 - physical%) x WO value: the remaining work at contract rate (step 12)
"""
from __future__ import annotations

from collections import defaultdict
from datetime import date


def latest_budget(budgets: list[dict]) -> dict[tuple[str, str], float]:
    order = {"V0": 0, "V1": 1, "V2": 2, "V3": 3}
    best: dict[tuple[str, str], tuple[int, float]] = {}
    for b in budgets:
        k = (b["head_code"], b["location"])
        v = order.get(b["version"], -1)
        if k not in best or v > best[k][0]:
            best[k] = (v, float(b["amount"]))
    return {k: v[1] for k, v in best.items()}


def status_table(budgets: list[dict], wos: list[dict], bills: list[dict], payments: list[dict]) -> list[dict]:
    bud = latest_budget(budgets)
    wo_key = {w["wo_no"]: (w["head_code"], w["location"]) for w in wos}
    agg = defaultdict(lambda: defaultdict(float))
    for k, v in bud.items():
        agg[k]["budget"] += v
    for w in wos:
        agg[(w["head_code"], w["location"])]["committed"] += float(w["wo_value"])
    for b in bills:
        if str(b.get("certified", "Y")).upper() == "N":
            continue                                   # uncertified bills are not liabilities (see irregularities)
        k = wo_key[b["wo_no"]]
        agg[k]["billed"] += float(b["gross"])
        agg[k]["net_certified"] += float(b["net"])
        agg[k]["retention_held"] += float(b["retention"])
        agg[k]["adv_recovered"] += float(b.get("adv_recovery") or 0.0)
    for p in payments:
        k = wo_key[p["wo_no"]]
        agg[k]["paid"] += float(p["amount"])
        agg[k]["advances" if p.get("kind") == "advance" else "bill_paid"] += float(p["amount"])
    rows = []
    for (head, loc), a in sorted(agg.items()):
        rows.append({"head_code": head, "location": loc, "budget": a["budget"], "committed": a["committed"],
                     "balance": a["budget"] - a["committed"], "billed": a["billed"], "paid": a["paid"],
                     "payable": a["net_certified"] - a["bill_paid"], "retention_held": a["retention_held"],
                     "advance_outstanding": a["advances"] - a["adv_recovered"]})
    return rows


def irregularities(budgets: list[dict], wos: list[dict], bills: list[dict], tol: float = 0.03) -> list[dict]:
    """Deterministic WO/bill checks (deck: 'irregularities in WO/PO against budget items')."""
    bud = latest_budget(budgets)
    out = []
    committed = defaultdict(float)
    for w in wos:
        committed[(w["head_code"], w["location"])] += float(w["wo_value"])
    for (head, loc), c in sorted(committed.items()):
        b = bud.get((head, loc))
        if b is None:
            out.append({"check": "WO-OUTSIDE-BUDGET", "ref": f"{head}/{loc}", "amount": c, "detail": "no budget line"})
        elif c > b * (1 + tol):
            out.append({"check": "WO-ABOVE-BUDGET", "ref": f"{head}/{loc}", "amount": c - b,
                        "detail": f"committed {c:,.0f} vs budget {b:,.0f} ({c / b - 1:+.1%})"})
    seen: dict[tuple, str] = {}
    for b in sorted(bills, key=lambda x: x["bill_no"]):
        sig = (b["wo_no"], b["bill_date"], round(float(b["gross"])))
        if sig in seen:
            out.append({"check": "BILL-DUPLICATE", "ref": b["bill_no"], "amount": float(b["gross"]),
                        "detail": f"same WO, date and amount as {seen[sig]}; certified={b.get('certified')}"})
        else:
            seen[sig] = b["bill_no"]
    return out


def missed_demands(bookings: list[dict], plans: dict[str, list[dict]], collections: list[dict],
                   stage_done: dict[str, date], data_date: date) -> list[dict]:
    """Customer demands that should have been raised (stage complete) but have no collection record."""
    raised = {(c["booking_id"], c["milestone"]) for c in collections}
    out = []
    for bk in bookings:
        for ms in plans.get(f'{bk["plan"]}-{bk["tower"]}', []):
            due_on = ms["due_on"]
            if not due_on.startswith("stage:"):
                continue
            done = stage_done.get(due_on.split(":", 1)[1])
            if done is None:
                continue
            due = max(done, date.fromisoformat(bk["booking_date"]))
            if due < data_date and (bk["booking_id"], ms["milestone"]) not in raised:
                out.append({"booking_id": bk["booking_id"], "milestone": ms["milestone"], "due": due.isoformat(),
                            "amount": float(bk["value"]) * float(ms["pct"])})
    return out


def physical_progress(tasks: list, code_field: str = "Text1", loc_field: str = "Text2") -> dict[tuple[str, str], float]:
    """Duration-weighted % complete per (budget code, location) from MSP tasks (msp.MspTask)."""
    num, den = defaultdict(float), defaultdict(float)
    for t in tasks:
        if t.summary or t.milestone or code_field not in t.fields:
            continue
        k = (t.fields[code_field], t.fields.get(loc_field, ""))
        w = max(t.duration_days, 1.0)
        num[k] += w * t.pct_complete
        den[k] += w
    return {k: num[k] / den[k] for k in den}


def wo_reconciliation(wos: list[dict], bills: list[dict], physical: dict[tuple[str, str], float]) -> list[dict]:
    billed = defaultdict(float)
    for b in bills:
        billed[b["wo_no"]] += float(b["gross"])
    rows = []
    for w in wos:
        value = float(w["wo_value"])
        phys = physical.get((w["head_code"], w["location"]))
        b = billed[w["wo_no"]]
        if phys is None:
            rows.append({**w, "physical_pct": None, "billed_pct": b / value if value else None, "over_billing": None,
                         "forecast_final": None, "note": "no linked MSP activities (check Text1/Text2 codes)"})
            continue
        rows.append({**w, "physical_pct": phys, "billed_pct": b / value if value else None,
                     "over_billing": b - phys * value, "forecast_final": b + (1 - phys) * value, "note": ""})
    return sorted(rows, key=lambda r: -(r["over_billing"] or 0))
