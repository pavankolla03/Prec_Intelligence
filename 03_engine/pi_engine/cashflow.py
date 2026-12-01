"""Schedule-driven cash flow, fund flow and TVM: the computation behind Precision's monthly cash statements.

Cash-out, per budget line linked to schedule activities:
  1. The line's amount accrues over its activities' days. When several activities are linked, the
     amount is split by duration; it is then spread pro rata to calendar days in each month.
  2. The payment logic is applied:
     - An advance of advance_pct is paid advance_lead_months before work starts and recovered pro rata
       from each bill.
     - Running-account (RA) bills are raised every bill_cycle_months on the work accrued since the last
       bill, and each bill is paid after credit_days.
     - retention_pct is withheld from each bill and released retention_release_months after the line's
       last activity finishes.
     - Total paid always equals the line amount (tested).
Cash-in, per booking:
  - Each plan milestone (a % of agreement value) falls due on booking, on agreement, or when a linked
    schedule milestone finishes.
  - A milestone already reached when the unit is sold falls due at booking ("catch-up" demand, as under a
    construction-linked plan, CLP).
  - Receipts arrive after a collection delay; in production the delay is learned from past collections.
  - Unsold units are booked at a scenario velocity (bookings per month) and price.
Fund flow:
  - net = inflow - outflow each month, and the balance runs from an opening balance.
  - Reported: peak deficit, the fund input needed to keep the balance above a floor, and the minimum sales
    velocity that needs no input.
TVM budget (Precision's method, reproduced exactly from the case-study deck): each month's outflow is carried
at simple interest r a year to the final month:
    TVM = sum over months t of C_t * (1 + r * (T - t) / 12)
Compound-to-end and present-value variants are provided for comparison.
"""
from __future__ import annotations

import calendar
import math
from dataclasses import dataclass, field
from datetime import date, timedelta


def month_key(d: date) -> tuple[int, int]:
    return (d.year, d.month)


def add_months_key(k: tuple[int, int], n: int) -> tuple[int, int]:
    y, m = divmod(k[0] * 12 + (k[1] - 1) + n, 12)
    return (y, m + 1)


def month_span(a: tuple[int, int], b: tuple[int, int]) -> list[tuple[int, int]]:
    out, k = [], a
    while k <= b:
        out.append(k)
        k = add_months_key(k, 1)
    return out


def months_between(a: tuple[int, int], b: tuple[int, int]) -> int:
    return (b[0] - a[0]) * 12 + (b[1] - a[1])


@dataclass(frozen=True)
class PaymentLogic:
    advance_pct: float = 0.0
    advance_lead_months: int = 1
    bill_cycle_months: int = 1
    credit_days: int = 30
    retention_pct: float = 0.0
    retention_release_months: int = 12


@dataclass(frozen=True)
class SchedActivity:
    id: str
    start: date
    finish: date          # forecast finish (MSP Finish); for milestones start == finish


@dataclass(frozen=True)
class BudgetLine:
    code: str
    location: str
    amount: float
    logic: PaymentLogic
    activities: tuple[str, ...]


def _spread_days(start: date, finish: date, amount: float) -> dict[tuple[int, int], float]:
    days = (finish - start).days + 1
    if days <= 0 or amount == 0:
        return {month_key(start): amount}
    out: dict[tuple[int, int], float] = {}
    d = start
    while d <= finish:
        last = date(d.year, d.month, calendar.monthrange(d.year, d.month)[1])
        seg_end = min(last, finish)
        n = (seg_end - d).days + 1
        out[month_key(d)] = out.get(month_key(d), 0.0) + amount * n / days
        d = seg_end + timedelta(days=1)
    return out


def accrual(line: BudgetLine, acts: dict[str, SchedActivity]) -> dict[tuple[int, int], float]:
    linked = [acts[a] for a in line.activities if a in acts]
    if not linked:
        raise KeyError(f"budget line {line.code}/{line.location} is not linked to any schedule activity")
    dur = [max(1, (a.finish - a.start).days + 1) for a in linked]
    total = sum(dur)
    out: dict[tuple[int, int], float] = {}
    for a, d in zip(linked, dur):
        for k, v in _spread_days(a.start, a.finish, line.amount * d / total).items():
            out[k] = out.get(k, 0.0) + v
    return out


def payments(line: BudgetLine, acts: dict[str, SchedActivity]) -> dict[tuple[int, int], float]:
    """Cash-out by month for one line under its payment logic (sum equals line.amount)."""
    lg = line.logic
    acc = accrual(line, acts)
    months = sorted(acc)
    first, last = months[0], months[-1]
    out: dict[tuple[int, int], float] = {}

    def pay(k: tuple[int, int], v: float) -> None:
        if abs(v) > 1e-9:
            out[k] = out.get(k, 0.0) + v

    advance = line.amount * lg.advance_pct
    pay(add_months_key(first, -lg.advance_lead_months), advance)
    lag = round(lg.credit_days / 30.4375)
    cycle = max(1, lg.bill_cycle_months)
    pending, retention, recovered = 0.0, 0.0, 0.0
    span = month_span(first, last)
    for i, k in enumerate(span):
        pending += acc.get(k, 0.0)
        if (i + 1) % cycle == 0 or k == last:
            gross = pending
            rec = min(advance - recovered, gross * lg.advance_pct) if advance > 0 else 0.0
            if k == last and advance > 0:
                rec = advance - recovered            # recover any remainder on the final bill
            ret = gross * lg.retention_pct
            recovered += rec
            retention += ret
            pay(add_months_key(k, lag), gross - rec - ret)
            pending = 0.0
    pay(add_months_key(last, lg.retention_release_months), retention)
    return out


@dataclass(frozen=True)
class PlanMilestone:
    name: str
    pct: float
    trigger: str          # "booking" | "agreement" | "activity:<id>" | "handover"


@dataclass(frozen=True)
class Booking:
    unit: str
    booking_date: date
    value: float
    plan: str             # plan code, e.g. "CLP" or "OTP"


@dataclass(frozen=True)
class SalesScenario:
    unsold_units: int
    avg_value: float
    velocity_per_month: float
    start: date
    plan_mix: dict[str, float]           # e.g. {"CLP": 0.9, "OTP": 0.1}
    collection_delay_days: int = 45      # demand → receipt (learned from history in production)
    agreement_lag_days: int = 30


def inflows(bookings: list[Booking], plans: dict[str, list[PlanMilestone]], acts: dict[str, SchedActivity],
            handover: date, delay_days: int = 45, agreement_lag_days: int = 30) -> dict[tuple[int, int], float]:
    out: dict[tuple[int, int], float] = {}
    for b in bookings:
        for ms in plans[b.plan]:
            if ms.trigger == "booking":
                due = b.booking_date
            elif ms.trigger == "agreement":
                due = b.booking_date + timedelta(days=agreement_lag_days)
            elif ms.trigger == "handover":
                due = handover
            elif ms.trigger.startswith("activity:"):
                a = acts[ms.trigger.split(":", 1)[1]]
                due = max(a.finish, b.booking_date)          # stage already reached → catch-up at booking
            else:
                raise ValueError(f"unknown trigger {ms.trigger}")
            k = month_key(due + timedelta(days=delay_days))
            out[k] = out.get(k, 0.0) + b.value * ms.pct
    return out


def projected_bookings(s: SalesScenario) -> list[Booking]:
    if s.velocity_per_month <= 0 or s.unsold_units <= 0:
        return []                                       # no sales: unsold stock stays unsold
    out, sold, i = [], 0.0, 0
    plans = sorted(s.plan_mix.items())
    while sold + 1e-9 < s.unsold_units:
        n = min(s.velocity_per_month, s.unsold_units - sold)
        d = date(*add_months_key(month_key(s.start), i), 15)
        for plan, share in plans:
            if n * share > 0:
                out.append(Booking(f"proj-{i}-{plan}", d, s.avg_value * n * share, plan))
        sold += n
        i += 1
    return out


def tvm_budget(outflows: dict[tuple[int, int], float], annual_rate: float = 0.12, method: str = "simple_to_end") -> float:
    if not outflows:
        return 0.0
    ks = sorted(outflows)
    end = ks[-1]
    total = 0.0
    for k in ks:
        t = months_between(k, end)
        if method == "simple_to_end":
            f = 1 + annual_rate * t / 12
        elif method == "compound_to_end":
            f = (1 + annual_rate) ** (t / 12)
        elif method == "pv_to_start":
            f = (1 + annual_rate) ** (-months_between(ks[0], k) / 12)
        else:
            raise ValueError(method)
        total += outflows[k] * f
    return total


@dataclass
class FundFlow:
    months: list[tuple[int, int]]
    inflow: list[float]
    outflow: list[float]
    net: list[float]
    balance: list[float]
    peak_deficit: float
    first_deficit_month: tuple[int, int] | None
    fund_input_needed: float
    tvm_budget: float
    duration_months: int
    total_outflow: float
    total_inflow: float
    notes: list[str] = field(default_factory=list)


def fund_flow(outflows: dict, inflows_: dict, opening_balance: float = 0.0, floor: float = 0.0,
              annual_rate: float = 0.12) -> FundFlow:
    ks = month_span(min(list(outflows) + list(inflows_)), max(list(outflows) + list(inflows_)))
    inn = [inflows_.get(k, 0.0) for k in ks]
    out = [outflows.get(k, 0.0) for k in ks]
    net = [i - o for i, o in zip(inn, out)]
    bal, b = [], opening_balance
    for n in net:
        b += n
        bal.append(b)
    low = min(bal)
    first = next((k for k, v in zip(ks, bal) if v < floor), None)
    cost_months = [k for k in ks if outflows.get(k, 0.0) > 0]
    return FundFlow(ks, inn, out, net, bal, min(0.0, low), first, max(0.0, floor - low),
                    tvm_budget(outflows, annual_rate), months_between(cost_months[0], cost_months[-1]) + 1,
                    sum(out), sum(inn))


def project_outflows(lines: list[BudgetLine], acts: dict[str, SchedActivity]) -> dict[tuple[int, int], float]:
    total: dict[tuple[int, int], float] = {}
    for ln in lines:
        for k, v in payments(ln, acts).items():
            total[k] = total.get(k, 0.0) + v
    return total


def min_velocity(lines, acts, bookings, plans, sales: SalesScenario, handover: date, floor: float = 0.0,
                 opening_balance: float = 0.0, hi: float = 200.0) -> float | None:
    """Smallest bookings/month for unsold stock that keeps the balance above the floor (bisection)."""
    outs = project_outflows(lines, acts)

    def ok(v: float) -> bool:
        s = SalesScenario(sales.unsold_units, sales.avg_value, v, sales.start, sales.plan_mix,
                          sales.collection_delay_days, sales.agreement_lag_days)
        inn = inflows(bookings + projected_bookings(s), plans, acts, handover, s.collection_delay_days, s.agreement_lag_days)
        return fund_flow(outs, inn, opening_balance, floor).fund_input_needed <= 1e-6

    if not ok(hi):
        return None
    lo = 0.25
    if ok(lo):
        return lo
    for _ in range(40):
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if ok(mid) else (mid, hi)
    return math.ceil(hi * 4) / 4
