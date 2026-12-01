"""Synthetic 'client MIS' for Project Q: a SQLite stand-in for Precision's SQL database, plus MS Project XML.

EVERYTHING HERE IS SYNTHETIC: it is not client data and not any real project.
Project Q: 3 towers x 16 floors x 8 flats = 384 units, construction budget about ₹420 Cr.
Start 2025-01-01, data date 2026-11-01.

Files written:
  precision_mis.db
      tables: mis_project, mis_budget (V0/V1/V2), mis_work_order, mis_bill, mis_payment, mis_booking,
      mis_payment_plan, mis_collection, mis_fund_input
      mis_booking has buyer_name and buyer_phone columns that the sync must never read.
  PQ_A_sequential.xml    MSPDI plan, scenario A: T1 and T2 together, T3 fourteen months later
  PQ_B_simultaneous.xml  MSPDI plan, scenario B: all three towers within two months
  PQ_A_status.xml        scenario A as executed, status date 2026-11-01, T2 running 15% slow;
                         baseline = plan A

MSP conventions:
  Text1 = budget head
  Text2 = location (tower or SITE)
  Text3 = stage code on the activities and milestones that trigger customer demands
          (e.g. T1-M5 = slab 5 of tower T1)

Planted findings, for the demo and tests:
  - over-billing on WO-FIN-T2 and WO-STR-T3; under-billing on WO-LIFT-T2
  - WO-MEP-T2 issued above its budget line
  - a duplicate, uncertified RA bill on WO-STR-T1 (deleted in next month's data)
  - five T3 slab-5 demands never raised, although the stage is complete

add_next_month() appends November 2026, all with later updated_at values:
  bills, payments, receipts, bookings, a V3 budget revision, and deletion of the duplicate bill.
This gives the incremental sync new, changed and deleted rows to find.
"""
from __future__ import annotations

import math
import sqlite3
from collections import defaultdict
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from .cpm import Activity, cpm
from .msp import MspProject, MspTask, write_mspdi

START = date(2025, 1, 1)
DATA_DATE = date(2026, 11, 1)
LAUNCH = date(2025, 3, 1)
TOWERS = ("T1", "T2", "T3")
UNITS_PER_TOWER = 16 * 8
CR = 1e7
HEADS = {"FND": 10, "STR": 42, "MAS": 13, "MEP": 18, "FIN": 32, "LIFT": 10}       # ₹ Cr per tower (budget V1)
SITE = {"EXT": 25, "PRE": 20}                                                      # ₹ Cr site-wide (budget V1)
LOGIC = {  # head -> (advance share, credit days, retention share): synthetic contract terms
    "FND": (0.05, 30, 0.05), "STR": (0.05, 30, 0.05), "MAS": (0.05, 30, 0.05), "MEP": (0.10, 30, 0.05),
    "FIN": (0.10, 45, 0.05), "LIFT": (0.20, 30, 0.05), "EXT": (0.05, 30, 0.05), "PRE": (0.0, 15, 0.0)}
VENDORS = {"FND": "Civil contractor A", "STR": "Civil contractor A", "MAS": "Masonry contractor B",
           "MEP": "MEP contractor C", "FIN": "Finishes contractor D", "LIFT": "Lift vendor E",
           "EXT": "Landscape contractor F", "PRE": "Site overheads"}
TEMPLATE = [  # key, name, budget head, duration (days), predecessors [(key, FS lag days)], milestone
    ("FND", "Excavation & foundation", "FND", 90, [], False),
    ("S1", "Slabs 1-5", "STR", 100, [("FND", 0)], False),
    ("M5", "Slab 5 cast", None, 0, [("S1", 0)], True),
    ("S2", "Slabs 6-10", "STR", 100, [("S1", 0)], False),
    ("M10", "Slab 10 cast", None, 0, [("S2", 0)], True),
    ("S3", "Slabs 11-16 & terrace", "STR", 120, [("S2", 0)], False),
    ("MTOP", "Top slab cast", None, 0, [("S3", 0)], True),
    ("MAS", "Masonry & plaster", "MAS", 210, [("S1", 30)], False),
    ("MMAS", "Masonry complete", None, 0, [("MAS", 0)], True),
    ("MEP", "MEP rough-in and fixtures", "MEP", 300, [("S1", 60)], False),
    ("LIFT", "Lifts", "LIFT", 120, [("S3", 60)], False),
    ("FIN", "Finishes", "FIN", 240, [("MAS", -60)], False),
    ("MFIN", "Finishes complete", None, 0, [("FIN", 0)], True),
    ("HAND", "Tower handover", None, 0, [("FIN", 0), ("LIFT", 0), ("MEP", 0)], True)]
STAGES = ("FND", "M5", "M10", "MTOP", "MMAS", "MFIN", "HAND")       # carry a Text3 stage code
WO_FACTOR = {"WO-MEP-T2": 1.08}                                     # planted: issued above budget
BILL_BIAS = {"WO-FIN-T2": 0.10, "WO-STR-T3": 0.08, "WO-LIFT-T2": -0.05}   # planted billing ahead/behind work
MISSED_DEMANDS = ("T3", "Slab 5", 5)                                # planted: demands never raised


def _ts(d: date) -> str:
    return f"{d.isoformat()}T18:00:00"


def _next_month(d: date) -> date:
    return date(d.year + (d.month == 12), d.month % 12 + 1, 1)


def _at(day: float) -> datetime:
    return datetime.combine(START, datetime.min.time()) + timedelta(days=day)


def _schedule(tower_starts: dict[str, int], slow: dict[str, float] | None = None) -> tuple[list[MspTask], dict[str, int]]:
    """CPM-scheduled MSP tasks for the towers (7-day site calendar, 8 h a day) plus site-wide work."""
    slow = slow or {}
    acts, info, uid = {}, {}, 1
    for tw in tower_starts:
        for key, name, head, dur, preds, ms in TEMPLATE:
            k = f"{tw}-{key}"
            acts[k] = Activity(k, f"{tw} · {name}", round(dur * slow.get(tw, 1.0)), [(f"{tw}-{p}", lag) for p, lag in preds])
            fields = {"Text1": head, "Text2": tw} if head else {}
            if key in STAGES:
                fields["Text3"] = k
            info[k] = (uid, ms, fields)
            uid += 1
    res = cpm(acts, start_floor={f"{tw}-FND": float(off) for tw, off in tower_starts.items()})
    es, ef = dict(res.es), dict(res.ef)
    end = max(ef.values())
    extra = {"SITE-PRE": ("Site preliminaries", 0.0, end, {"Text1": "PRE", "Text2": "SITE"}),
             "SITE-EXT": ("External works & amenities", end - 240, end, {"Text1": "EXT", "Text2": "SITE"})}
    for k, (_, s, f, fields) in extra.items():
        info[k] = (uid, False, fields)
        es[k], ef[k] = s, f
        uid += 1
    info["HANDOVER"] = (uid, True, {"Text3": "HANDOVER"})
    es["HANDOVER"] = ef["HANDOVER"] = end
    keymap = {k: v[0] for k, v in info.items()}
    names = {k: a.name for k, a in acts.items()} | {k: v[0] for k, v in extra.items()} | {"HANDOVER": "Project handover"}
    preds = {k: [(keymap[p], "FS", float(lag)) for p, lag in a.preds] for k, a in acts.items()}
    preds["HANDOVER"] = [(keymap[f"{tw}-HAND"], "FS", 0.0) for tw in tower_starts]
    tasks = []
    for k, (u, ms, fields) in sorted(info.items(), key=lambda kv: kv[1][0]):
        s = _at(es[k]) + timedelta(hours=8)
        f = s if ms else _at(ef[k]) - timedelta(hours=7)          # last working day, 17:00
        tasks.append(MspTask(u, names[k], s, f, 0.0 if ms else ef[k] - es[k], milestone=ms, preds=preds.get(k, []),
                             fields=fields, baseline_start=s, baseline_finish=f))
    return tasks, keymap


def _pct_at(t: MspTask, when: datetime) -> float:
    if t.milestone:
        return 1.0 if t.start < when else 0.0
    if t.finish <= when:
        return 1.0
    if t.start >= when:
        return 0.0
    return (when - t.start).total_seconds() / max((t.finish - t.start).total_seconds(), 1.0)


def _group_progress(tasks: list[MspTask], when: datetime) -> float:
    """Duration-weighted % complete, the same weighting as commitments.physical_progress."""
    w = [max(t.duration_days, 1.0) for t in tasks]
    return sum(wi * _pct_at(t, when) for wi, t in zip(w, tasks)) / sum(w)


def _status(tasks: list[MspTask], baseline: list[MspTask], data_date: date) -> list[MspTask]:
    dd = datetime.combine(data_date, datetime.min.time())
    base = {t.uid: t for t in baseline}
    out = []
    for t in tasks:
        pct = _pct_at(t, dd)
        b = base[t.uid]
        out.append(MspTask(t.uid, t.name, t.start, t.finish, t.duration_days, round(pct, 4), t.milestone, False, 1,
                           b.start, b.finish, t.start if pct > 0 else None, t.finish if pct >= 1 else None,
                           None if t.milestone else round(t.duration_days * (1 - pct), 2), t.preds, t.fields))
    return out


def plans_for() -> dict[str, list[tuple[str, float, str]]]:
    """Synthetic payment plans: a construction-linked plan (CLP) per tower and a down-payment plan (OTP)."""
    plans = {}
    for tw in TOWERS:
        plans[f"CLP-{tw}"] = [("Booking", 0.10, "booking"), ("Agreement", 0.10, "agreement"),
                              ("Foundation", 0.10, f"stage:{tw}-FND"), ("Slab 5", 0.10, f"stage:{tw}-M5"),
                              ("Slab 10", 0.10, f"stage:{tw}-M10"), ("Top slab", 0.10, f"stage:{tw}-MTOP"),
                              ("Masonry", 0.15, f"stage:{tw}-MMAS"), ("Finishes", 0.10, f"stage:{tw}-MFIN"),
                              ("Handover", 0.15, f"stage:{tw}-HAND")]
        plans[f"OTP-{tw}"] = [("Booking", 0.10, "booking"), ("Agreement", 0.90, "agreement")]
    return plans


SCHEMA = """
CREATE TABLE mis_project (proj_code TEXT PRIMARY KEY, proj_name TEXT, towers INTEGER, units INTEGER, start_dt TEXT,
                          updated_at TEXT);
CREATE TABLE mis_budget (proj_code TEXT, version TEXT, head_code TEXT, location TEXT, amount REAL, approved_on TEXT,
                         updated_at TEXT);
CREATE TABLE mis_work_order (wo_no TEXT PRIMARY KEY, proj_code TEXT, vendor TEXT, head_code TEXT, location TEXT,
                             wo_date TEXT, wo_value REAL, advance_pct REAL, credit_days INTEGER, retention_pct REAL,
                             updated_at TEXT);
CREATE TABLE mis_bill (bill_no TEXT PRIMARY KEY, wo_no TEXT, bill_date TEXT, gross REAL, retention REAL,
                       adv_recovery REAL, net REAL, certified TEXT, updated_at TEXT);
CREATE TABLE mis_payment (pay_id TEXT PRIMARY KEY, wo_no TEXT, bill_no TEXT, pay_date TEXT, amount REAL, kind TEXT,
                          updated_at TEXT);
CREATE TABLE mis_booking (booking_id TEXT PRIMARY KEY, proj_code TEXT, tower TEXT, unit_no TEXT, booking_date TEXT,
                          agreement_value REAL, plan TEXT, buyer_name TEXT, buyer_phone TEXT, updated_at TEXT);
CREATE TABLE mis_payment_plan (plan_code TEXT, seq INTEGER, milestone TEXT, pct REAL, due_on TEXT, updated_at TEXT);
CREATE TABLE mis_collection (booking_id TEXT, milestone TEXT, due_date TEXT, amount_due REAL, received_date TEXT,
                             amount_received REAL, updated_at TEXT);
CREATE TABLE mis_fund_input (entry_id TEXT PRIMARY KEY, entry_date TEXT, source TEXT, amount REAL, updated_at TEXT);
"""


def generate(out_dir: str | Path, seed: int = 7) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    plan_a, keys = _schedule({"T1": 0, "T2": 30, "T3": 420})
    plan_b, _ = _schedule({"T1": 0, "T2": 30, "T3": 60})
    exec_a, _ = _schedule({"T1": 0, "T2": 30, "T3": 420}, slow={"T2": 1.15})
    status = _status(exec_a, plan_a, DATA_DATE)
    t0 = datetime.combine(START, datetime.min.time())
    for name, tasks, sd in (("PQ_A_sequential.xml", plan_a, None), ("PQ_B_simultaneous.xml", plan_b, None),
                            ("PQ_A_status.xml", status, DATA_DATE)):
        write_mspdi(MspProject("Project Q (SYNTHETIC)", t0, datetime.combine(sd, datetime.min.time()) if sd else None,
                               480, tasks), out / name)

    db_path = out / "precision_mis.db"
    if db_path.exists():
        db_path.unlink()
    db = sqlite3.connect(db_path)
    db.executescript(SCHEMA)
    db.execute("INSERT INTO mis_project VALUES ('PQ', 'Project Q (SYNTHETIC)', 3, ?, ?, ?)",
               (len(TOWERS) * UNITS_PER_TOWER, START.isoformat(), _ts(date(2024, 10, 1))))
    for ver, factor, when in (("V0", 0.95, date(2024, 10, 1)), ("V1", 1.0, date(2024, 12, 15)), ("V2", None, date(2026, 1, 15))):
        for tw in TOWERS:
            for h, cr in HEADS.items():
                f = factor if factor else {"FIN": 1.06, "STR": 1.03}.get(h, 1.0)
                db.execute("INSERT INTO mis_budget VALUES ('PQ', ?, ?, ?, ?, ?, ?)", (ver, h, tw, cr * CR * f, when.isoformat(), _ts(when)))
        for h, cr in SITE.items():
            db.execute("INSERT INTO mis_budget VALUES ('PQ', ?, ?, 'SITE', ?, ?, ?)",
                       (ver, h, cr * CR * (factor or 1.0), when.isoformat(), _ts(when)))

    dd = datetime.combine(DATA_DATE, datetime.min.time())
    groups: dict[tuple[str, str], list[MspTask]] = defaultdict(list)
    for t in status:
        if not t.milestone and "Text1" in t.fields:
            groups[(t.fields["Text1"], t.fields["Text2"])].append(t)
    wo_rows, bills, pays = [], [], []
    for (head, loc), tasks in sorted(groups.items()):
        start = min(t.start for t in tasks)
        if start >= dd:
            continue                                                       # not awarded yet
        wo_no = f"WO-{head}-{loc}"
        budget_v1 = (SITE[head] if loc == "SITE" else HEADS[head]) * CR
        value = round(budget_v1 * WO_FACTOR.get(wo_no, float(rng.uniform(0.95, 1.02))), -4)
        adv, credit, ret = LOGIC[head]
        wo_date = (start - timedelta(days=20)).date()
        wo_rows.append((wo_no, "PQ", VENDORS[head], head, loc, wo_date.isoformat(), value, adv, credit, ret, _ts(wo_date)))
        if adv > 0:
            pd = wo_date + timedelta(days=7)
            pays.append((f"ADV-{wo_no}", wo_no, None, pd.isoformat(), round(value * adv, 0), "advance", _ts(pd)))
        bias = BILL_BIAS.get(wo_no, 0.0)
        prev, n, m = 0.0, 0, date(start.year, start.month, 1)
        while (m_end := _next_month(m)) <= DATA_DATE:
            prog = _group_progress(tasks, datetime.combine(m_end, datetime.min.time()))
            billed_prog = min(1.0, max(0.0, prog + (bias if prog > 0.15 else 0.0)))
            gross = round(max(0.0, billed_prog - prev) * value, 0)
            if gross > 0:
                n += 1
                bno = f"{wo_no}-RA{n:02d}"
                bdate = m_end - timedelta(days=1)
                rec, rtn = round(gross * adv, 0), round(gross * ret, 0)
                bills.append((bno, wo_no, bdate.isoformat(), gross, rtn, rec, gross - rec - rtn, "Y", _ts(bdate)))
                if wo_no == "WO-STR-T1" and n == 5:                     # planted: duplicate entered in error
                    bills.append((bno + "-DUP", wo_no, bdate.isoformat(), gross, rtn, rec, gross - rec - rtn, "N",
                                  f"{(bdate + timedelta(days=2)).isoformat()}T11:00:00"))
                pdate = bdate + timedelta(days=credit)
                if pdate < DATA_DATE:
                    pays.append((f"PAY-{bno}", wo_no, bno, pdate.isoformat(), gross - rec - rtn, "bill", _ts(pdate)))
                prev = billed_prog
            m = m_end
    db.executemany("INSERT INTO mis_work_order VALUES (?,?,?,?,?,?,?,?,?,?,?)", wo_rows)
    db.executemany("INSERT INTO mis_bill VALUES (?,?,?,?,?,?,?,?,?)", bills)
    db.executemany("INSERT INTO mis_payment VALUES (?,?,?,?,?,?,?)", pays)

    plans = plans_for()
    db.executemany("INSERT INTO mis_payment_plan VALUES (?,?,?,?,?,?)",
                   [(code, i + 1, ms, pct, due_on, _ts(date(2025, 2, 1))) for code, rows in plans.items()
                    for i, (ms, pct, due_on) in enumerate(rows)])
    bookings = []
    units = [(tw, fl, u) for tw in TOWERS for fl in range(1, 17) for u in range(1, 9)]
    rng.shuffle(units)
    d, i = LAUNCH, 0
    while d < DATA_DATE:
        for _ in range(int(rng.poisson(9))):
            if i >= len(units):
                break
            tw, fl, u = units[i]
            value = round((1.45 + 0.02 * fl) * CR * float(rng.uniform(0.97, 1.03)), -4)
            bdate = min(d + timedelta(days=int(rng.integers(0, 27))), DATA_DATE - timedelta(days=1))
            plan = "OTP" if rng.random() < 0.1 else "CLP"
            bookings.append((f"BK{i + 1:04d}", "PQ", tw, f"{tw}-{fl:02d}{u:02d}", bdate.isoformat(), value, plan,
                             f"Buyer {i + 1:04d} (SYNTHETIC)", f"90000{i + 1:05d}", _ts(bdate)))
            i += 1
        d = _next_month(d)
    db.executemany("INSERT INTO mis_booking VALUES (?,?,?,?,?,?,?,?,?,?)", bookings)

    stage_task = {t.fields["Text3"]: t for t in status if "Text3" in t.fields}
    colls, missed = [], 0
    for bid, _, tw, _, bdate_s, value, plan, *_ in bookings:
        bdate = date.fromisoformat(bdate_s)
        for ms_name, pct, due_on in plans[f"{plan}-{tw}"]:
            if due_on == "booking":
                due = bdate
            elif due_on == "agreement":
                due = bdate + timedelta(days=30)
            else:
                t = stage_task[due_on.split(":", 1)[1]]
                if t.pct_complete < 1.0:
                    continue                                                # stage not reached: no demand yet
                due = max(t.finish.date(), bdate)
            if due >= DATA_DATE:
                continue
            if (tw, ms_name) == MISSED_DEMANDS[:2] and missed < MISSED_DEMANDS[2]:
                missed += 1                                                 # planted: demand never raised
                continue
            recd = due + timedelta(days=int(rng.gamma(2.0, 22.0)))
            got = recd < DATA_DATE and rng.random() > 0.04
            colls.append((bid, ms_name, due.isoformat(), value * pct, recd.isoformat() if got else None,
                          value * pct if got else 0.0, _ts(recd if got else due)))
    db.executemany("INSERT INTO mis_collection VALUES (?,?,?,?,?,?,?)", colls)

    cash: dict[str, float] = defaultdict(float)
    for p in pays:
        cash[p[3][:7]] -= p[4]
    for c in colls:
        if c[4]:
            cash[c[4][:7]] += c[5]
    funds, bal = [], 0.0
    m = date.fromisoformat(min(cash) + "-01")
    while m < DATA_DATE:                                                    # promoter tops up to keep ₹5 Cr in hand
        bal += cash.get(m.isoformat()[:7], 0.0)
        if bal < 5 * CR:
            amt = math.ceil((5 * CR - bal) / (5 * CR)) * 5 * CR
            funds.append((f"FI-{m.isoformat()[:7]}", m.isoformat(), "Promoter funds (SYNTHETIC)", amt, _ts(m)))
            bal += amt
        m = _next_month(m)
    db.executemany("INSERT INTO mis_fund_input VALUES (?,?,?,?,?)", funds)
    db.commit()
    db.close()
    return {"db": db_path, "dir": out, "keys": keys, "bookings": len(bookings), "work_orders": len(wo_rows),
            "bills": len(bills), "payments": len(pays), "collections": len(colls), "fund_inputs": len(funds),
            "missed_demands": missed}


def add_next_month(db_path: str | Path) -> dict:
    """November 2026 in the MIS: new RA bills and payments, receipts, bookings, a V3 budget, a deleted duplicate."""
    db = sqlite3.connect(str(db_path))
    ts, month_end = "2026-11-30T18:00:00", date(2026, 11, 30)
    n_bills = 0
    for wo_no, value, adv, ret, billed in db.execute(
            "SELECT w.wo_no, w.wo_value, w.advance_pct, w.retention_pct, COALESCE(SUM(b.gross), 0) FROM mis_work_order w "
            "LEFT JOIN mis_bill b ON b.wo_no = w.wo_no AND b.certified = 'Y' GROUP BY w.wo_no").fetchall():
        gross = round(min(value * 0.03, value - billed), 0)
        if gross < 1e5:
            continue
        rec, rtn = round(gross * adv), round(gross * ret)
        db.execute("INSERT INTO mis_bill VALUES (?,?,?,?,?,?,?,?,?)",
                   (f"{wo_no}-RA-2611", wo_no, month_end.isoformat(), gross, rtn, rec, gross - rec - rtn, "Y", ts))
        n_bills += 1
    n_pay = 0
    for bno, wo_no, net, bdate, credit in db.execute(
            "SELECT b.bill_no, b.wo_no, b.net, b.bill_date, w.credit_days FROM mis_bill b JOIN mis_work_order w ON w.wo_no = b.wo_no "
            "LEFT JOIN mis_payment p ON p.bill_no = b.bill_no WHERE p.pay_id IS NULL AND b.certified = 'Y'").fetchall():
        due = date.fromisoformat(bdate) + timedelta(days=credit)
        if due <= month_end:
            db.execute("INSERT INTO mis_payment VALUES (?,?,?,?,?,?,?)",
                       (f"PAY-{bno}", wo_no, bno, max(due, DATA_DATE).isoformat(), net, "bill", ts))
            n_pay += 1
    received = db.execute("UPDATE mis_collection SET received_date = '2026-11-15', amount_received = amount_due, updated_at = ? "
                          "WHERE rowid IN (SELECT rowid FROM mis_collection WHERE received_date IS NULL ORDER BY due_date LIMIT 20)",
                          (ts,)).rowcount
    sold = {u for (u,) in db.execute("SELECT unit_no FROM mis_booking")}
    free = [(fl, f"T3-{fl:02d}{u:02d}") for fl in range(1, 17) for u in range(1, 9) if f"T3-{fl:02d}{u:02d}" not in sold][:11]
    n0 = db.execute("SELECT count(*) FROM mis_booking").fetchone()[0]
    for j, (fl, unit) in enumerate(free):
        db.execute("INSERT INTO mis_booking VALUES (?,?,?,?,?,?,?,?,?,?)",
                   (f"BK{n0 + j + 1:04d}", "PQ", "T3", unit, "2026-11-18", round((1.45 + 0.02 * fl) * CR, -4), "CLP",
                    f"Buyer {n0 + j + 1:04d} (SYNTHETIC)", f"90000{n0 + j + 1:05d}", ts))
    db.execute("INSERT INTO mis_budget SELECT proj_code, 'V3', head_code, location, amount * 1.04, '2026-11-20', ? "
               "FROM mis_budget WHERE version = 'V2' AND head_code = 'FIN' AND location = 'T2'", (ts,))
    deleted = db.execute("DELETE FROM mis_bill WHERE bill_no LIKE '%-DUP'").rowcount
    db.commit()
    db.close()
    return {"bills": n_bills, "payments": n_pay, "receipts_updated": received, "bookings": len(free), "budget_v3": 1,
            "bills_deleted": deleted}
