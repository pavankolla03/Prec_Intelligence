"""Synthetic, CCS-shaped demo database for the MVP. EVERYTHING HERE IS SYNTHETIC: no client data.

Tables mirror the shape of the firm's internal CCS system:
  - main tables: projects, budget_items, vendors, work_orders, ra_bills, grns, grn_items, schedule_task_versions,
    sales_units;
  - each with updated_at and deleted_at (soft deletes).
Engine-side tables (prefix pi_) hold what D18 §6 says must be added:
  - pi_unit_attributes        flat attributes tagged from floor plans (facing, corner, bedroom width, ventilation, view)
  - pi_cases                  episodes from past projects: situation, action, outcome, takeaway
  - pi_decision_log           monthly decisions and outcomes (the playbook seed)
  - pi_driver_index           monthly external indices (Brent, steel raw materials, cement demand)
  - pi_material_plan          remaining material quantities by month for the live project, with the fixed-rate share
  - pi_head_outcomes          final cost vs budget by head for completed projects (overrun memory)
  - pi_activity_history       planned vs actual durations by activity type for completed projects (delivery memory)
Projects P01–P14 are complete. P15 is live, with data date 2026-11-01.
Planted effects (so engines can be checked against the truth):
  - head overrun means (HEAD_OVERRUN);
  - activity slip ratios (SLIP);
  - the v0.3 sales and driver effects (pi_engine.intel_synth);
  - WO-MEP-T2 issued 8% above budget;
  - FIN-T2 and STR-T3 billed ahead of progress.
"""
from __future__ import annotations

import json
import math
import sqlite3
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from pi_engine import intel_synth as S
from pi_engine.cpm import Activity, cpm

DATA_DATE = date(2026, 11, 1)
P15_START = date(2025, 1, 1)
P15_LAUNCH = date(2025, 9, 1)                 # 14 months on sale at the data date
CR = 1e7
HEADS = {"FND": 10, "STR": 42, "MAS": 13, "MEP": 18, "FIN": 32, "LIFT": 10}    # ₹ Cr per tower
SITE = {"EXT": 25, "PRE": 20}
HEAD_OVERRUN = {"FND": 0.01, "STR": 0.03, "MAS": 0.05, "MEP": 0.08, "FIN": 0.12, "LIFT": 0.02, "EXT": 0.15, "PRE": 0.06}
SLIP = {"FND": 1.05, "S1": 1.08, "S2": 1.08, "S3": 1.10, "MAS": 1.15, "MEP": 1.10, "LIFT": 1.05, "FIN": 1.25}
TEMPLATE = [  # key, name, head, duration (days), predecessors [(key, FS lag)]
    ("FND", "Excavation & foundation", "FND", 90, []), ("S1", "Slabs 1-5", "STR", 100, [("FND", 0)]),
    ("S2", "Slabs 6-10", "STR", 100, [("S1", 0)]), ("S3", "Slabs 11-16 & terrace", "STR", 120, [("S2", 0)]),
    ("MAS", "Masonry & plaster", "MAS", 210, [("S1", 30)]), ("MEP", "MEP rough-in and fixtures", "MEP", 300, [("S1", 60)]),
    ("LIFT", "Lifts", "LIFT", 120, [("S3", 60)]), ("FIN", "Finishes", "FIN", 240, [("MAS", -60)])]
TOWER_START = {"T1": 0, "T2": 30, "T3": 420}
VENDORS = [("V01", "Civil contractor A", "civil", 3.8), ("V02", "Masonry contractor B", "masonry", 3.2),
           ("V03", "MEP contractor C", "mep", 3.5), ("V04", "Finishes contractor D", "finishes", 2.9),
           ("V05", "Lift vendor E", "lifts", 4.2), ("V06", "Landscape contractor F", "external", 3.6),
           ("V07", "Steel supplier G", "steel", 3.9), ("V08", "Cement supplier H", "cement", 4.0)]
HEAD_VENDOR = {"FND": "V01", "STR": "V01", "MAS": "V02", "MEP": "V03", "FIN": "V04", "LIFT": "V05", "EXT": "V06", "PRE": "V01"}

SCHEMA = """
CREATE TABLE projects (id TEXT PRIMARY KEY, name TEXT, type TEXT, location TEXT, start_date TEXT, end_date TEXT,
  budget REAL, status TEXT, data_date TEXT, target_handover TEXT, launch_date TEXT, sales_obs_months INTEGER,
  updated_at TEXT, deleted_at TEXT);
CREATE TABLE budget_items (id TEXT PRIMARY KEY, project_id TEXT, head_id TEXT, location TEXT, name TEXT, budget REAL,
  version TEXT, updated_at TEXT, deleted_at TEXT);
CREATE TABLE vendors (id TEXT PRIMARY KEY, name TEXT, trade TEXT, rating REAL, updated_at TEXT, deleted_at TEXT);
CREATE TABLE work_orders (id TEXT PRIMARY KEY, project_id TEXT, cat_head_id TEXT, location TEXT, vendor_id TEXT,
  total_amt REAL, date TEXT, wo_type TEXT, updated_at TEXT, deleted_at TEXT);
CREATE TABLE ra_bills (id TEXT PRIMARY KEY, project_id TEXT, woitem_id TEXT, cat_head_id TEXT, date TEXT, basic REAL,
  total REAL, ret_amt REAL, status TEXT, updated_at TEXT, deleted_at TEXT);
CREATE TABLE grns (id TEXT PRIMARY KEY, project_id TEXT, vendor_id TEXT, date TEXT, month TEXT, updated_at TEXT,
  deleted_at TEXT);
CREATE TABLE grn_items (id TEXT PRIMARY KEY, grn_id TEXT, project_id TEXT, name TEXT, qty REAL, rate REAL, uom TEXT,
  amount REAL, updated_at TEXT, deleted_at TEXT);
CREATE TABLE schedule_task_versions (id TEXT PRIMARY KEY, project_id TEXT, schedule_task_id TEXT, name TEXT,
  cat_head_id TEXT, tower TEXT, start_date TEXT, end_date TEXT, duration REAL, opt_duration REAL, pes_duration REAL,
  actual_pct REAL, predecessors TEXT, version TEXT, updated_at TEXT, deleted_at TEXT);
CREATE TABLE sales_units (id TEXT PRIMARY KEY, project_id TEXT, tower TEXT, floor INTEGER, unit_no TEXT, type TEXT,
  area_sft REAL, price REAL, price_per_sft REAL, booking_date TEXT, status TEXT, is_sold INTEGER, updated_at TEXT,
  deleted_at TEXT);
CREATE TABLE pi_unit_attributes (unit_id TEXT PRIMARY KEY, facing TEXT, corner INTEGER, bedroom_width_ft REAL,
  cross_vent INTEGER, view TEXT);
CREATE TABLE pi_cases (id TEXT PRIMARY KEY, project_id TEXT, month TEXT, kind TEXT, action TEXT, outcome REAL,
  outcome_unit TEXT, takeaway TEXT, features_json TEXT);
CREATE TABLE pi_decision_log (id TEXT PRIMARY KEY, project_id TEXT, month TEXT, kind TEXT, decision TEXT, owner TEXT,
  outcome_text TEXT);
CREATE TABLE pi_driver_index (month TEXT PRIMARY KEY, brent REAL, steel_raw REAL, cement_dem REAL);
CREATE TABLE pi_material_plan (project_id TEXT, month TEXT, material TEXT, qty REAL, fixed_share REAL,
  current_rate REAL, uom TEXT);
CREATE TABLE pi_head_outcomes (project_id TEXT, head_id TEXT, budget REAL, final_cost REAL);
CREATE TABLE pi_activity_history (project_id TEXT, activity_type TEXT, tower TEXT, planned_days REAL,
  actual_days REAL, monsoon_overlap INTEGER);
"""


def _add_months(d: date, n: int) -> date:
    y, m = divmod(d.year * 12 + d.month - 1 + n, 12)
    return date(y, m + 1, 1)


def _ts(d: date) -> str:
    return f"{d.isoformat()}T18:00:00"


def _p15_schedule(slow_t2: float = 1.15) -> list[dict]:
    acts = {}
    for tw, off in TOWER_START.items():
        for key, name, head, dur, preds in TEMPLATE:
            d = round(dur * (slow_t2 if tw == "T2" else 1.0))
            acts[f"{tw}-{key}"] = Activity(f"{tw}-{key}", f"{tw} · {name}", d, [(f"{tw}-{p}", lag) for p, lag in preds])
    res = cpm(acts, start_floor={f"{tw}-FND": float(o) for tw, o in TOWER_START.items()})
    day = (DATA_DATE - P15_START).days
    out = []
    for k, a in acts.items():
        es, ef = res.es[k], res.ef[k]
        pct = 1.0 if ef <= day else (0.0 if es >= day else (day - es) / max(ef - es, 1))
        tw, key = k.split("-", 1)
        head = next(t[2] for t in TEMPLATE if t[0] == key)
        out.append({"task_id": k, "name": a.name, "head": head, "tower": tw, "es": es, "ef": ef, "duration": a.duration,
                    "opt": round(a.duration * 0.85), "pes": round(a.duration * 1.4), "pct": round(pct, 4),
                    "preds": [p for p, _ in a.preds], "lags": {p: lag for p, lag in a.preds}})
    return out


def build_demo_db(path: str | Path, seed: int = 7) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists():
        path.unlink()
    rng = np.random.default_rng(seed)
    db = sqlite3.connect(path)
    db.executescript(SCHEMA)
    db.executemany("INSERT INTO vendors VALUES (?,?,?,?,?,NULL)", [(v, n, t, r, _ts(date(2024, 1, 1))) for v, n, t, r in VENDORS])

    # ---- projects: P01–P14 completed, P15 live
    for p in range(1, 16):
        pid = f"P{p:02d}"
        if p < 15:
            start = date(2015 + (p - 1) // 2, 1 + 6 * ((p - 1) % 2), 1)
            end = _add_months(start, 34 + int(rng.integers(0, 8)))
            db.execute("INSERT INTO projects VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
                       (pid, f"Project {pid} (SYNTHETIC)", "residential", "Hyderabad", start.isoformat(), end.isoformat(),
                        0.0, "completed", end.isoformat(), end.isoformat(), _add_months(start, 2).isoformat(), 40, _ts(end)))
        else:
            db.execute("INSERT INTO projects VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
                       (pid, "Project P15 (SYNTHETIC, live)", "residential", "Hyderabad", P15_START.isoformat(), None, 0.0,
                        "live", DATA_DATE.isoformat(), "2027-12-31", P15_LAUNCH.isoformat(), 14, _ts(DATA_DATE)))

    # ---- completed projects: final cost by head (planted overrun means) and activity slips
    for p in range(1, 15):
        pid = f"P{p:02d}"
        size = float(rng.uniform(0.6, 1.4))
        total = 0.0
        for h, mean in HEAD_OVERRUN.items():
            b = (HEADS.get(h, 0) * 3 + SITE.get(h, 0)) * CR * size
            fc = b * (1 + float(rng.normal(mean, 0.04)))
            total += b
            db.execute("INSERT INTO pi_head_outcomes VALUES (?,?,?,?)", (pid, h, round(b), round(fc)))
        db.execute("UPDATE projects SET budget = ? WHERE id = ?", (round(total), pid))
        for tw in ("T1", "T2", "T3"):
            for key, _, _, dur, _ in TEMPLATE:
                monsoon = int(rng.random() < 0.4)
                ratio = SLIP[key] * (1 + (0.06 if monsoon and key in ("FND", "S1", "S2", "S3") else 0.0)) \
                    * float(np.exp(rng.normal(0, 0.06)))
                db.execute("INSERT INTO pi_activity_history VALUES (?,?,?,?,?,?)",
                           (pid, key, tw, dur, round(dur * ratio, 1), monsoon))

    # ---- P15: budget, schedule, work orders, bills
    total = 0.0
    for tw in ("T1", "T2", "T3"):
        for h, cr in HEADS.items():
            f = {"FIN": 1.06, "STR": 1.03}.get(h, 1.0)
            db.execute("INSERT INTO budget_items VALUES (?,?,?,?,?,?,?,?,NULL)",
                       (f"BI-P15-{h}-{tw}", "P15", h, tw, f"{h} {tw}", cr * CR * f, "V2", _ts(date(2026, 1, 15))))
            total += cr * CR * f
    for h, cr in SITE.items():
        db.execute("INSERT INTO budget_items VALUES (?,?,?,?,?,?,?,?,NULL)",
                   (f"BI-P15-{h}-SITE", "P15", h, "SITE", f"{h} site", cr * CR, "V2", _ts(date(2026, 1, 15))))
        total += cr * CR
    db.execute("UPDATE projects SET budget = ? WHERE id = 'P15'", (round(total),))
    sched = _p15_schedule()
    for t in sched:
        s = P15_START + timedelta(days=t["es"])
        e = P15_START + timedelta(days=t["ef"])
        db.execute("INSERT INTO schedule_task_versions VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
                   (f"STV-P15-{t['task_id']}", "P15", t["task_id"], t["name"], t["head"], t["tower"], s.isoformat(),
                    e.isoformat(), t["duration"], t["opt"], t["pes"], t["pct"],
                    json.dumps([{"task": p, "lag": t["lags"][p]} for p in t["preds"]]), "status-2026-11", _ts(DATA_DATE)))
    prog = {}
    for t in sched:
        k = (t["head"], t["tower"])
        n, d = prog.get(k, (0.0, 0.0))
        prog[k] = (n + t["pct"] * t["duration"], d + t["duration"])
    bias = {("FIN", "T2"): 0.10, ("STR", "T3"): 0.08}
    for (h, tw), (n, d) in sorted(prog.items()):
        pct = n / d
        if pct <= 0:
            continue
        budget = HEADS[h] * CR * {"FIN": 1.06, "STR": 1.03}.get(h, 1.0)
        value = round(budget * (1.08 if (h, tw) == ("MEP", "T2") else float(rng.uniform(0.95, 1.02))), -4)
        wid = f"WO-P15-{h}-{tw}"
        db.execute("INSERT INTO work_orders VALUES (?,?,?,?,?,?,?,?,?,NULL)",
                   (wid, "P15", h, tw, HEAD_VENDOR[h], value, "2025-01-10", "labour+material", _ts(date(2025, 1, 10))))
        billed = min(1.0, pct + (bias.get((h, tw), 0.0) if pct > 0.15 else 0.0)) * value
        n_bills = max(1, int(pct * 12))
        for i in range(n_bills):
            amt = billed / n_bills
            bd = _add_months(P15_START, 2 + i * 21 // max(n_bills, 1))
            db.execute("INSERT INTO ra_bills VALUES (?,?,?,?,?,?,?,?,?,?,NULL)",
                       (f"RA-{wid}-{i + 1:02d}", "P15", wid, h, bd.isoformat(), round(amt), round(amt * 1.18),
                        round(amt * 0.05), "certified", _ts(bd)))
    db.execute("INSERT INTO work_orders VALUES (?,?,?,?,?,?,?,?,?,NULL)",
               ("WO-P15-PRE-SITE", "P15", "PRE", "SITE", "V01", 20 * CR, "2024-12-20", "overheads", _ts(date(2024, 12, 20))))
    pre_pct = (DATA_DATE - P15_START).days / (max(t["ef"] for t in sched))
    db.execute("INSERT INTO ra_bills VALUES (?,?,?,?,?,?,?,?,?,?,NULL)",
               ("RA-WO-P15-PRE-SITE-01", "P15", "WO-P15-PRE-SITE", "PRE", "2026-10-31", round(20 * CR * pre_pct),
                round(20 * CR * pre_pct), 0, "certified", _ts(DATA_DATE)))

    # ---- external drivers and purchase history (GRNs)
    drv = S.drivers()
    rates = S.purchase_rates(drv)
    for i, m in enumerate(drv["months"]):
        db.execute("INSERT INTO pi_driver_index VALUES (?,?,?,?)",
                   (m, float(drv["brent"][i]), float(drv["steel_raw"][i]), float(drv["cement_dem"][i])))
    uom = {"steel": "MT", "cement": "bag", "bitumen": "MT", "diesel": "litre"}
    for i, m in enumerate(drv["months"]):
        d = date.fromisoformat(m + "-15")
        proj = "P15" if m >= "2025-01" else f"P{1 + (i // 10) % 14:02d}"
        gid = f"GRN-{m}"
        db.execute("INSERT INTO grns VALUES (?,?,?,?,?,?,NULL)", (gid, proj, "V07", d.isoformat(), m, _ts(d)))
        for mat in rates:
            q = float(rng.uniform(50, 150)) * {"steel": 1, "cement": 80, "bitumen": 0.3, "diesel": 120}[mat]
            r = float(rates[mat][i]) * (1 + float(rng.normal(0, 0.004)))
            db.execute("INSERT INTO grn_items VALUES (?,?,?,?,?,?,?,?,?,NULL)",
                       (f"{gid}-{mat}", gid, proj, mat, round(q, 2), round(r, 2), uom[mat], round(q * r, 2), _ts(d)))
    months = S.month_list("2026-12", "2028-06")
    exp = S.live_exposure(months)
    for mat in exp["qty"]:
        for j, m in enumerate(months):
            if exp["qty"][mat][j] > 0:
                db.execute("INSERT INTO pi_material_plan VALUES (?,?,?,?,?,?,?)",
                           ("P15", m, mat, float(exp["qty"][mat][j]), float(exp["fixed"][mat][j]), float(rates[mat][-1]), uom[mat]))

    # ---- units and their attributes
    for u in S.units():
        pid = u["project"]
        launch = P15_LAUNCH if pid == "P15" else _add_months(date(2015 + (int(pid[1:]) - 1) // 2, 1 + 6 * ((int(pid[1:]) - 1) % 2), 1), 2)
        typ3 = u["typology"] == "3BHK"
        area = (1550.0 if typ3 else 1150.0) + float(rng.normal(0, 30))
        pps = 6500.0 * math.exp(u["x"]["rel_price"])
        uid = f"{pid}-{u['unit']}"
        sold = u["sold_month"]
        bdate = (_add_months(launch, sold) + timedelta(days=int(rng.integers(0, 27)))) if sold is not None else None
        db.execute("INSERT INTO sales_units VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,NULL)",
                   (uid, pid, u["tower"], u["floor"], u["unit"], u["typology"], round(area, 1), round(area * pps),
                    round(pps, 2), bdate.isoformat() if bdate else None, "sold" if sold is not None else "available",
                    int(sold is not None), _ts(bdate or DATA_DATE)))
        x = u["x"]
        view = "park" if x["view_park"] else ("road" if x["view_road"] else "inner")
        db.execute("INSERT INTO pi_unit_attributes VALUES (?,?,?,?,?,?)",
                   (uid, u["facing"], int(x["corner"]), round(11.0 + x["bedroom_width"], 2), int(x["cross_vent"]), view))

    # ---- cases and the decision log
    for i, c in enumerate(S.case_base()):
        cid = f"CASE-{i + 1:03d}"
        db.execute("INSERT INTO pi_cases VALUES (?,?,?,?,?,?,?,?,?)",
                   (cid, c["project"], c["month"], c["kind"], c["action"], c["outcome"], c["unit"], c["takeaway"],
                    json.dumps(c["features"])))
        db.execute("INSERT INTO pi_decision_log VALUES (?,?,?,?,?,?,?)",
                   (f"DEC-{i + 1:03d}", c["project"], c["month"], c["kind"],
                    f"{c['action']} ({c['kind'].replace('-', ' ')})", "project manager",
                    f"Outcome after 6 months: {c['outcome']:+.2f} {c['unit']}. Lesson: {c['takeaway']}"))
    db.commit()
    db.close()
    return path


if __name__ == "__main__":                                      # python -m pi_mvp.data.ccs_demo
    from pi_mvp.config import Settings
    s = Settings.from_env()
    print(build_demo_db(s.db_url.replace("sqlite:///", "")))
