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

v4 adds 15 projects × 3 towers = 45 towers of factor data (build_v4, own random streams from seed + 1000, so every
v3 table, column and value stays exactly as it was):
  - pi_macro_monthly          monthly macro and market series, 2015-01 … 2026-11
  - pi_project_profile        location, product, contract and sales-policy attributes per project
  - pi_tower_profile          tower attributes, prices, dates and slip
  - pi_sales_monthly          leads, visits, bookings, discount and marketing per tower-month on sale
  - new columns on pi_unit_attributes, pi_head_outcomes and pi_activity_history.
Every planted v4 effect is listed in synthetic_truth.TRUTH.
"""
from __future__ import annotations

import json
import math
import sqlite3
import zlib
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from pi_engine import intel_synth as S
from pi_engine.cpm import Activity, cpm
from pi_mvp.data import synthetic_truth as T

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
    build_v4(db, seed)
    db.commit()
    db.close()
    return path


# ================================================================================================ v4: 45 towers
V4_SEED_OFFSET = 1000                     # v4 draws use their own streams, so no v3 draw ever moves
LAST_SALES_MONTH = "2026-10"              # the last full month before the data date
FLOORS, UNITS_PER_FLOOR = 16, 8           # as in sales_units
TOWERS = ("T1", "T2", "T3")
CONTRACT_TYPES = ("item_rate", "lump_sum", "labour_only_free_issue")
# micro-market: (it_hub_km, metro_km, orr_km, social_infra_score, P(flood history), share of city launches nearby)
MICRO_MARKETS = {"West IT corridor": (3.5, 1.2, 4.5, 8.5, 0.20, 0.050),
                 "Kokapet-Narsingi": (7.0, 5.0, 1.2, 7.5, 0.15, 0.060),
                 "Tellapur": (12.0, 9.0, 2.0, 6.5, 0.20, 0.045),
                 "North Kompally": (24.0, 6.0, 3.5, 5.5, 0.35, 0.030),
                 "East Uppal": (20.0, 1.5, 7.5, 6.5, 0.40, 0.030),
                 "South Shamshabad": (28.0, 9.5, 2.5, 4.5, 0.25, 0.025)}
PROJECT_MARKET = ("West IT corridor", "East Uppal", "North Kompally", "West IT corridor", "Tellapur",
                  "Kokapet-Narsingi", "South Shamshabad", "East Uppal", "Kokapet-Narsingi", "Tellapur",
                  "West IT corridor", "North Kompally", "Kokapet-Narsingi", "South Shamshabad", "Tellapur")
# Macro paths (synthetic, shaped like each series' history; not real figures). Repo rate: the rate in force from
# each month on.
REPO_STEPS = [("2015-01", 7.75), ("2015-03", 7.50), ("2015-06", 7.25), ("2015-09", 6.75), ("2016-04", 6.50),
              ("2016-10", 6.25), ("2017-08", 6.00), ("2018-06", 6.25), ("2018-08", 6.50), ("2019-02", 6.25),
              ("2019-04", 6.00), ("2019-06", 5.75), ("2019-08", 5.40), ("2019-10", 5.15), ("2020-03", 4.40),
              ("2020-05", 4.00), ("2022-05", 4.40), ("2022-06", 4.90), ("2022-08", 5.40), ("2022-09", 5.90),
              ("2022-12", 6.25), ("2023-02", 6.50), ("2025-02", 6.25), ("2025-04", 6.00), ("2025-06", 5.50),
              ("2025-12", 5.25), ("2026-10", 5.50)]
HOME_LOAN_SPREAD = [("2015-01", 2.15), ("2019-09", 2.75), ("2023-06", 2.55), ("2026-11", 2.65)]   # over repo, pp
CPI_INFLATION = {2015: 4.9, 2016: 4.5, 2017: 3.6, 2018: 3.4, 2019: 4.8, 2020: 6.2, 2021: 5.5, 2022: 6.7,
                 2023: 5.4, 2024: 4.9, 2025: 2.2, 2026: 4.8}                                  # % a year
WAGE_RAISE = {2016: 8, 2017: 7, 2018: 7, 2019: 7, 2020: 3, 2021: 12, 2022: 10, 2023: 9, 2024: 8, 2025: 8,
              2026: 9}                                                                       # % each April
COVID_WAGE_PREMIUM = {"2020-05": 0.08, "2020-06": 0.06, "2020-07": 0.04, "2020-08": 0.02}  # migrant exodus (log)
INR_ANCHORS = [("2015-01", 62.2), ("2015-09", 66.0), ("2016-02", 68.2), ("2017-06", 64.4), ("2018-01", 63.6),
               ("2018-10", 73.6), ("2019-06", 69.5), ("2020-04", 76.2), ("2021-03", 72.8), ("2021-12", 75.4),
               ("2022-10", 82.3), ("2023-06", 82.2), ("2024-06", 83.5), ("2025-01", 86.3), ("2025-06", 85.8),
               ("2025-12", 89.5), ("2026-02", 90.5), ("2026-05", 96.6), ("2026-11", 95.8)]
IT_HIRING = [("2015-01", 100), ("2016-06", 105), ("2017-06", 98), ("2018-06", 112), ("2019-06", 120),
             ("2020-02", 118), ("2020-05", 70), ("2020-12", 105), ("2021-09", 175), ("2022-03", 185),
             ("2022-12", 135), ("2023-06", 115), ("2024-06", 125), ("2025-06", 135), ("2026-03", 128),
             ("2026-11", 122)]
INVENTORY = [("2015-01", 20), ("2016-06", 18), ("2018-06", 11), ("2019-12", 12), ("2020-06", 22), ("2021-06", 18),
             ("2022-06", 16), ("2023-06", 20), ("2024-06", 23), ("2025-06", 26), ("2026-03", 26), ("2026-11", 28)]
HYDRAA = [("2015-01", 0.1), ("2024-06", 0.1), ("2024-07", 1.0), ("2024-08", 2.6), ("2024-09", 3.0),
          ("2024-10", 2.6), ("2024-11", 2.1), ("2024-12", 1.8), ("2025-03", 1.5), ("2025-06", 1.2),
          ("2025-08", 0.6), ("2025-12", 0.4), ("2026-11", 0.3)]           # news index: spike Jul 2024 – Jun 2025
CITY_LAUNCHES = [("2015-01", 28), ("2017-06", 30), ("2019-06", 38), ("2020-03", 30), ("2020-04", 6),
                 ("2020-06", 12), ("2020-12", 30), ("2021-12", 45), ("2023-06", 50), ("2024-12", 42),
                 ("2025-12", 45), ("2026-11", 60)]                         # project launches per month, city
FESTIVAL_MONTHS = (1, 3, 4, 9, 10, 11)    # Sankranti; Ugadi; Dussehra and Diwali
ELECTION_MONTHS = ("2018-10", "2018-11", "2018-12", "2019-03", "2019-04", "2019-05", "2023-10", "2023-11",
                   "2023-12", "2024-03", "2024-04", "2024-05")             # state and national poll campaigns
RAIN_NORMAL_MM = (9, 6, 13, 23, 30, 107, 165, 147, 164, 105, 24, 7)
RAIN_YEAR = {2015: 0.85, 2016: 1.15, 2018: 0.8, 2019: 1.05, 2020: 1.4, 2021: 1.25, 2022: 1.3, 2023: 0.95,
             2024: 1.3, 2025: 1.1, 2026: 0.9}
RAIN_EXTREME = {"2020-10": 2.2}           # a city flood month
HEAT_NORMAL = {4: 2.0, 5: 6.0, 6: 1.5}    # mean heatwave days
HEAT_YEAR = {2015: 1.3, 2016: 1.4, 2019: 1.3, 2024: 1.6}
# Head priors: contract-type shares (item rate, lump sum, labour-only free issue), P(escalation clause), mean
# wastage %, mean design changes, mean procurement delay (days).
HEAD_PRIOR = {"FND": ((0.60, 0.10, 0.30), 0.3, 3.0, 1.5, 20), "STR": ((0.45, 0.10, 0.45), 0.5, 3.5, 3.0, 30),
              "MAS": ((0.40, 0.10, 0.50), 0.3, 6.0, 2.0, 20), "MEP": ((0.60, 0.30, 0.10), 0.4, 2.5, 4.0, 40),
              "FIN": ((0.50, 0.15, 0.35), 0.3, 7.0, 5.0, 35), "LIFT": ((0.20, 0.80, 0.00), 0.6, 1.0, 1.0, 60),
              "EXT": ((0.60, 0.40, 0.00), 0.2, 4.0, 3.0, 30), "PRE": ((0.70, 0.30, 0.00), 0.1, 1.5, 1.0, 15)}
ACTIVITY_DESIGN_CHANGES = {"FND": 0.8, "S1": 1.2, "S2": 1.2, "S3": 1.2, "MAS": 1.0, "MEP": 2.0, "LIFT": 0.5,
                           "FIN": 2.5}
APPROVAL_WAIT = {"FND": (2.0, 12.0), "MEP": (2.0, 6.0), "LIFT": (2.0, 8.0), "FIN": (1.5, 6.0)}  # gamma shape, scale
# P(aluminium formwork) on slab groups S1, S2, S3, for projects started before / from 2018. Kits are shared
# between towers, so a tower may use one on some slab groups and not others.
ALU_SHARE = {False: {"S1": 0.10, "S2": 0.15, "S3": 0.20}, True: {"S1": 0.45, "S2": 0.55, "S3": 0.60}}
VASTU_ENTRANCES, VASTU_PRIOR = ("E", "N", "W", "S"), (0.30, 0.25, 0.20, 0.25)
P15_TOWERS = {"T1": (0, 1, 7.5), "T2": (0, 0, 15.5), "T3": (1, 0, 9.0)}  # main road, park, labour shortfall %
VISIT_RATE, BOOK_RATE, CANCEL_RATE = 0.25, 0.10, 0.06                    # lead → visit → booking; cancellations
HEAD_CANDIDATES, ACTIVITY_CANDIDATES, UNIT_CANDIDATES = 1024, 1024, 48     # prior draws per row for resampling
_NET = {k: Activity(k, name, float(dur), list(preds)) for k, name, _, dur, preds in TEMPLATE}

V4_SCHEMA = """
CREATE TABLE pi_macro_monthly (month TEXT PRIMARY KEY, repo_rate REAL, home_loan_rate REAL, cpi_index REAL,
  wpi_steel REAL, wpi_cement REAL, sand_price REAL, aggregate_price REAL, labour_wage_index REAL, brent REAL,
  inr_usd REAL, it_hiring_index REAL, unsold_inventory_months REAL, festival_flag INTEGER, election_flag INTEGER,
  monsoon_rain_mm REAL, heatwave_days INTEGER, hydraa_news_index REAL, competitor_launches_hyd INTEGER);
CREATE TABLE pi_project_profile (project_id TEXT PRIMARY KEY, micro_market TEXT, it_hub_km REAL, metro_km REAL,
  orr_km REAL, social_infra_score REAL, flood_history INTEGER, launch_price_vs_market_pct REAL, brand_score REAL,
  amenities_score REAL, green_certified INTEGER, contract_type TEXT, formwork TEXT, approval_delay_months INTEGER,
  oc_delay_months INTEGER, rera_complaints INTEGER, channel_partner_share REAL, marketing_spend_per_unit_lakh REAL,
  subvention_offered INTEGER, typology_mix_2bhk_pct REAL);
CREATE TABLE pi_tower_profile (project_id TEXT, tower TEXT, floors INTEGER, units_per_floor INTEGER,
  lifts_per_core INTEGER, main_road_facing INTEGER, park_adjacent INTEGER, launch_month TEXT, list_price_sft REAL,
  achieved_price_sft REAL, construction_start TEXT, planned_finish TEXT, finish TEXT, slip_days INTEGER,
  design_changes INTEGER, labour_shortfall_pct REAL, monsoon_months_in_structure REAL,
  PRIMARY KEY (project_id, tower));
CREATE TABLE pi_sales_monthly (project_id TEXT, tower TEXT, month TEXT, leads INTEGER, site_visits INTEGER,
  bookings INTEGER, cancellations INTEGER, avg_discount_pct REAL, marketing_spend_lakh REAL, cp_bookings INTEGER,
  competitor_launches_nearby INTEGER, PRIMARY KEY (project_id, tower, month));
ALTER TABLE pi_unit_attributes ADD COLUMN vastu_entrance TEXT;
ALTER TABLE pi_unit_attributes ADD COLUMN kitchen_se INTEGER;
ALTER TABLE pi_unit_attributes ADD COLUMN master_sw INTEGER;
ALTER TABLE pi_unit_attributes ADD COLUMN balconies INTEGER;
ALTER TABLE pi_unit_attributes ADD COLUMN carpet_sft REAL;
ALTER TABLE pi_unit_attributes ADD COLUMN loading_pct REAL;
ALTER TABLE pi_head_outcomes ADD COLUMN contract_type TEXT;
ALTER TABLE pi_head_outcomes ADD COLUMN escalation_clause INTEGER;
ALTER TABLE pi_head_outcomes ADD COLUMN vendor_rating REAL;
ALTER TABLE pi_head_outcomes ADD COLUMN design_changes INTEGER;
ALTER TABLE pi_head_outcomes ADD COLUMN wastage_pct REAL;
ALTER TABLE pi_head_outcomes ADD COLUMN procurement_delay_days INTEGER;
ALTER TABLE pi_activity_history ADD COLUMN labour_shortfall_pct REAL;
ALTER TABLE pi_activity_history ADD COLUMN design_changes INTEGER;
ALTER TABLE pi_activity_history ADD COLUMN formwork TEXT;
ALTER TABLE pi_activity_history ADD COLUMN approval_wait_days INTEGER;
"""


def _stream(seed: int, name: str) -> np.random.Generator:
    """An independent random stream per v4 section (from seed + 1000), so one section never moves another's draws."""
    return np.random.default_rng([seed + V4_SEED_OFFSET, zlib.crc32(name.encode())])


def _anchored(months: list[str], anchors: list[tuple[str, float]], log: bool = False) -> np.ndarray:
    """A monthly path through (month, value) anchors, linear (or log-linear) in between."""
    pos = {m: i for i, m in enumerate(months)}
    values = np.array([v for _, v in anchors], dtype=float)
    path = np.interp(np.arange(len(months)), [pos[m] for m, _ in anchors], np.log(values) if log else values)
    return np.exp(path) if log else path


def _stepped(months: list[str], steps: list[tuple[str, float]]) -> np.ndarray:
    """The value in force each month on a step path [(first month, value), ...]."""
    return np.array([next(v for s, v in reversed(steps) if s <= m) for m in months])


def _native(v):
    """A numpy scalar as the plain Python value sqlite3 accepts."""
    return v.item() if isinstance(v, np.generic) else v


# ------------------------------------------------------------------------------------------------ macro
def _macro_monthly(seed: int) -> list[dict]:
    """Monthly macro and market series, 2015-01 … 2026-11. Brent is the v3 driver series; the WPI steel and cement
    indices follow the v3 purchase rates; every other series is a synthetic path shaped like its history."""
    rng = _stream(seed, "macro")
    drv = S.drivers()
    rates = S.purchase_rates(drv)
    months = drv["months"]
    n = len(months)
    year = np.array([int(m[:4]) for m in months])
    mon = np.array([int(m[5:]) for m in months])
    t = np.arange(n) / 12.0
    repo = _stepped(months, REPO_STEPS)
    home = np.concatenate([[repo[0]], repo[:-1]]) + _anchored(months, HOME_LOAN_SPREAD) + rng.normal(0, 0.03, n)
    food = np.select([np.isin(mon, (7, 8, 9, 10)), np.isin(mon, (1, 2, 3, 4))], [0.002, -0.002], 0.0)
    growth = np.log1p(np.array([CPI_INFLATION[y] for y in year]) / 100) / 12 + food + rng.normal(0, 0.0015, n)
    cpi = 100 * np.exp(np.cumsum(growth) - growth[0])
    raises = np.where(mon == 4, np.log1p(np.array([WAGE_RAISE.get(y, 0) for y in year]) / 100), 0.0)
    wage = 100 * np.exp(np.cumsum(raises) + np.array([COVID_WAGE_PREMIUM.get(m, 0.0) for m in months])
                        + 0.015 * np.isin(mon, (10, 11)) + rng.normal(0, 0.004, n))
    sand = 1150 * np.exp(0.055 * t) * np.where(np.isin(mon, (7, 8, 9)), 1.10, 1.0) * np.exp(rng.normal(0, 0.02, n))
    aggregate = 600 * np.exp(0.045 * t) * (drv["brent"] / drv["brent"][0]) ** 0.08 * np.exp(rng.normal(0, 0.015, n))
    wpi_steel = 100 * rates["steel"] / rates["steel"][0] * np.exp(rng.normal(0, 0.008, n))
    wpi_cement = 100 * rates["cement"] / rates["cement"][0] * np.exp(rng.normal(0, 0.008, n))
    inr = _anchored(months, INR_ANCHORS, log=True) * np.exp(rng.normal(0, 0.004, n))
    ar = np.zeros(n)
    for i in range(1, n):
        ar[i] = 0.5 * ar[i - 1] + rng.normal(0, 0.025)
    hiring = _anchored(months, IT_HIRING, log=True) * np.exp(ar)
    inventory = np.maximum(_anchored(months, INVENTORY) + rng.normal(0, 0.4, n), 6.0)
    rain = np.array([RAIN_NORMAL_MM[mo - 1] * RAIN_YEAR.get(y, 1.0) * RAIN_EXTREME.get(m, 1.0)
                     for m, y, mo in zip(months, year, mon)]) * rng.gamma(4.0, 0.25, n)
    heat = rng.poisson([HEAT_NORMAL.get(mo, 0.0) * HEAT_YEAR.get(y, 1.0) for y, mo in zip(year, mon)])
    hydraa = np.maximum(_anchored(months, HYDRAA) + rng.normal(0, 0.05, n), 0.0)
    launches = rng.poisson(_anchored(months, CITY_LAUNCHES))
    return [{"month": m, "repo_rate": float(repo[i]), "home_loan_rate": round(float(home[i]), 2),
             "cpi_index": round(float(cpi[i]), 2), "wpi_steel": round(float(wpi_steel[i]), 1),
             "wpi_cement": round(float(wpi_cement[i]), 1), "sand_price": round(float(sand[i])),
             "aggregate_price": round(float(aggregate[i])), "labour_wage_index": round(float(wage[i]), 1),
             "brent": float(drv["brent"][i]), "inr_usd": round(float(inr[i]), 2),
             "it_hiring_index": round(float(hiring[i]), 1), "unsold_inventory_months": round(float(inventory[i]), 1),
             "festival_flag": int(mon[i] in FESTIVAL_MONTHS), "election_flag": int(m in ELECTION_MONTHS),
             "monsoon_rain_mm": round(float(rain[i]), 1), "heatwave_days": int(heat[i]),
             "hydraa_news_index": round(float(hydraa[i]), 2), "competitor_launches_hyd": int(launches[i])}
            for i, m in enumerate(months)]


# ------------------------------------------------------------------------------------------------ head outcomes
def _head_candidates(rng: np.random.Generator, head: str, shape: tuple[int, int]) -> dict[str, np.ndarray]:
    """Prior draws of the new pi_head_outcomes columns for one head."""
    shares, p_escalation, wastage, changes, delay = HEAD_PRIOR[head]
    return {"contract_type": np.array(CONTRACT_TYPES)[rng.choice(3, size=shape, p=shares)],
            "escalation_clause": (rng.random(shape) < p_escalation).astype(int),
            "vendor_rating": np.clip(np.round(rng.normal(3.5, 0.6, shape), 1), 1.5, 5.0),
            "design_changes": rng.poisson(changes, shape),
            "wastage_pct": np.maximum(np.round(rng.normal(wastage, 0.4 * wastage + 0.5, shape), 1), 0.2),
            "procurement_delay_days": np.round(rng.gamma(1.2, delay / 1.2, shape)).astype(int)}


def _head_extras(db: sqlite3.Connection, seed: int) -> dict[tuple[str, str], dict]:
    """New pi_head_outcomes columns per completed (project, head), drawn given the stored v3 overrun, so that
    overrun = HEAD_OVERRUN[head] + the cost_overrun effects + noise."""
    rng = _stream(seed, "heads")
    rows = db.execute("SELECT project_id, head_id, budget, final_cost FROM pi_head_outcomes "
                      "ORDER BY project_id, head_id").fetchall()
    out = {}
    for head in HEAD_PRIOR:
        block = [r for r in rows if r[1] == head]
        cols = _head_candidates(rng, head, (len(block), HEAD_CANDIDATES))
        x = T.design("cost_overrun", cols)
        centre = {v: x[v].mean() for v in x} | {"vendor_rating": 3.5}
        shift = T.contribution("cost_overrun", x, centre)[..., None]
        noise = T.V3_COST_SD ** 2 - shift.var()
        if noise <= 0:
            raise ValueError(f"the v4 cost effects for {head} need more variance than the v3 noise has")
        residual = np.array([[final / budget - 1 - HEAD_OVERRUN[head]] for _, _, budget, final in block])
        chosen = T.pick(rng, T.gaussian_log_weights(residual, shift, np.array([noise])))
        for i, (pid, *_rest) in enumerate(block):
            out[(pid, head)] = {c: _native(v[i, chosen[i]]) for c, v in cols.items()}
    return out


# ------------------------------------------------------------------------------------------------ activities
def _approval_wait(rng: np.random.Generator, activity: str, shape: tuple[int, int]) -> np.ndarray:
    """Days waiting for approvals (commencement, NOCs, lift licence) during one activity type."""
    if activity in APPROVAL_WAIT:
        k, scale = APPROVAL_WAIT[activity]
        return np.round(rng.gamma(k, scale, shape)).astype(int)
    return np.where(rng.random(shape) < 0.15, np.round(rng.gamma(1.0, 10.0, shape)), 0).astype(int)


def _activity_candidates(rng: np.random.Generator, activity: str, late: np.ndarray) -> dict[str, np.ndarray]:
    """Prior draws, shape (towers, candidates, 1), of the new columns for one activity type. Formwork is recorded
    for the foundation (conventional) and the slab groups; it is blank where it does not apply."""
    shape = (len(late), ACTIVITY_CANDIDATES, 1)
    cols = {"labour_shortfall_pct": np.clip(np.round(rng.normal(8.0, 4.0, shape), 1), 0.0, 30.0),
            "design_changes": rng.poisson(ACTIVITY_DESIGN_CHANGES[activity], shape),
            "approval_wait_days": _approval_wait(rng, activity, shape)}
    if activity in T.STRUCTURE:
        share = np.array([ALU_SHARE[bool(v)][activity] for v in late])[:, None, None]
        cols["formwork"] = np.where(rng.random(shape) < share, "aluminium", "conventional")
    else:
        cols["formwork"] = np.full(shape, "conventional" if activity == "FND" else "")
    return cols


def _activity_extras(db: sqlite3.Connection, seed: int) -> dict[tuple[str, str, str], dict]:
    """New pi_activity_history columns per (project, tower, activity), drawn given the stored v3 slip, so that
    slip = SLIP × the v3 monsoon factor − 1 + the schedule_slip effects + noise."""
    rng = _stream(seed, "activities")
    rows = {(p, tw, a): (plan, act, mon) for p, tw, a, plan, act, mon in db.execute(
        "SELECT project_id, tower, activity_type, planned_days, actual_days, monsoon_overlap FROM pi_activity_history")}
    starts = dict(db.execute("SELECT id, start_date FROM projects"))
    towers = sorted({(p, tw) for p, tw, _ in rows})
    late = np.array([starts[p] >= "2018-01-01" for p, _ in towers])
    out = {}
    for a in SLIP:
        cols = _activity_candidates(rng, a, late)
        x = T.design("schedule_slip", cols)
        shift = T.contribution("schedule_slip", x, {v: x[v].mean() for v in x})              # (towers, k, 1)
        expected = np.array([[SLIP[a] * (T.V3_MONSOON_FACTOR if rows[(p, tw, a)][2] and a in T.MONSOON_EXPOSED
                                         else 1.0)] for p, tw in towers])
        residual = np.array([[rows[(p, tw, a)][1] / rows[(p, tw, a)][0]] for p, tw in towers]) - expected
        noise = (expected * T.V3_SCHEDULE_LOG_SD) ** 2 - shift.var()
        if (noise <= 0).any():
            raise ValueError(f"the v4 schedule effects for {a} need more variance than the v3 noise has")
        chosen = T.pick(rng, T.gaussian_log_weights(residual, shift, noise[:, None, :]))
        for i, (p, tw) in enumerate(towers):
            values = {c: _native(v[i, chosen[i], 0]) for c, v in cols.items()}
            out[(p, tw, a)] = values | {"formwork": values["formwork"] or None}
    return out


# ------------------------------------------------------------------------------------------------ profiles
def _project_profiles(db: sqlite3.Connection, seed: int, heads: dict, acts: dict) -> list[dict]:
    """One row per project. A completed project's contract type is its structure package's, and its formwork the
    system used on most of its structure work. P15 (live) builds item-rate with conventional formwork (aluminium
    formwork is one of its delivery levers)."""
    rng = _stream(seed, "projects")
    mix = dict(db.execute("SELECT project_id, 100.0 * AVG(type = '2BHK') FROM sales_units GROUP BY project_id"))
    out = []
    for (pid, launch, status), market in zip(db.execute("SELECT id, launch_date, status FROM projects ORDER BY id"),
                                             PROJECT_MARKET):
        hub, metro, orr, social, p_flood, _ = MICRO_MARKETS[market]
        year, live = int(launch[:4]), status == "live"
        structure = [acts[(pid, tw, a)]["formwork"] for tw in TOWERS for a in T.STRUCTURE if (pid, tw, a) in acts]
        out.append({
            "project_id": pid, "micro_market": market,
            "it_hub_km": round(max(0.5, hub + rng.normal(0, 1.5)), 1),
            "metro_km": round(max(0.3, metro + rng.normal(0, 1.0)), 1),
            "orr_km": round(max(0.2, orr + rng.normal(0, 0.8)), 1),
            "social_infra_score": round(float(np.clip(social + rng.normal(0, 0.6), 0, 10)), 1),
            "flood_history": int(rng.random() < p_flood),
            "launch_price_vs_market_pct": round(float(np.clip(rng.normal(1.0, 5.0), -10, 12)), 1),
            "brand_score": round(float(np.clip(rng.normal(7.0, 0.9), 4, 9.5)), 1),
            "amenities_score": round(float(np.clip(rng.normal(6.5, 1.3), 3, 9.5)), 1),
            "green_certified": int(rng.random() < 0.15 + 0.05 * (year - 2015)),
            "contract_type": "item_rate" if live else heads[(pid, "STR")]["contract_type"],
            "formwork": "aluminium" if 2 * structure.count("aluminium") > len(structure) else "conventional",
            "approval_delay_months": int(min(rng.poisson(3.0), 12)),
            "oc_delay_months": None if live else int(rng.poisson(2.5)),
            "rera_complaints": int(rng.poisson(2.0)),
            "channel_partner_share": round(float(rng.uniform(0.25, 0.60)), 2),
            "marketing_spend_per_unit_lakh": round(float(rng.uniform(0.6, 2.0)), 2),
            "subvention_offered": int(rng.random() < (0.6 if year <= 2018 else 0.1)),
            "typology_mix_2bhk_pct": round(float(mix[pid]), 1)})
    return out


def _overlaps_monsoon(start: date, end: date) -> bool:
    """True when [start, end] touches June–September of any year."""
    d = date(start.year, start.month, 1)
    while d <= end:
        if 6 <= d.month <= 9:
            return True
        d = _add_months(d, 1)
    return False


def _tower_dates(db: sqlite3.Connection, acts: dict) -> dict[tuple[str, str], dict]:
    """Dates, slip and execution facts per tower. Completed towers: the template network run on the stored
    planned and actual durations; T2 starts a month after T1, and T3 late enough to finish about 45 days before the
    project's end. P15: the current schedule, and a forecast with the remaining work slipping at the median ratio
    of past projects. monsoon_months_in_structure = months of foundation and structure activities that ran into a
    monsoon."""
    hist = {(p, tw, a): (plan, act, mon) for p, tw, a, plan, act, mon in db.execute(
        "SELECT project_id, tower, activity_type, planned_days, actual_days, monsoon_overlap FROM pi_activity_history")}
    ratios = {a: [act / plan for (_, _, k), (plan, act, _) in hist.items() if k == a] for a in SLIP}
    median_slip = {a: float(np.median(r)) for a, r in ratios.items()}
    out = {}
    for pid, start_s, end_s in db.execute("SELECT id, start_date, end_date FROM projects WHERE status = 'completed'"):
        start, end = date.fromisoformat(start_s), date.fromisoformat(end_s)
        for tw in TOWERS:
            rows = {a: hist[(pid, tw, a)] for a in SLIP}
            planned = cpm(_NET, durations={a: r[0] for a, r in rows.items()}).finish
            actual = cpm(_NET, durations={a: r[1] for a, r in rows.items()}).finish
            offset = {"T1": 0, "T2": 30}.get(tw, max(120, round((end - start).days - 45 - actual)))
            first = start + timedelta(days=offset)
            out[(pid, tw)] = {
                "construction_start": first, "planned_finish": first + timedelta(days=round(planned)),
                "finish": first + timedelta(days=round(actual)),
                "design_changes": sum(acts[(pid, tw, a)]["design_changes"] for a in SLIP),
                "labour_shortfall_pct": round(sum(r[0] * acts[(pid, tw, a)]["labour_shortfall_pct"]
                                                  for a, r in rows.items()) / sum(r[0] for r in rows.values()), 1),
                "monsoon_months_in_structure": round(sum(r[1] for a, r in rows.items()
                                                         if r[2] and a in T.MONSOON_EXPOSED) / 30, 1)}
    for tw in TOWERS:
        tasks = {t["task_id"].split("-", 1)[1]: t for t in _p15_schedule() if t["tower"] == tw}
        first = P15_START + timedelta(days=TOWER_START[tw])
        plan = cpm(_NET, durations={a: t["duration"] for a, t in tasks.items()}).finish
        forecast = cpm(_NET, durations={a: t["duration"] * (t["pct"] + (1 - t["pct"]) * median_slip[a])
                                        for a, t in tasks.items()}).finish
        exposed = [t["duration"] for a, t in tasks.items() if a in T.MONSOON_EXPOSED and _overlaps_monsoon(
            P15_START + timedelta(days=t["es"]), P15_START + timedelta(days=t["ef"]))]
        out[("P15", tw)] = {"construction_start": first, "planned_finish": first + timedelta(days=round(plan)),
                            "finish": first + timedelta(days=round(forecast)), "design_changes": None,
                            "labour_shortfall_pct": P15_TOWERS[tw][2],
                            "monsoon_months_in_structure": round(sum(exposed) / 30, 1)}
    return out


def _tower_profiles(db: sqlite3.Connection, seed: int, acts: dict) -> list[dict]:
    """One row per tower (45). Floors and flats per floor match sales_units; the list price is the median price per
    sq ft of the tower's flats; the achieved price is filled in after the sales panel."""
    rng = _stream(seed, "towers")
    dates = _tower_dates(db, acts)
    prices: dict[tuple[str, str], list[float]] = {}
    for pid, tw, pps in db.execute("SELECT project_id, tower, price_per_sft FROM sales_units"):
        prices.setdefault((pid, tw), []).append(pps)
    out = []
    for pid, launch in db.execute("SELECT id, launch_date FROM projects ORDER BY id"):
        for tw in TOWERS:
            d = dates[(pid, tw)]
            road, park = int(rng.random() < 0.35), int(rng.random() < 0.30)
            if pid == "P15":
                road, park = P15_TOWERS[tw][:2]
            changes = rng.poisson(5.0) if d["design_changes"] is None else d["design_changes"]
            out.append({"project_id": pid, "tower": tw, "floors": FLOORS, "units_per_floor": UNITS_PER_FLOOR,
                        "lifts_per_core": int(rng.choice((2, 3), p=(0.6, 0.4))), "main_road_facing": road,
                        "park_adjacent": park, "launch_month": launch[:7],
                        "list_price_sft": round(float(np.median(prices[(pid, tw)])), 2), "achieved_price_sft": None,
                        "construction_start": d["construction_start"].isoformat(),
                        "planned_finish": d["planned_finish"].isoformat(), "finish": d["finish"].isoformat(),
                        "slip_days": (d["finish"] - d["planned_finish"]).days, "design_changes": int(changes),
                        "labour_shortfall_pct": d["labour_shortfall_pct"],
                        "monsoon_months_in_structure": d["monsoon_months_in_structure"]})
    return out


# ------------------------------------------------------------------------------------------------ sales panel
def _panel_covariates(rng: np.random.Generator, months: list[str], macro: dict[str, dict], project: dict,
                      tower: dict, discount_base: float) -> dict[str, np.ndarray]:
    """Every sales_panel column for one tower's months on sale. Discounts rise with market inventory and in
    festival months (festive offers); marketing spend scatters around the project's budget per flat."""
    rows = [macro[m] for m in months]
    cols = {c: np.array([r[c] for r in rows], dtype=float) for c in rows[0] if c != "month"}
    n = len(months)
    cols["competitor_launches_nearby"] = rng.poisson(cols["competitor_launches_hyd"]
                                                     * MICRO_MARKETS[project["micro_market"]][5])
    cols["avg_discount_pct"] = np.clip(np.round(discount_base + 0.08 * (cols["unsold_inventory_months"] - 20)
                                                + 0.8 * cols["festival_flag"] + rng.normal(0, 1.0, n), 1), 0, 9)
    cols["marketing_spend_lakh"] = np.round(project["marketing_spend_per_unit_lakh"] * FLOORS * UNITS_PER_FLOOR / 40
                                            * np.exp(rng.normal(0, 0.3, n)), 2)
    for c in ("launch_price_vs_market_pct", "metro_km", "it_hub_km", "brand_score", "amenities_score"):
        cols[c] = np.full(n, project[c], dtype=float)
    for c in ("main_road_facing", "park_adjacent"):
        cols[c] = np.full(n, tower[c], dtype=float)
    return cols


def _sales_panel(seed: int, macro: list[dict], profiles: list[dict], towers: list[dict]) -> list[dict]:
    """Leads, visits and bookings per tower-month from launch until the tower sells out or the data date.
    Bookings ~ Poisson(exp(α + sales_panel effects + residual)), drawn through the funnel (lead → visit →
    booking: Poisson thinning keeps the booking count Poisson). Variables are centred on their mean over the first
    48 months on sale, and α makes bookings average SALES_MEAN_BOOKINGS there."""
    rng = _stream(seed, "sales")
    by_month = {r["month"]: r for r in macro}
    profile = {p["project_id"]: p for p in profiles}
    project_draws = {pid: (rng.normal(0, T.SALES_PROJECT_SD), float(np.clip(rng.normal(2.0, 0.7), 0.3, 4.0)))
                     for pid in sorted(profile)}
    plans = []
    for tower in towers:
        pid, tw = tower["project_id"], tower["tower"]
        months = S.month_list(tower["launch_month"], LAST_SALES_MONTH)
        cols = _panel_covariates(rng, months, by_month, profile[pid], tower, project_draws[pid][1])
        residual = project_draws[pid][0] + rng.normal(0, T.SALES_TOWER_SD) + T.TOWER_RESIDUAL.get((pid, tw), 0.0)
        plans.append((tower, months, cols, residual))
    first = {c: np.concatenate([cols[c][:48] for _, _, cols, _ in plans]) for c in plans[0][2]}
    x0 = T.design("sales_panel", first)
    centre = {v: x0[v].mean() for v in x0}
    lin = [T.contribution("sales_panel", T.design("sales_panel", cols), centre) + r for _, _, cols, r in plans]
    alpha = math.log(T.SALES_MEAN_BOOKINGS) - math.log(np.mean(np.exp(np.concatenate([v[:48] for v in lin]))))
    out = []
    for (tower, months, cols, _), eta in zip(plans, lin):
        out += _tower_sales(rng, tower, months, cols, np.exp(alpha + eta), profile[tower["project_id"]])
    return out


def _tower_sales(rng: np.random.Generator, tower: dict, months: list[str], cols: dict[str, np.ndarray],
                 rate: np.ndarray, project: dict) -> list[dict]:
    """One tower's monthly funnel until it sells out (cancellations return flats to the inventory)."""
    remaining, previous, out = FLOORS * UNITS_PER_FLOOR, 0, []
    for i, m in enumerate(months):
        leads = int(rng.poisson(rate[i] / (VISIT_RATE * BOOK_RATE)))
        visits = int(rng.binomial(leads, VISIT_RATE))
        cancelled = int(rng.binomial(previous, CANCEL_RATE))
        remaining += cancelled
        booked = min(int(rng.binomial(visits, BOOK_RATE)), remaining)
        remaining -= booked
        out.append({"project_id": tower["project_id"], "tower": tower["tower"], "month": m, "leads": leads,
                    "site_visits": visits, "bookings": booked, "cancellations": cancelled,
                    "avg_discount_pct": float(cols["avg_discount_pct"][i]),
                    "marketing_spend_lakh": float(cols["marketing_spend_lakh"][i]),
                    "cp_bookings": int(rng.binomial(booked, project["channel_partner_share"])),
                    "competitor_launches_nearby": int(cols["competitor_launches_nearby"][i])})
        if remaining == 0:
            break
        previous = booked
    return out


def _achieved_prices(seed: int, towers: list[dict], sales: list[dict], macro: list[dict],
                     profiles: list[dict]) -> list[float]:
    """Achieved price per sq ft per tower: list × (1 + PRICE_BASE + price_realisation effects + noise), with the
    discount and market inventory weighted by the tower's bookings."""
    rng = _stream(seed, "price")
    inventory = {r["month"]: r["unsold_inventory_months"] for r in macro}
    brand = {p["project_id"]: p["brand_score"] for p in profiles}
    rows: dict[tuple[str, str], list[dict]] = {}
    for r in sales:
        rows.setdefault((r["project_id"], r["tower"]), []).append(r)
    cols = {"avg_discount_pct": [], "unsold_inventory_months": [], "brand_score": []}
    for t in towers:
        own = rows[(t["project_id"], t["tower"])]
        w = np.array([r["bookings"] for r in own], dtype=float) + 1e-9
        cols["avg_discount_pct"].append(np.average([r["avg_discount_pct"] for r in own], weights=w))
        cols["unsold_inventory_months"].append(np.average([inventory[r["month"]] for r in own], weights=w))
        cols["brand_score"].append(brand[t["project_id"]])
    x = T.design("price_realisation", {c: np.array(v) for c, v in cols.items()})
    realisation = T.PRICE_BASE + T.contribution("price_realisation", x, {v: x[v].mean() for v in x}) \
        + rng.normal(0, T.PRICE_SD, len(towers))
    return [round(t["list_price_sft"] * (1 + float(r)), 2) for t, r in zip(towers, realisation)]


# ------------------------------------------------------------------------------------------------ units
def _unit_extras(db: sqlite3.Connection, seed: int) -> list[tuple]:
    """New pi_unit_attributes columns per flat, drawn given its stored booking month, so the booking hazard
    follows the v3 effects plus the v4 unit_hazard effects. Each project's own pace (its v3 project effect) is
    estimated from its flats first. Rows: (vastu_entrance, kitchen_se, master_sw, balconies, carpet_sft,
    loading_pct, unit_id)."""
    rng = _stream(seed, "units")
    units = S.units()
    area = dict(db.execute("SELECT id, area_sft FROM sales_units"))
    base = np.array([sum(b * u["x"][f] for f, b in S.TRUE_HAZARD.items()) + T.TOWER_RESIDUAL.get(
        (u["project"], u["tower"]), 0.0) for u in units])
    history = T.BookingHistory.from_months(base, [u["sold_month"] for u in units],
                                           [u["months_observed"] for u in units])
    offset = history.group_offsets(np.array([u["project"] for u in units]))
    shape = (len(units), UNIT_CANDIDATES)
    cols = {"vastu_entrance": np.array(VASTU_ENTRANCES)[rng.choice(4, size=shape, p=VASTU_PRIOR)],
            "kitchen_se": (rng.random(shape) < 0.50).astype(int), "master_sw": (rng.random(shape) < 0.45).astype(int),
            "balconies": rng.choice((1, 2, 3), size=shape, p=(0.3, 0.5, 0.2)),
            "loading_pct": np.clip(np.round(rng.normal(30.0, 2.0, shape), 1), 24.0, 36.0)}
    x = T.design("unit_hazard", cols)
    chosen = T.pick(rng, history.log_lik(offset, T.contribution("unit_hazard", x, {v: x[v].mean() for v in x})))
    out = []
    for i, u in enumerate(units):
        uid = f"{u['project']}-{u['unit']}"
        v = {c: _native(a[i, chosen[i]]) for c, a in cols.items()}
        out.append((v["vastu_entrance"], v["kitchen_se"], v["master_sw"], v["balconies"],
                    round(area[uid] * (1 - v["loading_pct"] / 100), 1), v["loading_pct"], uid))
    return out


# ------------------------------------------------------------------------------------------------ build
def _insert(db: sqlite3.Connection, table: str, rows: list[dict]) -> None:
    cols = list(rows[0])
    db.executemany(f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({', '.join('?' * len(cols))})",
                   [tuple(r[c] for c in cols) for r in rows])


def _update(db: sqlite3.Connection, table: str, keys: tuple[str, ...], rows: dict[tuple, dict]) -> None:
    cols = list(next(iter(rows.values())))
    db.executemany(f"UPDATE {table} SET {', '.join(f'{c} = ?' for c in cols)} "
                   f"WHERE {' AND '.join(f'{k} = ?' for k in keys)}",
                   [tuple(v[c] for c in cols) + key for key, v in rows.items()])


def build_v4(db: sqlite3.Connection, seed: int = 7) -> None:
    """Add the v4 tables and columns to a database build_demo_db has filled with the v3 data. Reads the v3 rows,
    never changes them."""
    db.executescript(V4_SCHEMA)
    macro = _macro_monthly(seed)
    heads = _head_extras(db, seed)
    acts = _activity_extras(db, seed)
    profiles = _project_profiles(db, seed, heads, acts)
    towers = _tower_profiles(db, seed, acts)
    sales = _sales_panel(seed, macro, profiles, towers)
    for tower, price in zip(towers, _achieved_prices(seed, towers, sales, macro, profiles)):
        tower["achieved_price_sft"] = price
    for table, rows in (("pi_macro_monthly", macro), ("pi_project_profile", profiles),
                        ("pi_tower_profile", towers), ("pi_sales_monthly", sales)):
        _insert(db, table, rows)
    _update(db, "pi_head_outcomes", ("project_id", "head_id"), heads)
    _update(db, "pi_activity_history", ("project_id", "tower", "activity_type"), acts)
    db.executemany("UPDATE pi_unit_attributes SET vastu_entrance = ?, kitchen_se = ?, master_sw = ?, balconies = ?, "
                   "carpet_sft = ?, loading_pct = ? WHERE unit_id = ?", _unit_extras(db, seed))


if __name__ == "__main__":                                      # python -m pi_mvp.data.ccs_demo
    from pi_mvp.config import Settings
    s = Settings.from_env()
    print(build_demo_db(s.db_url.replace("sqlite:///", "")))
