"""Synthetic Hyderabad-like dataset: 15 completed projects + 1 live project (P16).

EVERYTHING IN THIS MODULE IS SYNTHETIC. Distributions are plausible assumptions chosen to exercise the
engine end to end; they are NOT measurements and must never be presented as market data.
Files use the exact table/column names of sql/schema_postgres.sql, so they load into PostgreSQL as-is
(scripts/pg_roundtrip_test.sh). The engine reads the same CSVs (pi_engine.io_csv), so there is one format.
"""
from __future__ import annotations

import calendar
import csv
import json
import math
import uuid
from datetime import date, timedelta
from pathlib import Path

import numpy as np

from .norms import NormSet
from .units import UNITS, _ALIASES, steel_kg_per_m

SEED = 20261125
NS = uuid.UUID("6b1f2c1e-9f43-4c1e-8a59-2f3b8f1d7a10")
ORG_CODE = "DEMO-BUILDER"
LIVE = "P16"
LIVE_MONTHS_OBSERVED = 8


def uid(*parts) -> str:
    return str(uuid.uuid5(NS, "/".join(str(p) for p in parts)))


def add_months(d: date, k: int) -> date:
    y, m = divmod(d.month - 1 + k, 12)
    y += d.year
    m += 1
    return date(y, m, min(d.day, calendar.monthrange(y, m)[1]))


# code, name, cost_type, budget share, execution window (fraction of duration), mean log-overrun offset  [ASSUMPTIONS]
COST_CODES = [
    ("01.SUB", "Substructure & foundations", "mixed", 0.10, (0.00, 0.18), 0.02),
    ("02.CONC", "Superstructure concrete", "mixed", 0.15, (0.10, 0.55), 0.02),
    ("03.STEEL", "Reinforcement steel", "material", 0.14, (0.05, 0.55), 0.05),
    ("04.MAS", "Masonry", "mixed", 0.07, (0.30, 0.70), 0.01),
    ("05.PLAS", "Plastering", "mixed", 0.05, (0.45, 0.80), 0.01),
    ("06.FLR", "Flooring & tiling", "mixed", 0.09, (0.65, 0.95), 0.05),
    ("07.DW", "Doors, windows & joinery", "subcontract", 0.07, (0.60, 0.95), 0.03),
    ("08.PLB", "Plumbing & sanitary", "subcontract", 0.06, (0.35, 0.92), 0.02),
    ("09.ELE", "Electrical", "subcontract", 0.07, (0.35, 0.95), 0.02),
    ("10.FIN", "Painting & finishes", "mixed", 0.06, (0.75, 1.00), 0.06),
    ("11.WPF", "Waterproofing", "subcontract", 0.02, (0.20, 0.85), 0.01),
    ("12.EXT", "External works", "mixed", 0.04, (0.85, 1.00), 0.06),
    ("13.PRE", "Preliminaries & site overheads", "overhead", 0.08, (0.00, 1.00), 0.00),
]
CODE_INFO = {c[0]: c for c in COST_CODES}
LATE_CODES = {"06.FLR", "07.DW", "10.FIN", "12.EXT"}

MATERIAL_CLASSES = [
    ("CEMENT", None, "Cement"), ("STEEL", None, "Steel"), ("STEEL.REBAR", "STEEL", "Reinforcement bars"),
    ("SAND", None, "Sand"), ("SAND.FINE", "SAND", "Fine aggregate / sand"),
    ("AGGREGATE", None, "Aggregate"), ("AGGREGATE.COARSE", "AGGREGATE", "Coarse aggregate"),
    ("MASONRY", None, "Masonry units"), ("MASONRY.BRICK", "MASONRY", "Bricks"), ("MASONRY.BLOCK", "MASONRY", "Blocks"),
    ("CONCRETE", None, "Concrete"), ("CONCRETE.RMC", "CONCRETE", "Ready-mix concrete"),
    ("FINISH", None, "Finishes"), ("FINISH.TILE", "FINISH", "Tiles"),
]

# code, class, name, base_uom, spec, kg_per_bag, kg_per_m, density_t_per_m3 (density = ASSUMPTION)
MATERIALS = [
    ("CEM-OPC53", "CEMENT", "OPC 53 grade cement", "kg", {"cement_type": "OPC", "cement_grade": 53}, 50.0, None, 1.44),
    ("STL-FE500D", "STEEL.REBAR", "TMT bar Fe500D (all diameters)", "kg", {"steel_grade": "Fe500D"}, None, None, 7.85),
    *[(f"STL-FE500D-{d:02d}", "STEEL.REBAR", f"TMT bar Fe500D {d} mm", "kg", {"steel_grade": "Fe500D", "dia_mm": d},
       None, round(steel_kg_per_m(d), 4), 7.85) for d in (8, 10, 12, 16, 20, 25)],
    ("SND-MSAND", "SAND.FINE", "Manufactured sand (M-sand)", "m3", {"sand_type": "manufactured"}, None, None, 1.75),
    ("AGG-20", "AGGREGATE.COARSE", "Coarse aggregate 20 mm", "m3", {"agg_size_mm": 20}, None, None, 1.50),
    ("BRK-RED", "MASONRY.BRICK", "Red clay brick (traditional size)", "nos", {"brick_type": "red"}, None, None, None),
    ("BLK-AAC-200", "MASONRY.BLOCK", "AAC block 600x200x200", "nos", {"block_type": "aac", "block_thk_mm": 200}, None, None, None),
    ("RMC-M25", "CONCRETE.RMC", "Ready-mix concrete M25", "m3", {"concrete_grade": "M25"}, None, None, 2.40),
    ("TIL-VIT-600", "FINISH.TILE", "Vitrified tile 600x600", "m2", {"tile_type": "vitrified", "tile_size": "600x600"}, None, None, None),
]

# Synthetic market prices: INR per base unit in Jan 2021, monthly drift, seasonal amplitude, period. [ASSUMPTION]
PRICE = {"CEM-OPC53": (6.6, 0.0020, 0.03, 12), "STL-FE500D": (55.0, 0.0045, 0.05, 20),
         "SND-MSAND": (1500.0, 0.0030, 0.0, 12), "AGG-20": (1400.0, 0.0025, 0.0, 12),
         "BRK-RED": (8.0, 0.0030, 0.02, 12), "BLK-AAC-200": (90.0, 0.0020, 0.0, 12),
         "RMC-M25": (5200.0, 0.0030, 0.02, 12), "TIL-VIT-600": (600.0, 0.0020, 0.0, 12)}
LOT = {"CEM-OPC53": 50.0, "STL-FE500D": 100.0, "SND-MSAND": 0.5, "AGG-20": 0.5, "BRK-RED": 500.0,
       "BLK-AAC-200": 50.0, "RMC-M25": 0.5, "TIL-VIT-600": 1.0}
WASTAGE = {"CEM-OPC53": (0.045, 0.020), "STL-FE500D": (0.035, 0.012), "SND-MSAND": (0.10, 0.04),
           "AGG-20": (0.07, 0.03), "BRK-RED": (0.05, 0.02), "BLK-AAC-200": (0.04, 0.015),
           "RMC-M25": (0.02, 0.01), "TIL-VIT-600": (0.06, 0.02)}
SUPPLIER_PREMIUM = (1.00, 1.02, 0.985)

BASE_RATE = {"standard": 2100.0, "premium": 2700.0, "luxury": 3500.0}   # INR / sq ft construction cost [ASSUMPTION]
BOQ_RATE = {"PCC_124": 6000.0, "RCC_M20_SITE": 7500.0, "RCC_M25_RMC": 8200.0, "REBAR_FE500D": 78.0,
            "BRICK_CM16": 6800.0, "AAC_200_CM16": 6200.0, "PLASTER_12_CM14": 420.0, "TILE_VIT_600": 1350.0}

# code, name, type, floors, area_sqft, grade, zone, scope, structure, start
PROJECTS = [
    ("P01", "Villa, Kokapet", "villa", 2, 4200, "premium", "HYD-West", "turnkey", "rcc_frame", date(2021, 2, 1)),
    ("P02", "Villa, Narsingi", "villa", 2, 5600, "luxury", "HYD-West", "turnkey", "rcc_frame", date(2021, 6, 1)),
    ("P03", "Independent house, Kompally", "independent_house", 2, 2600, "standard", "HYD-North", "turnkey", "rcc_frame", date(2021, 9, 1)),
    ("P04", "Apartment S+5, Bachupally", "apartment", 6, 42000, "standard", "HYD-North", "turnkey", "rcc_frame", date(2021, 11, 1)),
    ("P05", "Villa, Tellapur", "villa", 2, 3800, "premium", "HYD-West", "turnkey", "rcc_frame", date(2022, 1, 15)),
    ("P06", "Independent house, Uppal", "independent_house", 1, 1800, "standard", "HYD-East", "turnkey", "load_bearing", date(2022, 3, 1)),
    ("P07", "Apartment S+4, Miyapur", "apartment", 5, 30000, "standard", "HYD-West", "labour_only", "rcc_frame", date(2022, 5, 1)),
    ("P08", "Villa, Shamshabad", "villa", 2, 3200, "standard", "HYD-South", "turnkey", "rcc_frame", date(2022, 7, 1)),
    ("P09", "Villa, Gandipet", "villa", 3, 6400, "luxury", "HYD-West", "turnkey", "rcc_frame", date(2022, 10, 1)),
    ("P10", "Apartment S+5, LB Nagar", "apartment", 6, 48000, "premium", "HYD-East", "turnkey", "rcc_frame", date(2023, 1, 1)),
    ("P11", "Independent house, Bowenpally", "independent_house", 2, 3100, "premium", "HYD-North", "turnkey", "rcc_frame", date(2023, 3, 1)),
    ("P12", "Villa, Kollur", "villa", 2, 4600, "premium", "HYD-West", "turnkey", "rcc_frame", date(2023, 6, 1)),
    ("P13", "Apartment S+4, Adibatla", "apartment", 5, 26000, "standard", "HYD-South", "labour_only", "rcc_frame", date(2023, 8, 1)),
    ("P14", "Apartment S+5, Kondapur", "apartment", 6, 60000, "premium", "HYD-West", "turnkey", "rcc_frame", date(2023, 11, 1)),
    ("P15", "Villa, Mokila", "villa", 2, 5200, "luxury", "HYD-West", "turnkey", "rcc_frame", date(2024, 2, 1)),
    ("P16", "Villa, Kokapet B (live)", "villa", 2, 4800, "premium", "HYD-West", "turnkey", "rcc_frame", date(2026, 3, 1)),
]

# Live-project overrides that plant realistic problems for the rules to find.
OVERRIDES = {
    "P08": {"wastage": {"STL-FE500D": 0.10}},
    "P12": {"loss": {"CEM-OPC53": 0.025}},
    "P16": {"wastage": {"STL-FE500D": 0.085}, "loss": {"CEM-OPC53": 0.03}, "extra_receipt": {"SND-MSAND": (6, 0.45)},
            "duplicate_receipt": ("STL-FE500D", 5), "overpriced_receipt": ("CEM-OPC53", 7, 1.13),
            "T_plan": 11, "T_act": 13},
}

# P16 baseline schedule (days) and status at the data date. crash = (days available, INR per day). [SYNTHETIC]
SCHEDULE = [
    ("A01", "Mobilisation & excavation", 20, [], "01.SUB", (0, 22, None, None), (0, None)),
    ("A02", "Foundations: PCC, footings, pedestals", 30, [("A01", 0)], "01.SUB", (22, 56, None, None), (0, None)),
    ("A03", "Plinth beam & backfilling", 15, [("A02", 0)], "01.SUB", (56, 73, None, None), (0, None)),
    ("A04", "Ground-floor columns & slab", 30, [("A03", 0)], "02.CONC", (73, 106, None, None), (0, None)),
    ("A05", "First-floor columns & slab", 28, [("A04", 0)], "02.CONC", (106, 138, None, None), (0, None)),
    ("A06", "Second-floor columns & slab", 28, [("A05", 0)], "02.CONC", (138, 170, None, None), (0, None)),
    ("A07", "Terrace slab & headroom", 20, [("A06", 0)], "02.CONC", (170, 192, None, None), (0, None)),
    ("A08", "Masonry, all floors", 60, [("A05", 0)], "04.MAS", (140, 215, None, None), (0, None)),
    ("A09", "Concealed electrical & plumbing", 50, [("A08", -30)], "09.ELE", (175, 240, None, None), (0, None)),
    ("A10", "Internal plastering", 45, [("A08", 0), ("A09", -20)], "05.PLAS", (215, None, 0.60, 20), (8, 9000)),
    ("A11", "Waterproofing: toilets & terrace", 15, [("A07", 0)], "11.WPF", (192, 210, None, None), (0, None)),
    ("A12", "External plastering", 35, [("A07", 0), ("A08", 0)], "05.PLAS", (215, None, 0.70, 12), (4, 6000)),
    ("A13", "Flooring & tiling", 40, [("A10", 0), ("A11", 0)], "06.FLR", (None, None, 0.0, None), (6, 14000)),
    ("A14", "Doors & windows", 25, [("A10", 0)], "07.DW", (None, None, 0.0, None), (5, 12000)),
    ("A15", "Painting & finishes", 35, [("A13", 0), ("A14", 0), ("A12", 0)], "10.FIN", (None, None, 0.0, None), (6, 7000)),
    ("A16", "External works, snagging & handover", 25, [("A15", 0)], "12.EXT", (None, None, 0.0, None), (5, 10000)),
]
SCHEDULE_DATA_DAY = 245


def smooth(window: tuple[float, float], tau: float) -> float:
    s, e = window
    u = min(1.0, max(0.0, (tau - s) / (e - s)))
    return u * u * (3 - 2 * u)


def month_index(d: date) -> int:
    return (d.year - 2021) * 12 + d.month - 1


def market_price(mat: str, d: date) -> float:
    p0, g, a, per = PRICE[mat]
    m = month_index(d)
    return p0 * math.exp(g * m + a * math.sin(2 * math.pi * m / per))


def price_index(mat: str, d: date) -> float:
    return market_price(mat, d) / PRICE[mat][0]


def boq_quantities(ptype: str, area: float, rng: np.random.Generator) -> dict[str, float]:
    concrete = area * rng.uniform(0.034, 0.042)                       # m3 per sq ft BUA [ASSUMPTION]
    q = {"PCC_124": 0.06 * concrete}
    rcc = 0.94 * concrete
    q["RCC_M25_RMC" if ptype == "apartment" else "RCC_M20_SITE"] = rcc
    q["REBAR_FE500D"] = rcc * rng.uniform(95, 125)                    # kg/m3 [thumb-rule range, R10]
    masonry = area * rng.uniform(0.015, 0.021)
    q["AAC_200_CM16" if ptype == "apartment" else "BRICK_CM16"] = masonry
    q["PLASTER_12_CM14"] = area * rng.uniform(0.24, 0.31)
    q["TILE_VIT_600"] = area * 0.0929 * rng.uniform(0.80, 0.90)
    return {k: round(v, 3) for k, v in q.items()}


def _w(path: Path, header: list[str], rows: list[list]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.writer(f)
        wr.writerow(header)
        for r in rows:
            wr.writerow(["" if v is None else v for v in r])


def generate(out_dir: str | Path, norms: NormSet) -> dict:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    org_id = uid("org", ORG_CODE)
    T: dict[str, list[list]] = {k: [] for k in (
        "core.organization", "core.party", "ref.uom", "ref.uom_alias", "ref.material_class", "ref.material",
        "ref.cost_code", "ref.activity_type", "ref.norm_set", "ref.consumption_norm", "ref.price_index",
        "proj.project", "proj.budget_version", "proj.budget_line", "proj.budget_phasing", "proj.boq_item",
        "proj.cost_txn", "proj.progress_measurement", "proj.material_txn", "proj.schedule_version",
        "proj.schedule_activity", "proj.activity_dependency", "snap.project_outcome")}
    T["core.organization"].append([org_id, ORG_CODE, "Demo Builder Pvt Ltd (SYNTHETIC)", "builder"])
    for u in UNITS.values():
        T["ref.uom"].append([u.code, u.dimension, u.to_base, ""])
    for alias, code in sorted(_ALIASES.items()):
        T["ref.uom_alias"].append([alias, code])
    for code, parent, name in MATERIAL_CLASSES:
        T["ref.material_class"].append([code, parent, code, name])
    mat_id = {}
    for code, cls, name, uom, spec, kgb, kgm, dens in MATERIALS:
        mat_id[code] = uid("material", code)
        T["ref.material"].append([mat_id[code], code, cls, name, uom, json.dumps(spec), kgb, kgm, dens])
    for i, (code, name, ctype, *_rest) in enumerate(COST_CODES):
        T["ref.cost_code"].append([code, None, "CBS." + code.replace(".", "_"), name, ctype, i + 1])
    for a in norms.activities.values():
        T["ref.activity_type"].append([a.code, a.name, a.unit, a.cost_code, ""])
    ns_id = uid("normset", norms.name, norms.version)
    T["ref.norm_set"].append([ns_id, norms.name, norms.version, norms.status, "starter set v1; see norms TOML for sources"])
    for n in norms.norms:
        T["ref.consumption_norm"].append([uid("norm", ns_id, n.activity, n.material), ns_id, n.activity, mat_id[n.material],
                                          n.qty, n.uom, n.allowable_wastage_pct, n.kind, n.source])
    d = date(2021, 1, 1)
    while d <= date(2026, 12, 1):
        for m in PRICE:
            T["ref.price_index"].append([m, d.isoformat(), round(price_index(m, d), 5), "SYNTHETIC market index (not WPI)"])
        d = add_months(d, 1)
    supplier_ids: dict[str, list[str]] = {}
    for m in PRICE:
        fam = m.split("-")[0]
        supplier_ids[m] = []
        for i in range(1, 4):
            code = f"SUP-{fam}-{i}"
            pid = uid("party", code)
            if code not in [r[2] for r in T["core.party"]]:
                T["core.party"].append([pid, org_id, code, f"{fam} supplier {i} (SYNTHETIC)", "supplier", None, "false"])
            supplier_ids[m].append(pid)

    truth = {}
    for idx, (pcode, name, ptype, floors, area, grade, zone, scope, structure, start) in enumerate(PROJECTS):
        rng = np.random.default_rng(SEED + idx)
        ov = OVERRIDES.get(pcode, {})
        live = pcode == LIVE
        project_id = uid("project", pcode)
        rate = BASE_RATE[grade] * (0.92 if ptype == "apartment" else 1.0) * (0.35 if scope == "labour_only" else 1.0)
        bac = round(area * rate * rng.normal(1.0, 0.04), -3)
        if ptype == "villa":
            t_plan = round(10 + 1.5 * (floors - 1) + area / 3000)
        elif ptype == "independent_house":
            t_plan = round(8 + floors + area / 2500)
        else:
            t_plan = round(14 + 1.6 * floors + area / 20000)
        t_plan = ov.get("T_plan", t_plan)
        delay = rng.normal(0.10 + 0.05 * (grade == "luxury") + 0.04 * (ptype == "apartment"), 0.07)
        t_act = ov.get("T_act", max(t_plan, round(t_plan * math.exp(delay))))
        u_p = rng.normal(0.035 + 0.03 * (grade == "premium") + 0.07 * (grade == "luxury") + 0.02 * (ptype == "apartment")
                         - 0.012 * math.log(area / 5000), 0.07)
        # Late-stage shock (client upgrades in finishes, joinery, external works): invisible to CPI until
        # those packages start, which is exactly why CPI-only forecasts are optimistic mid-project.
        late_shock = rng.normal(0.03, 0.09)
        budget, final, e = {}, {}, {}
        for code, _n, _t, share, _win, off in COST_CODES:
            budget[code] = round(bac * share, 0)
            e[code] = (0.8 * math.log(t_act / t_plan) + rng.normal(0, 0.03)) if code == "13.PRE" else (u_p + off + rng.normal(0, 0.05))
            if code in LATE_CODES:
                e[code] += late_shock
            final[code] = budget[code] * math.exp(e[code])
        bac = sum(budget.values())
        planned_finish = add_months(start, t_plan)
        status = "in_progress" if live else "completed"
        T["proj.project"].append([project_id, org_id, pcode, name + " [SYNTHETIC]", ptype, floors, 0,
                                  area, grade, structure, zone, scope, start.isoformat(), planned_finish.isoformat(), status])
        bv_id = uid("budget", pcode, "ORIGINAL")
        T["proj.budget_version"].append([bv_id, project_id, "ORIGINAL", 0, start.isoformat(), bac, round(0.05 * bac, 0), "approved estimate"])
        for code in budget:
            T["proj.budget_line"].append([uid("bl", pcode, code), bv_id, code, budget[code]])
            for k in range(1, t_plan + 1):
                T["proj.budget_phasing"].append([bv_id, code, add_months(start, k).isoformat(),
                                                 round(smooth(CODE_INFO[code][4], k / t_plan), 5)])
        boq = boq_quantities(ptype, area, rng)
        for i, (act, qty) in enumerate(boq.items(), start=1):
            a = norms.activities[act]
            T["proj.boq_item"].append([uid("boq", pcode, act), project_id, "ORIGINAL", f"{i:03d}", a.name, act, a.cost_code,
                                       a.unit, qty, BOQ_RATE[act]])
        # ---- monthly cost & progress
        eta = {c: rng.normal() for c in budget}
        months = t_act
        ac = {c: [0.0] * (months + 1) for c in budget}
        prog = {c: [0.0] * (months + 1) for c in budget}
        for c in budget:
            win = CODE_INFO[c][4]
            for k in range(1, months + 1):
                p = smooth(win, k / months)
                prog[c][k] = p
                ratio = math.exp(e[c] * (0.55 + 0.45 * p) + 0.10 * (1 - p) * eta[c] + rng.normal(0, 0.008))
                ac[c][k] = min(budget[c] * p * ratio, final[c])
            ac[c][months] = final[c]
            for k in range(1, months + 1):
                ac[c][k] = max(ac[c][k], ac[c][k - 1])
        observed = LIVE_MONTHS_OBSERVED if live else months
        for c in budget:
            ctype = CODE_INFO[c][2]
            kind = {"material": "invoice", "subcontract": "ra_bill", "overhead": "payroll"}.get(ctype, "ra_bill")
            for k in range(1, observed + 1):
                delta = ac[c][k] - ac[c][k - 1]
                asof = add_months(start, k)
                if delta > 0.5:
                    T["proj.cost_txn"].append([uid("ct", pcode, c, k), project_id, asof.isoformat(), c, round(delta, 2), kind,
                                               f"{pcode}-{c}-{k:02d}", "csv"])
                T["proj.progress_measurement"].append([uid("pm", pcode, c, k), project_id, asof.isoformat(), c, None, None,
                                                       round(prog[c][k], 5), "ra_bill" if ctype != "overhead" else "engineer_estimate", "ACTUAL"])
        # ---- materials: executed quantities, issues, receipts, stock
        w = {m: float(np.clip(rng.normal(*WASTAGE[m]), -0.01, 0.25)) for m in WASTAGE}
        w.update(ov.get("wastage", {}))
        loss = {m: 0.0 for m in WASTAGE}
        loss.update(ov.get("loss", {}))
        stock = {m: 0.0 for m in WASTAGE}
        prev_exec = {a: 0.0 for a in boq}
        for k in range(1, observed + 1):
            asof = add_months(start, k)
            now_exec = {a: boq[a] * prog[norms.activities[a].cost_code][k] for a in boq}
            for a in boq:
                T["proj.progress_measurement"].append([uid("pa", pcode, a, k), project_id, asof.isoformat(),
                                                       norms.activities[a].cost_code, a, round(now_exec[a], 4), None, "site_survey", "ACTUAL"])
            req = norms.requirement({a: now_exec[a] - prev_exec[a] for a in boq})
            prev_exec = now_exec
            for m, r in sorted(req.items()):
                if r["theoretical"] <= 0:
                    continue
                issue = max(0.0, r["theoretical"] * (1 + w[m]) * (1 + rng.normal(0, 0.015)))
                if m == "RMC-M25":
                    receipt, lost = issue, 0.0
                else:
                    receipt = max(0.0, issue + 0.5 * issue - stock[m])
                    if m in ov.get("extra_receipt", {}) and k >= ov["extra_receipt"][m][0]:
                        receipt *= 1 + ov["extra_receipt"][m][1]
                    receipt = math.ceil(receipt / LOT[m]) * LOT[m]
                    lost = receipt * loss[m]
                    if stock[m] + receipt - issue - lost < 0:
                        receipt += math.ceil((issue + lost - stock[m] - receipt) / LOT[m]) * LOT[m]
                    stock[m] = stock[m] + receipt - issue - lost
                s = int(rng.integers(0, 3))
                rate = market_price(m, asof) * SUPPLIER_PREMIUM[s] * (1 + rng.normal(0, 0.012))
                if ov.get("overpriced_receipt") and ov["overpriced_receipt"][0] == m and ov["overpriced_receipt"][1] == k:
                    rate *= ov["overpriced_receipt"][2]
                doc = f"INV-{pcode}-{m}-{k:02d}"
                rec = [uid("mt", pcode, m, k, "R"), project_id, mat_id[m], "RECEIPT", (asof - timedelta(days=10)).isoformat(),
                       round(receipt, 3), {"CEM-OPC53": "kg"}.get(m, next(x[3] for x in MATERIALS if x[0] == m)),
                       round(rate, 4), supplier_ids[m][s], doc, None, "ACTUAL"]
                if receipt > 0:
                    T["proj.material_txn"].append(rec)
                    if ov.get("duplicate_receipt") == (m, k):
                        T["proj.material_txn"].append([uid("mt", pcode, m, k, "R-dup")] + rec[1:])
                T["proj.material_txn"].append([uid("mt", pcode, m, k, "I"), project_id, mat_id[m], "ISSUE", (asof - timedelta(days=1)).isoformat(),
                                               round(issue, 3), rec[6], None, None, f"ISS-{pcode}-{m}-{k:02d}", None, "ACTUAL"])
                if m != "RMC-M25":
                    T["proj.material_txn"].append([uid("mt", pcode, m, k, "S"), project_id, mat_id[m], "STOCK_COUNT", asof.isoformat(),
                                                   round(max(0.0, stock[m] * (1 + rng.normal(0, 0.004))), 3), rec[6], None, None,
                                                   f"SC-{pcode}-{m}-{k:02d}", None, "ACTUAL"])
        final_cost = round(sum(final.values()), 0)
        truth[pcode] = {"bac": bac, "final_cost": final_cost, "t_plan": t_plan, "t_act": t_act,
                        "log_cost_ratio": math.log(final_cost / bac), "true_wastage": w, "true_loss": loss}
        if not live:
            fin = add_months(start, t_act)
            T["snap.project_outcome"].append([project_id, final_cost, fin.isoformat(), t_act, None,
                                              (fin + timedelta(days=30)).isoformat(), "SYNTHETIC outcome"])
        else:
            sv_id = uid("schedule", pcode, "UPD")
            data_date = start + timedelta(days=SCHEDULE_DATA_DAY)
            T["proj.schedule_version"].append([sv_id, project_id, "UPD-" + data_date.strftime("%Y-%m"), data_date.isoformat(), "false", "excel"])
            for aid, aname, dur, preds, code, (a_s, a_f, pct, rem), (cmax, ccost) in SCHEDULE:
                done = a_f is not None
                pct_v = 1.0 if done else (pct if pct is not None else 0.0)
                remaining = 0 if done else (rem if rem is not None else dur)
                T["proj.schedule_activity"].append([uid("act", pcode, aid), sv_id, aid, aname, code, dur, remaining, pct_v,
                                                    (start + timedelta(days=a_s)).isoformat() if a_s is not None else None,
                                                    (start + timedelta(days=a_f)).isoformat() if a_f is not None else None,
                                                    cmax, ccost])
                for p, lag in preds:
                    T["proj.activity_dependency"].append([sv_id, p, aid, "FS", lag])

    headers = {
        "core.organization": ["org_id", "org_code", "name", "org_type"],
        "core.party": ["party_id", "org_id", "party_code", "legal_name", "party_type", "gstin", "is_individual"],
        "ref.uom": ["uom_code", "dimension", "to_base_factor", "description"],
        "ref.uom_alias": ["alias", "uom_code"],
        "ref.material_class": ["class_code", "parent_code", "path", "name"],
        "ref.material": ["material_id", "material_code", "class_code", "name", "base_uom", "spec", "kg_per_bag", "kg_per_m", "density_t_per_m3"],
        "ref.cost_code": ["cost_code", "parent_code", "path", "name", "cost_type", "sort_order"],
        "ref.activity_type": ["activity_code", "name", "unit_of_work", "cost_code", "description"],
        "ref.norm_set": ["norm_set_id", "name", "version", "status", "notes"],
        "ref.consumption_norm": ["norm_id", "norm_set_id", "activity_code", "material_id", "qty_per_unit", "uom_code",
                                 "allowable_wastage_pct", "value_kind", "source"],
        "ref.price_index": ["index_code", "period", "value", "source"],
        "proj.project": ["project_id", "org_id", "project_code", "name", "project_type", "floors_above_ground", "basements",
                         "built_up_area_sqft", "quality_grade", "structural_system", "location_zone", "contract_scope",
                         "start_date", "planned_finish_date", "status"],
        "proj.budget_version": ["budget_version_id", "project_id", "version_code", "version_no", "approved_at", "total_inr",
                                "contingency_inr", "reason"],
        "proj.budget_line": ["budget_line_id", "budget_version_id", "cost_code", "amount_inr"],
        "proj.budget_phasing": ["budget_version_id", "cost_code", "period_end", "planned_cum_pct"],
        "proj.boq_item": ["boq_item_id", "project_id", "boq_version", "item_no", "description", "activity_code", "cost_code",
                          "uom_code", "quantity", "rate_inr"],
        "proj.cost_txn": ["cost_txn_id", "project_id", "txn_date", "cost_code", "amount_inr", "txn_kind", "doc_no", "source_system"],
        "proj.progress_measurement": ["progress_id", "project_id", "as_of", "cost_code", "activity_code", "measured_qty",
                                      "pct_complete", "method", "value_kind"],
        "proj.material_txn": ["txn_id", "project_id", "material_id", "txn_type", "txn_date", "qty", "uom_code", "rate_inr",
                              "party_id", "doc_no", "activity_code", "value_kind"],
        "proj.schedule_version": ["schedule_version_id", "project_id", "version_code", "data_date", "is_baseline", "source_system"],
        "proj.schedule_activity": ["activity_uid", "schedule_version_id", "activity_id", "name", "cost_code",
                                   "original_duration_days", "remaining_duration_days", "pct_complete", "actual_start",
                                   "actual_finish", "crash_days_max", "crash_cost_per_day_inr"],
        "proj.activity_dependency": ["schedule_version_id", "pred_activity_id", "succ_activity_id", "dep_type", "lag_days"],
        "snap.project_outcome": ["project_id", "final_cost_inr", "actual_finish_date", "final_duration_months",
                                 "final_margin_pct", "closed_on", "notes"],
    }
    for table, rows in T.items():
        _w(out / f"{table}.csv", headers[table], rows)
    (out / "SYNTHETIC_TRUTH.json").write_text(json.dumps(
        {"warning": "Synthetic ground truth for testing only. A real deployment never has this file.", "projects": truth},
        indent=2, default=float), encoding="utf-8")
    return truth
