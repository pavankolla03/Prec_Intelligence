"""Read-only access to a CCS-shaped database (the synthetic demo SQLite, or Supabase/PostgreSQL via a read-only role).

Only SELECT statements on named columns are issued; soft-deleted rows (deleted_at not null) are excluded. Each method
returns plain dicts/lists in the shapes the deterministic engines (pi_engine) expect, so services never touch SQL.
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from datetime import date
from functools import cached_property
from statistics import median

from sqlalchemy import create_engine, text

FACING = ("E", "N", "W", "S")
MACRO_COLUMNS = ("month", "repo_rate", "home_loan_rate", "cpi_index", "wpi_steel", "wpi_cement", "sand_price",
                 "aggregate_price", "labour_wage_index", "brent", "inr_usd", "it_hiring_index",
                 "unsold_inventory_months", "festival_flag", "election_flag", "monsoon_rain_mm", "heatwave_days",
                 "hydraa_news_index", "competitor_launches_hyd")
PROJECT_PROFILE_COLUMNS = ("project_id", "micro_market", "it_hub_km", "metro_km", "orr_km", "social_infra_score",
                           "flood_history", "launch_price_vs_market_pct", "brand_score", "amenities_score",
                           "green_certified", "contract_type", "formwork", "approval_delay_months", "oc_delay_months",
                           "rera_complaints", "channel_partner_share", "marketing_spend_per_unit_lakh",
                           "subvention_offered", "typology_mix_2bhk_pct")
TOWER_PROFILE_COLUMNS = ("project_id", "tower", "floors", "units_per_floor", "lifts_per_core", "main_road_facing",
                         "park_adjacent", "launch_month", "list_price_sft", "achieved_price_sft", "construction_start",
                         "planned_finish", "finish", "slip_days", "design_changes", "labour_shortfall_pct",
                         "monsoon_months_in_structure")
SALES_MONTHLY_COLUMNS = ("project_id", "tower", "month", "leads", "site_visits", "bookings", "cancellations",
                         "avg_discount_pct", "marketing_spend_lakh", "cp_bookings", "competitor_launches_nearby")


def _months_between(a: date, b: date) -> int:
    return (b.year - a.year) * 12 + (b.month - a.month)


def read_only_engine(db_url: str):
    """A SQLAlchemy engine that cannot write, enforced by the database, not only by the role: SQLite opens the file
    with mode=ro; PostgreSQL sessions start with default_transaction_read_only=on. Every module that opens the
    source database (the repository, schema profiling) uses this."""
    if db_url.startswith("sqlite:///") and "mode=ro" not in db_url:
        path = db_url[len("sqlite:///"):]
        db_url = f"sqlite:///file:{path}?mode=ro&uri=true"        # read-only at the driver level
    if db_url.startswith(("postgresql", "postgres")):
        return create_engine(db_url, connect_args={"options": "-c default_transaction_read_only=on"})
    return create_engine(db_url)


class Repository:
    def __init__(self, db_url: str):
        self.engine = read_only_engine(db_url)

    def _q(self, sql: str, **params) -> list[dict]:
        with self.engine.connect() as c:
            return [dict(r) for r in c.execute(text(sql), params).mappings()]

    # ------------------------------------------------------------------ projects
    def projects(self) -> list[dict]:
        return self._q("SELECT id, name, status, start_date, end_date, budget, data_date, target_handover, launch_date, "
                       "sales_obs_months FROM projects WHERE deleted_at IS NULL ORDER BY id")

    def project(self, project_id: str) -> dict:
        rows = [p for p in self.projects() if p["id"] == project_id]
        if not rows:
            raise KeyError(f"unknown project {project_id!r}")
        return rows[0]

    def live_project_ids(self) -> list[str]:
        return [p["id"] for p in self.projects() if p["status"] == "live"]

    # ------------------------------------------------------------------ cost control
    def budget_lines(self, project_id: str) -> list[dict]:
        return self._q("SELECT head_id AS head, location, budget, version FROM budget_items "
                       "WHERE project_id = :p AND deleted_at IS NULL ORDER BY head_id, location", p=project_id)

    def work_orders(self, project_id: str) -> list[dict]:
        return self._q("SELECT w.id AS wo_id, w.cat_head_id AS head, w.location, w.vendor_id, v.name AS vendor, "
                       "v.rating AS vendor_rating, w.total_amt AS value, w.date FROM work_orders w "
                       "LEFT JOIN vendors v ON v.id = w.vendor_id WHERE w.project_id = :p AND w.deleted_at IS NULL "
                       "ORDER BY w.id", p=project_id)

    def bills(self, project_id: str) -> list[dict]:
        return self._q("SELECT id AS bill_id, woitem_id AS wo_id, cat_head_id AS head, date, basic AS gross, ret_amt "
                       "AS retention, status FROM ra_bills WHERE project_id = :p AND deleted_at IS NULL "
                       "ORDER BY date, id", p=project_id)

    def head_outcomes(self) -> list[dict]:
        """Final cost vs budget by head for completed projects (the overrun memory)."""
        return self._q("SELECT project_id, head_id AS head, budget, final_cost FROM pi_head_outcomes ORDER BY project_id, head_id")

    # ------------------------------------------------------------------ schedule
    def schedule(self, project_id: str) -> list[dict]:
        rows = self._q("SELECT schedule_task_id AS task_id, name, cat_head_id AS head, tower, start_date, end_date, duration, "
                       "opt_duration, pes_duration, actual_pct, predecessors FROM schedule_task_versions "
                       "WHERE project_id = :p AND deleted_at IS NULL ORDER BY start_date, schedule_task_id", p=project_id)
        for r in rows:
            r["predecessors"] = json.loads(r["predecessors"] or "[]")
        return rows

    def progress_by_head(self, project_id: str) -> dict[tuple[str, str], float]:
        """Duration-weighted % complete per (head, location)."""
        num, den = defaultdict(float), defaultdict(float)
        for t in self.schedule(project_id):
            k = (t["head"], t["tower"])
            num[k] += t["actual_pct"] * t["duration"]
            den[k] += t["duration"]
        return {k: num[k] / den[k] for k in den if den[k] > 0}

    def activity_history(self) -> list[dict]:
        return self._q("SELECT project_id, activity_type, tower, planned_days, actual_days, monsoon_overlap "
                       "FROM pi_activity_history ORDER BY project_id, tower, activity_type")

    # ------------------------------------------------------------------ external drivers and purchases
    def driver_index(self) -> dict:
        rows = self._q("SELECT month, brent, steel_raw, cement_dem FROM pi_driver_index ORDER BY month")
        return {"months": [r["month"] for r in rows], "brent": [r["brent"] for r in rows],
                "steel_raw": [r["steel_raw"] for r in rows], "cement_dem": [r["cement_dem"] for r in rows]}

    def purchase_rates(self) -> dict:
        """Quantity-weighted monthly purchase rate per material from GRNs: {'months': [...], material: [rate...]}."""
        rows = self._q("SELECT g.month, i.name AS material, SUM(i.qty * i.rate) / SUM(i.qty) AS rate FROM grn_items i "
                       "JOIN grns g ON g.id = i.grn_id WHERE i.deleted_at IS NULL AND g.deleted_at IS NULL "
                       "GROUP BY g.month, i.name ORDER BY g.month")
        months = sorted({r["month"] for r in rows})
        out: dict = {"months": months}
        for r in rows:
            out.setdefault(r["material"], {})[r["month"]] = r["rate"]
        for m in [k for k in out if k != "months"]:
            out[m] = [out[m].get(mo) for mo in months]
        return out

    def material_plan(self, project_id: str) -> dict:
        rows = self._q("SELECT month, material, qty, fixed_share, current_rate, uom FROM pi_material_plan "
                       "WHERE project_id = :p ORDER BY month", p=project_id)
        months = sorted({r["month"] for r in rows})
        mats = sorted({r["material"] for r in rows})
        qty = {m: [0.0] * len(months) for m in mats}
        fixed = {m: [0.0] * len(months) for m in mats}
        rate, uom = {}, {}
        for r in rows:
            i = months.index(r["month"])
            qty[r["material"]][i] = r["qty"]
            fixed[r["material"]][i] = r["fixed_share"]
            rate[r["material"]] = r["current_rate"]
            uom[r["material"]] = r["uom"]
        return {"months": months, "qty": qty, "fixed": fixed, "current_rate": rate, "uom": uom}

    # ------------------------------------------------------------------ sales
    def units(self, project_id: str | None = None) -> list[dict]:
        """Units in the shape pi_engine.sales_drivers expects (x = attribute dict; sold_month; months_observed)."""
        rows = self._q("SELECT u.id, u.project_id, u.tower, u.floor, u.unit_no, u.type, u.area_sft, u.price, u.price_per_sft, "
                       "u.booking_date, u.is_sold, a.facing, a.corner, a.bedroom_width_ft, a.cross_vent, a.view, "
                       "p.launch_date, p.sales_obs_months FROM sales_units u JOIN projects p ON p.id = u.project_id "
                       "LEFT JOIN pi_unit_attributes a ON a.unit_id = u.id WHERE u.deleted_at IS NULL "
                       + ("AND u.project_id = :p " if project_id else "") + "ORDER BY u.id",
                       **({"p": project_id} if project_id else {}))
        groups = defaultdict(list)
        for r in rows:
            groups[(r["project_id"], r["tower"], r["type"])].append(r["price_per_sft"])
        med = {k: median(v) for k, v in groups.items()}
        out = []
        for r in rows:
            launch = date.fromisoformat(r["launch_date"])
            sold = _months_between(launch, date.fromisoformat(r["booking_date"])) if r["booking_date"] else None
            x = {"facing_E": float(r["facing"] == "E"), "facing_N": float(r["facing"] == "N"),
                 "facing_W": float(r["facing"] == "W"), "corner": float(r["corner"] or 0),
                 "bedroom_width": float((r["bedroom_width_ft"] or 11.0) - 11.0), "cross_vent": float(r["cross_vent"] or 0),
                 "view_park": float(r["view"] == "park"), "view_road": float(r["view"] == "road"),
                 "floor_low": float(min(r["floor"], 10)),
                 "rel_price": math.log(r["price_per_sft"] / med[(r["project_id"], r["tower"], r["type"])]),
                 "is_3bhk": float(r["type"] == "3BHK")}
            out.append({"id": r["id"], "project": r["project_id"], "tower": r["tower"], "floor": r["floor"],
                        "unit": r["unit_no"], "typology": r["type"], "facing": r["facing"], "price": r["price"],
                        "area_sft": r["area_sft"], "x": x, "sold_month": sold, "months_observed": r["sales_obs_months"]})
        return out

    # ------------------------------------------------------------------ v4 factor data (45 towers)
    def macro_monthly(self) -> list[dict]:
        """Monthly macro and market series (rates, prices, indices, festival/election flags, rain, news)."""
        return self._q(f"SELECT {', '.join(MACRO_COLUMNS)} FROM pi_macro_monthly ORDER BY month")

    def project_profiles(self) -> dict[str, dict]:
        """{project_id: location, product, contract and sales-policy attributes}."""
        rows = self._q(f"SELECT {', '.join(PROJECT_PROFILE_COLUMNS)} FROM pi_project_profile ORDER BY project_id")
        return {r["project_id"]: r for r in rows}

    def tower_profiles(self) -> list[dict]:
        """One row per tower: layout, prices, construction dates, slip and execution facts."""
        return self._q(f"SELECT {', '.join(TOWER_PROFILE_COLUMNS)} FROM pi_tower_profile ORDER BY project_id, tower")

    def sales_monthly(self, project_id: str | None = None) -> list[dict]:
        """The sales funnel per tower-month on sale (launch until sold out or the data date)."""
        return self._q(f"SELECT {', '.join(SALES_MONTHLY_COLUMNS)} FROM pi_sales_monthly "
                       + ("WHERE project_id = :p " if project_id else "") + "ORDER BY project_id, tower, month",
                       **({"p": project_id} if project_id else {}))

    def head_outcomes_v4(self) -> list[dict]:
        """head_outcomes() plus contract type, escalation clause, vendor rating, design changes, wastage and
        procurement delay per completed project and head."""
        return self._q("SELECT project_id, head_id AS head, budget, final_cost, contract_type, escalation_clause, "
                       "vendor_rating, design_changes, wastage_pct, procurement_delay_days FROM pi_head_outcomes "
                       "ORDER BY project_id, head_id")

    def activity_history_v4(self) -> list[dict]:
        """activity_history() plus labour shortfall, design changes, formwork (None where it does not apply) and
        approval wait per completed project, tower and activity."""
        return self._q("SELECT project_id, activity_type, tower, planned_days, actual_days, monsoon_overlap, "
                       "labour_shortfall_pct, design_changes, formwork, approval_wait_days FROM pi_activity_history "
                       "ORDER BY project_id, tower, activity_type")

    def units_v4(self, project_id: str | None = None) -> list[dict]:
        """units() with x extended by the v4 layout attributes: vastu_entrance_E, vastu_entrance_N, kitchen_se,
        master_sw, balconies, loading_pct. Also adds vastu_entrance and carpet_sft to each unit."""
        rows = self._q("SELECT a.unit_id, a.vastu_entrance, a.kitchen_se, a.master_sw, a.balconies, a.carpet_sft, "
                       "a.loading_pct FROM pi_unit_attributes a JOIN sales_units u ON u.id = a.unit_id "
                       "WHERE u.deleted_at IS NULL" + (" AND u.project_id = :p" if project_id else ""),
                       **({"p": project_id} if project_id else {}))
        extra = {r["unit_id"]: r for r in rows}
        out = []
        for u in self.units(project_id):
            a = extra[u["id"]]
            x = u["x"] | {"vastu_entrance_E": float(a["vastu_entrance"] == "E"),
                          "vastu_entrance_N": float(a["vastu_entrance"] == "N"), "kitchen_se": float(a["kitchen_se"]),
                          "master_sw": float(a["master_sw"]), "balconies": float(a["balconies"]),
                          "loading_pct": float(a["loading_pct"])}
            out.append(u | {"x": x, "vastu_entrance": a["vastu_entrance"], "carpet_sft": a["carpet_sft"]})
        return out

    # ------------------------------------------------------------------ knowledge
    def cases(self) -> list[dict]:
        rows = self._q("SELECT id, project_id, month, kind, action, outcome, outcome_unit, takeaway, features_json FROM pi_cases ORDER BY id")
        return [{"id": r["id"], "project": r["project_id"], "month": r["month"], "kind": r["kind"], "action": r["action"],
                 "outcome": r["outcome"], "unit": r["outcome_unit"], "takeaway": r["takeaway"],
                 "features": json.loads(r["features_json"])} for r in rows]

    def decision_log(self, project_id: str | None = None) -> list[dict]:
        return self._q("SELECT id, project_id, month, kind, decision, owner, outcome_text FROM pi_decision_log "
                       + ("WHERE project_id = :p " if project_id else "") + "ORDER BY project_id, month",
                       **({"p": project_id} if project_id else {}))

    @cached_property
    def table_names(self) -> list[str]:
        from sqlalchemy import inspect
        return sorted(inspect(self.engine).get_table_names())
