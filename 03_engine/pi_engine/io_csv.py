"""Load the canonical CSV layout (identical tables/columns to PostgreSQL) into in-memory indexes.

In production the same loaders read from PostgreSQL; the analytics code never touches source-system
formats (Excel, Tally XML, XER...). Those are handled by ingestion adapters that write canonical rows.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

from .units import MaterialProps, convert


def _rows(d: Path, table: str) -> list[dict]:
    path = d / f"{table}.csv"
    if not path.exists():
        return []
    with path.open(encoding="utf-8", newline="") as f:
        return [{k: (v if v != "" else None) for k, v in r.items()} for r in csv.DictReader(f)]


def _date(s: str | None) -> date | None:
    return date.fromisoformat(s) if s else None


def _f(s: str | None) -> float | None:
    return float(s) if s not in (None, "") else None


@dataclass
class Dataset:
    projects: dict[str, dict] = field(default_factory=dict)
    pid2code: dict[str, str] = field(default_factory=dict)
    materials: dict[str, dict] = field(default_factory=dict)
    mid2code: dict[str, str] = field(default_factory=dict)
    parties: dict[str, str] = field(default_factory=dict)
    cost_codes: list[str] = field(default_factory=list)
    cost_code_names: dict[str, str] = field(default_factory=dict)
    budgets: dict[str, dict] = field(default_factory=dict)
    boq: dict[str, dict[str, float]] = field(default_factory=dict)
    cost_txns: dict[str, list[tuple[date, str, float]]] = field(default_factory=dict)
    progress_codes: dict[str, dict[str, list[tuple[date, float]]]] = field(default_factory=dict)
    progress_acts: dict[str, dict[str, list[tuple[date, float]]]] = field(default_factory=dict)
    material_txns: dict[str, list[dict]] = field(default_factory=dict)
    outcomes: dict[str, dict] = field(default_factory=dict)
    schedules: dict[str, dict] = field(default_factory=dict)
    price_index: dict[str, dict[date, float]] = field(default_factory=dict)

    def completed(self) -> list[str]:
        return sorted(c for c, p in self.projects.items() if p["status"] == "completed" and c in self.outcomes)

    def attrs(self, code: str) -> dict:
        p = self.projects[code]
        return {k: p[k] for k in ("project_type", "quality_grade", "built_up_area_sqft", "floors_above_ground",
                                  "location_zone", "structural_system", "contract_scope")}


def load_dataset(directory: str | Path) -> Dataset:
    d = Path(directory)
    ds = Dataset()
    for r in _rows(d, "proj.project"):
        r["floors_above_ground"] = int(r["floors_above_ground"])
        r["built_up_area_sqft"] = float(r["built_up_area_sqft"])
        r["start_date"], r["planned_finish_date"] = _date(r["start_date"]), _date(r["planned_finish_date"])
        ds.projects[r["project_code"]] = r
        ds.pid2code[r["project_id"]] = r["project_code"]
    for r in _rows(d, "ref.material"):
        r["spec"] = json.loads(r["spec"] or "{}")
        r["props"] = MaterialProps(_f(r["kg_per_bag"]), _f(r["kg_per_m"]), _f(r["density_t_per_m3"]))
        ds.materials[r["material_code"]] = r
        ds.mid2code[r["material_id"]] = r["material_code"]
    ds.parties = {r["party_id"]: r["party_code"] for r in _rows(d, "core.party")}
    cc_rows = sorted(_rows(d, "ref.cost_code"), key=lambda r: int(r["sort_order"]))
    ds.cost_codes = [r["cost_code"] for r in cc_rows]
    ds.cost_code_names = {r["cost_code"]: r["name"] for r in cc_rows}
    bv = {r["budget_version_id"]: r for r in _rows(d, "proj.budget_version")}
    for r in bv.values():
        code = ds.pid2code[r["project_id"]]
        ds.budgets[code] = {"version_id": r["budget_version_id"], "total": float(r["total_inr"]),
                            "contingency": float(r["contingency_inr"]), "lines": {}, "phasing": {}}
    for r in _rows(d, "proj.budget_line"):
        code = ds.pid2code[bv[r["budget_version_id"]]["project_id"]]
        ds.budgets[code]["lines"][r["cost_code"]] = float(r["amount_inr"])
    for r in _rows(d, "proj.budget_phasing"):
        code = ds.pid2code[bv[r["budget_version_id"]]["project_id"]]
        ds.budgets[code]["phasing"].setdefault(r["cost_code"], []).append((_date(r["period_end"]), float(r["planned_cum_pct"])))
    for b in ds.budgets.values():
        for series in b["phasing"].values():
            series.sort()
    for r in _rows(d, "proj.boq_item"):
        code = ds.pid2code[r["project_id"]]
        acts = ds.boq.setdefault(code, {})
        acts[r["activity_code"]] = acts.get(r["activity_code"], 0.0) + float(r["quantity"])
    for r in _rows(d, "proj.cost_txn"):
        ds.cost_txns.setdefault(ds.pid2code[r["project_id"]], []).append((_date(r["txn_date"]), r["cost_code"], float(r["amount_inr"])))
    for r in _rows(d, "proj.progress_measurement"):
        code = ds.pid2code[r["project_id"]]
        if r["activity_code"]:
            ds.progress_acts.setdefault(code, {}).setdefault(r["activity_code"], []).append((_date(r["as_of"]), float(r["measured_qty"])))
        else:
            ds.progress_codes.setdefault(code, {}).setdefault(r["cost_code"], []).append((_date(r["as_of"]), float(r["pct_complete"])))
    for series_by in (ds.progress_acts, ds.progress_codes):
        for per_project in series_by.values():
            for series in per_project.values():
                series.sort()
    for r in _rows(d, "proj.material_txn"):
        code = ds.pid2code[r["project_id"]]
        mat = ds.materials[ds.mid2code[r["material_id"]]]
        qty_src = float(r["qty"])
        qty = convert(qty_src, r["uom_code"], mat["base_uom"], mat["props"]) if r["uom_code"] != mat["base_uom"] else qty_src
        rate = _f(r["rate_inr"])
        ds.material_txns.setdefault(code, []).append({
            "txn_id": r["txn_id"], "material": mat["material_code"], "txn_type": r["txn_type"], "txn_date": _date(r["txn_date"]),
            "qty": qty, "rate": (rate * qty_src / qty) if (rate is not None and qty) else rate,
            "supplier": ds.parties.get(r["party_id"]) if r["party_id"] else None, "doc_no": r["doc_no"]})
    for r in _rows(d, "snap.project_outcome"):
        ds.outcomes[ds.pid2code[r["project_id"]]] = {"final_cost": float(r["final_cost_inr"]),
                                                     "actual_finish": _date(r["actual_finish_date"]),
                                                     "final_duration_months": float(r["final_duration_months"])}
    sv = {r["schedule_version_id"]: r for r in _rows(d, "proj.schedule_version")}
    for r in sv.values():
        ds.schedules[ds.pid2code[r["project_id"]]] = {"version_id": r["schedule_version_id"], "version_code": r["version_code"],
                                                      "data_date": _date(r["data_date"]), "activities": [], "deps": []}
    for r in _rows(d, "proj.schedule_activity"):
        ds.schedules[ds.pid2code[sv[r["schedule_version_id"]]["project_id"]]]["activities"].append(r)
    for r in _rows(d, "proj.activity_dependency"):
        ds.schedules[ds.pid2code[sv[r["schedule_version_id"]]["project_id"]]]["deps"].append(r)
    for r in _rows(d, "ref.price_index"):
        ds.price_index.setdefault(r["index_code"], {})[_date(r["period"])] = float(r["value"])
    return ds
