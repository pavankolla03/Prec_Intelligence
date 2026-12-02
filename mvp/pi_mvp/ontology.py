"""Auto-Ontology-lite: profile a database deterministically, then draft a semantic layer for experts to certify.

Idea credit: NVIDIA Auto Ontology (third_party/auto-ontology, Apache-2.0) answers "what does it mean, where is it,
what is connected, how do I calculate it, should I use it" with concepts (terms with descriptions and synonyms),
mappings (term -> table.column), relationships (joins confirmed against the data), metrics (reviewed SQL) and
certification. We reproduce that structure at small scale, with our own code and prompts:

  1. profile_schema(db_url), deterministic SQL only:
       - per table: columns and types, row count, null rates on a sample of rows, distinct counts;
       - candidate keys: columns that are unique and never null (and, when a table has none, the smallest unique
         combinations of two or three columns);
       - foreign-key candidates: every *_id column is tested against the id column of every other table. A link is
         kept when at least 90% of its distinct values are found there (Auto Ontology's containment threshold, which
         tolerates a few orphaned rows); the best link per column is ranked by name affinity, then containment.
     No data values leave this function, only counts and rates.
  2. draft_semantic_layer(profile, llm=None):
       - offline: naming heuristics plus a built-in construction glossary for the known tables (budget, work order,
         RA bill, GRN, unit, case ...), relationships from the confirmed foreign-key candidates, and metric SQL from
         templates whose columns exist;
       - with an LLM: one json_mode call per batch of tables, given the profile only (never data values). Its
         concepts must map to real columns, its relationships must match a confirmed candidate, and its metric SQL
         must be one read-only SELECT over profiled tables; anything else is dropped. A batch with an invalid reply
         falls back to the offline draft.
     The result is always {"status": "draft", ..., "certification": "pending"}: a person certifies it.
  3. save_draft(layer, settings) writes var_dir / "semantic_layer.draft.json".
"""
from __future__ import annotations

import json
import re
from itertools import combinations
from math import prod
from pathlib import Path
from typing import Any, Callable

from sqlalchemy import inspect, text
from sqlalchemy.engine import Connection, Engine

from pi_mvp.scenario_parser import llm_json

MIN_CONTAINMENT = 0.9
SAMPLE_ROWS = 1000
LLM_BATCH_TABLES = 4
_SKIP_COLUMNS = {"updated_at", "deleted_at", "created_at"}
_SUM_WORDS = ("amount", "amt", "value", "cost", "budget", "qty", "quantity", "price", "basic", "total")
_FORBIDDEN_SQL = re.compile(r"\b(?:insert|update|delete|drop|alter|create|attach|detach|pragma|replace|grant|"
                            r"truncate|vacuum|copy)\b", re.I)

TABLE_GLOSSARY: list[tuple[str, str, str, list[str]]] = [        # (name pattern, term, description, synonyms)
    ("budget", "Budget line", "An approved budget amount for one cost head at one location (tower) of a project.",
     ["budget", "cost plan", "BOQ budget", "estimate"]),
    ("work_order", "Work order", "A contract awarded to a vendor for a cost head at a location; its value is the "
     "committed cost.", ["WO", "contract", "award", "commitment"]),
    ("bill", "RA bill", "A running-account bill raised by a contractor against a work order, with its gross amount "
     "and retention.", ["running account bill", "contractor bill", "RA", "measurement bill"]),
    ("grn_item", "GRN line", "One material line of a goods receipt note: material, quantity, rate and amount.",
     ["material receipt line", "purchase line", "GRN item"]),
    ("grn", "Goods receipt (GRN)", "A goods receipt note: material delivered to site by a vendor in a month.",
     ["GRN", "material receipt", "delivery note", "MRN"]),
    ("unit_attribute", "Unit attributes", "Design attributes of a flat: facing, corner, bedroom width, "
     "cross-ventilation and view.", ["flat features", "orientation", "unit features"]),
    ("project_profile", "Project profile", "Location, product, contract and approval attributes of a project, used "
     "to explain its sales, cost and schedule.", ["project attributes", "micro-market profile"]),
    ("tower_profile", "Tower profile", "Design, launch, price and schedule attributes of one tower.",
     ["tower attributes", "block profile"]),
    ("sales_monthly", "Tower sales month", "Leads, site visits, bookings, cancellations, discount and marketing "
     "spend of one tower in one month.", ["sales funnel", "monthly bookings"]),
    ("macro_monthly", "Macro month", "Monthly market drivers: interest rates, price indices, wages, festivals, "
     "monsoon and news indices.", ["macro drivers", "market indicators"]),
    ("unit", "Unit (flat)", "A saleable flat with its tower, floor, typology, area, price and booking status.",
     ["flat", "apartment", "inventory"]),
    ("case", "Case", "A past episode: the situation at onset, the action taken, the measured outcome and the "
     "takeaway.", ["episode", "precedent", "past situation"]),
    ("decision", "Decision", "A logged management decision with the owner role and the outcome observed later.",
     ["decision log", "management decision"]),
    ("project", "Project", "A real-estate project with its budget, dates, status and target handover.",
     ["site", "job", "development"]),
    ("vendor", "Vendor", "A contractor or supplier with its trade and performance rating.",
     ["contractor", "supplier", "subcontractor", "agency"]),
    ("schedule", "Schedule task", "A programme activity with planned dates, optimistic, most likely and pessimistic "
     "durations, progress and predecessors.", ["activity", "programme task"]),
    ("driver_index", "Cost driver index", "Monthly external cost drivers: Brent crude, a steel raw-material index "
     "and a cement demand index.", ["commodity index", "market index"]),
    ("material_plan", "Material plan", "Planned monthly quantities of each material still to be bought, the share "
     "already fixed and the current rate.", ["procurement plan", "material schedule"]),
    ("head_outcome", "Head outcome", "Final cost against budget for each cost head of a completed project.",
     ["final cost by head", "overrun history"]),
    ("activity_history", "Activity history", "Planned against actual durations of activity types on completed "
     "projects, with monsoon overlap.", ["slip history", "planned vs actual"]),
]

# "table.column" (checked first) or "column" -> (term, description, synonyms)
COLUMN_GLOSSARY: dict[str, tuple[str, str, list[str]]] = {
    "total_amt": ("Work order value", "The awarded value of a work order (committed cost).",
                  ["WO value", "contract value", "committed amount"]),
    "basic": ("Bill gross amount", "Gross value of work billed, before retention and taxes.",
              ["gross bill", "billed value"]),
    "total": ("Bill total", "Bill value including taxes.", ["bill amount"]),
    "ret_amt": ("Retention", "Amount held back from a contractor bill until the defects period ends.",
                ["retention money"]),
    "budget": ("Budget amount", "Approved budget in rupees.", ["sanctioned amount"]),
    "final_cost": ("Final cost", "Actual final cost on a completed project.", ["actual cost", "outturn cost"]),
    "qty": ("Quantity", "Quantity in the line's unit of measure.", ["qty"]),
    "rate": ("Purchase rate", "Price paid per unit of material.", ["unit rate", "basic rate"]),
    "amount": ("Line amount", "Quantity times rate.", ["line value"]),
    "price": ("Unit price", "Agreement value of a flat.", ["ticket size", "sale value", "agreement value"]),
    "price_per_sft": ("Price per sq ft", "Price divided by saleable area.", ["PSF", "rate per sft", "base rate"]),
    "area_sft": ("Saleable area", "Saleable area of a flat in square feet.", ["super built-up area", "SBA"]),
    "booking_date": ("Booking date", "Date the flat was booked.", ["sale date"]),
    "is_sold": ("Sold flag", "1 when the flat is booked.", ["booked"]),
    "sales_units.type": ("Typology", "Flat configuration, such as 2BHK or 3BHK.", ["BHK", "configuration"]),
    "head_id": ("Cost head", "Budget head (package) such as foundation, structure, MEP or finishes.",
                ["budget head", "package", "cost code"]),
    "cat_head_id": ("Cost head", "Budget head (package) such as foundation, structure, MEP or finishes.",
                    ["budget head", "package", "cost code"]),
    "location": ("Tower", "The tower or block the record belongs to.", ["block", "wing"]),
    "tower": ("Tower", "The tower or block the record belongs to.", ["block", "wing"]),
    "rating": ("Vendor rating", "Performance rating of a vendor (higher is better).", ["vendor score"]),
    "trade": ("Trade", "The vendor's trade, such as civil or masonry.", ["discipline"]),
    "actual_pct": ("Physical progress", "Share of the task physically complete (0 to 1).", ["% complete"]),
    "duration": ("Planned duration", "Most likely duration of the task in days.", ["most likely duration"]),
    "opt_duration": ("Optimistic duration", "Shortest credible duration of the task in days.", ["best case"]),
    "pes_duration": ("Pessimistic duration", "Longest credible duration of the task in days.", ["worst case"]),
    "planned_days": ("Planned days", "Planned duration of the activity in days.", ["planned duration"]),
    "actual_days": ("Actual days", "Actual duration of the activity in days.", ["actual duration"]),
    "monsoon_overlap": ("Monsoon overlap", "1 when the activity ran through the monsoon.", ["rainy season"]),
    "activity_type": ("Activity type", "Activity family: foundation, slab cycles, masonry, MEP, lifts or finishes.",
                      ["activity family"]),
    "kind": ("Situation kind", "Type of situation: steel spike, slab-cycle slip or sales slowdown.",
             ["pattern", "issue type"]),
    "action": ("Action taken", "What the team did in response to the situation.", ["response", "intervention"]),
    "outcome": ("Outcome", "Measured result six months after the action, in the outcome unit.", ["result", "impact"]),
    "takeaway": ("Takeaway", "The lesson recorded by the consultant.", ["lesson", "learning"]),
    "decision": ("Decision", "The decision taken.", ["action"]),
    "outcome_text": ("Outcome note", "The outcome and lesson recorded after the decision.", ["result note"]),
    "owner": ("Decision owner", "The role that took the decision.", ["owner role"]),
    "brent": ("Brent index", "Brent crude price (USD per barrel).", ["crude", "oil price"]),
    "steel_raw": ("Steel raw-material index", "Index of steel raw materials (iron ore, coking coal).",
                  ["steel inputs"]),
    "cement_dem": ("Cement demand index", "Index of cement demand.", ["cement index"]),
    "fixed_share": ("Share already fixed", "Share of the month's quantity already bought or rate-locked.",
                    ["locked share", "hedged share"]),
    "current_rate": ("Current rate", "Latest purchase rate for the material.", ["prevailing rate"]),
    "grn_items.name": ("Material", "Material name, such as steel, cement, bitumen or diesel.", ["item"]),
    "material": ("Material", "Material name, such as steel, cement, bitumen or diesel.", ["item"]),
    "uom": ("Unit of measure", "Unit of measure (MT, bag, litre).", ["UoM"]),
    "floor": ("Floor", "Floor number.", ["level", "storey"]),
    "month": ("Month", "Calendar month (YYYY-MM).", ["period"]),
    "data_date": ("Data date", "The date the project's figures are reported to.", ["status date", "cut-off date"]),
    "target_handover": ("Target handover", "The committed handover date.", ["possession date"]),
    "launch_date": ("Launch date", "Date sales were launched.", ["sales launch"]),
    "facing": ("Facing", "Direction the main door faces (E, N, W, S).", ["orientation"]),
    "corner": ("Corner unit", "1 for a corner flat.", ["corner flat"]),
    "bedroom_width_ft": ("Bedroom width", "Width of the main bedroom in feet.", ["bedroom size"]),
    "cross_vent": ("Cross-ventilation", "1 when the flat has cross-ventilation.", ["through ventilation"]),
    "view": ("View", "What the flat looks onto (park, road, inner).", ["outlook"]),
}

# (name, definition, SQL; {live:<alias>} adds the soft-delete filter when the table has deleted_at, required columns)
_METRIC_TEMPLATES: list[tuple[str, str, str, list[str]]] = [
    ("Budget by head", "Approved budget per project and cost head.",
     "SELECT project_id, head_id, SUM(budget) AS budget FROM budget_items{live} GROUP BY project_id, head_id",
     ["budget_items.project_id", "budget_items.head_id", "budget_items.budget"]),
    ("Committed value by head", "Awarded work-order value per project and cost head.",
     "SELECT project_id, cat_head_id AS head_id, SUM(total_amt) AS committed FROM work_orders{live} "
     "GROUP BY project_id, cat_head_id",
     ["work_orders.project_id", "work_orders.cat_head_id", "work_orders.total_amt"]),
    ("Billed gross by head", "Gross RA-bill value per project and cost head.",
     "SELECT project_id, cat_head_id AS head_id, SUM(basic) AS billed FROM ra_bills{live} "
     "GROUP BY project_id, cat_head_id", ["ra_bills.project_id", "ra_bills.cat_head_id", "ra_bills.basic"]),
    ("Retention held", "Retention deducted from contractor bills, per project.",
     "SELECT project_id, SUM(ret_amt) AS retention FROM ra_bills{live} GROUP BY project_id",
     ["ra_bills.project_id", "ra_bills.ret_amt"]),
    ("Weighted purchase rate", "Quantity-weighted purchase rate per material and month, from GRN lines.",
     "SELECT g.month, i.name AS material, SUM(i.qty * i.rate) / SUM(i.qty) AS rate FROM grn_items i "
     "JOIN grns g ON g.id = i.grn_id GROUP BY g.month, i.name",
     ["grn_items.name", "grn_items.qty", "grn_items.rate", "grn_items.grn_id", "grns.id", "grns.month"]),
    ("Sold share", "Share of units booked, per project and tower.",
     "SELECT project_id, tower, AVG(is_sold) AS sold_share, COUNT(*) AS units FROM sales_units{live} "
     "GROUP BY project_id, tower", ["sales_units.project_id", "sales_units.tower", "sales_units.is_sold"]),
    ("Average price per sq ft", "Mean price per square foot, per project and typology.",
     "SELECT project_id, type, AVG(price_per_sft) AS avg_psf FROM sales_units{live} GROUP BY project_id, type",
     ["sales_units.project_id", "sales_units.type", "sales_units.price_per_sft"]),
    ("Head overrun ratio", "Final cost over budget, minus one, per cost head across completed projects.",
     "SELECT head_id, SUM(final_cost) / SUM(budget) - 1 AS overrun FROM pi_head_outcomes GROUP BY head_id",
     ["pi_head_outcomes.head_id", "pi_head_outcomes.final_cost", "pi_head_outcomes.budget"]),
    ("Activity slip ratio", "Mean of actual over planned days, per activity type on completed projects.",
     "SELECT activity_type, AVG(actual_days / planned_days) AS slip_ratio, COUNT(*) AS n FROM pi_activity_history "
     "GROUP BY activity_type", ["pi_activity_history.activity_type", "pi_activity_history.actual_days",
                                "pi_activity_history.planned_days"]),
    ("Case outcome by action", "Number of cases and mean outcome, per situation kind and action.",
     "SELECT kind, action, COUNT(*) AS n, AVG(outcome) AS mean_outcome FROM pi_cases GROUP BY kind, action",
     ["pi_cases.kind", "pi_cases.action", "pi_cases.outcome"]),
]


# ================================================================================================ profiling
def _engine(db_url: str) -> Engine:
    from pi_mvp.data.repository import read_only_engine
    return read_only_engine(db_url)                    # read-only at the driver / session level


def _type_name(sa_type: Any) -> str:
    try:
        py = sa_type.python_type
    except NotImplementedError:
        return str(sa_type).lower()
    return {int: "integer", float: "real", str: "text", bool: "boolean"}.get(py, py.__name__.lower())


def _keyable(name: str, typ: str) -> bool:
    return typ in ("text", "integer", "date", "datetime") and not name.endswith(("_at", "_json"))


def _column_stats(conn: Connection, q: Callable[[str], str], table: str, cols: list[str]) -> tuple[int, dict, dict]:
    """Row count, non-null count and distinct count per column (full table)."""
    parts = ["COUNT(*)"] + [f"COUNT({q(c)})" for c in cols] + [f"COUNT(DISTINCT {q(c)})" for c in cols]
    row = conn.execute(text(f"SELECT {', '.join(parts)} FROM {q(table)}")).fetchone()
    k = len(cols)
    return int(row[0]), {c: int(row[1 + i]) for i, c in enumerate(cols)}, \
        {c: int(row[1 + k + i]) for i, c in enumerate(cols)}


def _null_rates(conn: Connection, q: Callable[[str], str], table: str, cols: list[str], limit: int) -> tuple[int, dict]:
    """Share of nulls per column in the first `limit` rows (the sample)."""
    sub = f"SELECT {', '.join(q(c) for c in cols)} FROM {q(table)} LIMIT {int(limit)}"
    parts = ["COUNT(*)"] + [f"SUM(CASE WHEN {q(c)} IS NULL THEN 1 ELSE 0 END)" for c in cols]
    row = conn.execute(text(f"SELECT {', '.join(parts)} FROM ({sub}) s")).fetchone()
    n = int(row[0])
    return n, {c: round(int(row[1 + i] or 0) / n, 4) if n else 0.0 for i, c in enumerate(cols)}


def _date_like(name: str) -> bool:
    return "date" in name.lower() or name.lower() == "month"


def _single_keys(cols: dict[str, str], n: int, nonnull: dict, distinct: dict, pk: list[str]) -> list[list[str]]:
    """Unique, never-null columns. Dates count only when declared as the primary key (else they are coincidence)."""
    keys = [c for c, t in cols.items() if n and nonnull[c] == n and distinct[c] == n and _keyable(c, t)
            and (c in pk or not _date_like(c))]
    return [[c] for c in sorted(keys, key=lambda c: (c != "id", not c.endswith("_id"), list(cols).index(c)))]


def _composite_keys(conn: Connection, q: Callable[[str], str], table: str, cols: dict[str, str], n: int,
                    nonnull: dict, distinct: dict, limit: int = 2) -> list[list[str]]:
    """The smallest unique, non-null combinations of 2-3 columns (only for tables without a single-column key)."""
    pool = [c for c, t in cols.items() if _keyable(c, t) and nonnull[c] == n and distinct[c] > 1][:6]
    found: list[list[str]] = []
    for size in (2, 3):
        for combo in combinations(pool, size):
            if len(found) >= limit or any(set(f) <= set(combo) for f in found) \
                    or prod(distinct[c] for c in combo) < n:
                continue
            sql = f"SELECT COUNT(*) FROM (SELECT DISTINCT {', '.join(q(c) for c in combo)} FROM {q(table)}) s"
            if int(conn.execute(text(sql)).scalar()) == n:
                found.append(list(combo))
    return found


def name_affinity(column: str, table: str) -> int:
    """How well a *_id column's stem names a table: 3 exact, 2 a word of it, 1 its initials or a prefix, 0 none."""
    stem = column[:-3].lower() if column.endswith("_id") else column.lower()
    words = [w for w in table.lower().split("_") if w]
    singular = [w[:-1] if w.endswith("s") else w for w in words]
    if stem in ("_".join(singular), table.lower()):
        return 3
    if stem in singular or stem in words:
        return 2
    initials = "".join(w[0] for w in words)
    if (len(initials) >= 2 and stem.startswith(initials)) or any(len(w) >= 3 and stem.startswith(w) for w in singular):
        return 1
    return 0


def _containment(conn: Connection, q: Callable[[str], str], table: str, col: str, target: str, tcol: str) -> int:
    sql = (f"SELECT COUNT(DISTINCT {q(col)}) FROM {q(table)} WHERE {q(col)} IN "
           f"(SELECT {q(tcol)} FROM {q(target)})")
    return int(conn.execute(text(sql)).scalar())


def _fk_candidates(conn: Connection, q: Callable[[str], str], tables: dict[str, dict]) -> dict[str, list[dict]]:
    """table -> FK candidates: *_id columns whose distinct values are >= 90% contained in another table's id."""
    targets = [t for t, info in tables.items() if ["id"] in info["candidate_keys"]]
    out: dict[str, list[dict]] = {}
    for table, info in tables.items():
        cands = []
        for col, typ in info["types"].items():
            n_distinct = info["distinct"][col]
            if not col.endswith("_id") or n_distinct == 0:
                continue
            for target in (t for t in targets if t != table and tables[t]["types"]["id"] == typ):
                matched = _containment(conn, q, table, col, target, "id")
                if matched / n_distinct >= MIN_CONTAINMENT:
                    cands.append({"column": col, "references": f"{target}.id", "matched": matched,
                                  "distinct": n_distinct, "containment": round(matched / n_distinct, 4),
                                  "name_match": name_affinity(col, target),
                                  "cardinality": "one-to-one" if n_distinct == info["nonnull"][col] else "many-to-one",
                                  "declared": (col, target) in info["declared"]})
        out[table] = sorted(cands, key=lambda c: (c["column"], -c["declared"], -c["name_match"], -c["containment"],
                                                  c["references"]))
    return out


def _role(col: str, typ: str, distinct: int, n: int, is_key: bool, is_fk: bool) -> str:
    """A coarse column role used for drafting: key, foreign_key, identifier, timestamp, date, json, flag, measure,
    category or attribute."""
    name = col.lower()
    checks = [(is_key, "key"), (is_fk, "foreign_key"), (name.endswith("_id"), "identifier"),
              (name.endswith("_at") or typ == "datetime", "timestamp"),
              ("date" in name or name == "month" or typ == "date", "date"), (name.endswith("_json"), "json"),
              (typ in ("integer", "real", "boolean") and distinct <= 2, "flag"),
              (typ == "real" or (typ == "integer" and distinct > 20), "measure"),
              (typ == "text" and distinct <= 20 and distinct < n, "category")]
    return next((role for cond, role in checks if cond), "attribute")


def _profile_table(conn: Connection, q: Callable[[str], str], insp: Any, table: str, sample_rows: int) -> dict:
    described = insp.get_columns(table)
    cols = {c["name"]: _type_name(c["type"]) for c in described}
    nullable = {c["name"]: bool(c.get("nullable", True)) for c in described}
    n, nonnull, distinct = _column_stats(conn, q, table, list(cols))
    sampled, rates = _null_rates(conn, q, table, list(cols), sample_rows)
    pk = list(insp.get_pk_constraint(table).get("constrained_columns") or [])
    keys = _single_keys(cols, n, nonnull, distinct, pk) or _composite_keys(conn, q, table, cols, n, nonnull, distinct)
    declared = {(fk["constrained_columns"][0], fk["referred_table"]) for fk in insp.get_foreign_keys(table)
                if len(fk.get("constrained_columns") or []) == 1}
    return {"name": table, "row_count": n, "sample_rows": sampled,
            "primary_key": pk, "candidate_keys": keys, "types": cols, "nullable": nullable, "nonnull": nonnull,
            "distinct": distinct,
            "null_rates": rates, "declared": declared}


def _public_table(info: dict, fks: list[dict]) -> dict:
    fk_cols = {f["column"] for f in fks}
    single = [k[0] for k in info["candidate_keys"] if len(k) == 1]
    columns = [{"name": c, "type": t, "nullable": info["nullable"][c], "null_rate": info["null_rates"][c],
                "distinct": info["distinct"][c],
                "role": _role(c, t, info["distinct"][c], info["row_count"], c == "id" and c in single, c in fk_cols)}
               for c, t in info["types"].items()]
    return {"name": info["name"], "row_count": info["row_count"], "sample_rows": info["sample_rows"],
            "primary_key": info["primary_key"], "columns": columns, "candidate_keys": info["candidate_keys"],
            "foreign_keys": fks}


def _relationships(fks: dict[str, list[dict]]) -> list[dict]:
    """The best candidate per column (declared first, then name affinity, then containment)."""
    rels = []
    for table, cands in fks.items():
        for col in dict.fromkeys(c["column"] for c in cands):
            best = next(c for c in cands if c["column"] == col)
            rels.append({"from": f"{table}.{col}", "to": best["references"], "cardinality": best["cardinality"],
                         "containment": best["containment"], "name_match": best["name_match"],
                         "basis": "declared key" if best["declared"] else "inclusion test"})
    return rels


def profile_schema(db_url: str, sample_rows: int = SAMPLE_ROWS) -> dict:
    """Deterministic profile of every table: columns, types, row counts, sampled null rates, candidate keys and
    FK candidates. Read-only; returns counts and rates only, never data values."""
    engine = _engine(db_url)
    try:
        insp = inspect(engine)
        q = engine.dialect.identifier_preparer.quote
        with engine.connect() as conn:
            infos = {t: _profile_table(conn, q, insp, t, sample_rows) for t in sorted(insp.get_table_names())}
            fks = _fk_candidates(conn, q, infos)
    finally:
        engine.dispose()
    tables = [_public_table(infos[t], fks[t]) for t in infos]
    return {"dialect": engine.dialect.name, "sample_rows": sample_rows, "min_containment": MIN_CONTAINMENT,
            "tables": tables, "relationships": _relationships(fks)}


# ================================================================================================ drafting (offline)
def _humanise(name: str) -> str:
    words = {"amt": "amount", "ret": "retention", "qty": "quantity", "pct": "percent", "sft": "sq ft",
             "dem": "demand", "opt": "optimistic", "pes": "pessimistic", "obs": "observed", "cat": "category",
             "uom": "unit of measure", "no": "number", "pi": ""}
    parts = [words.get(p, p) for p in name.lower().split("_")]
    return " ".join(p for p in parts if p).capitalize()


def _entity(table: str) -> tuple[str, str, list[str], str]:
    """(term, description, synonyms, source) for a table, from the glossary or its name."""
    for pattern, term, desc, syn in TABLE_GLOSSARY:
        if pattern in table.lower():
            return term, desc, list(syn), "glossary"
    term = _humanise(table)
    term = term[:-1] if term.endswith("s") and not term.endswith("ss") else term
    return term, f"One {term.lower()} record (table {table}).", [table], "heuristic"


def _anchor(t: dict) -> str:
    keys = t["candidate_keys"]
    return keys[0][0] if keys else t["columns"][0]["name"]


def _column_concept(t: dict, col: dict, entity: str) -> dict | None:
    hit = COLUMN_GLOSSARY.get(f"{t['name']}.{col['name']}") or COLUMN_GLOSSARY.get(col["name"])
    if hit:
        term, desc, syn = hit
        return {"term": term, "description": desc, "synonyms": list(syn), "maps_to": f"{t['name']}.{col['name']}",
                "kind": col["role"], "source": "glossary", "_entity": entity}
    if col["name"] in _SKIP_COLUMNS or col["role"] in ("key", "foreign_key", "identifier", "timestamp", "json"):
        return None
    term = _humanise(col["name"])
    return {"term": term, "description": f"{term} of the {entity.lower()} ({col['role']}, {col['type']}).",
            "synonyms": [col["name"]], "maps_to": f"{t['name']}.{col['name']}", "kind": col["role"],
            "source": "heuristic", "_entity": entity}


def _qualify(concepts: list[dict]) -> list[dict]:
    """Make terms unique: a column term used in several tables gets its entity in brackets."""
    counts: dict[str, int] = {}
    for c in concepts:
        counts[c["term"].lower()] = counts.get(c["term"].lower(), 0) + 1
    for c in concepts:
        entity = c.pop("_entity", None)
        if counts[c["term"].lower()] > 1 and entity and c["kind"] != "entity":
            c["term"] = f"{c['term']} ({entity})"
    return concepts


def _offline_concepts(tables: list[dict]) -> list[dict]:
    concepts = []
    for t in tables:
        term, desc, syn, source = _entity(t["name"])
        concepts.append({"term": term, "description": desc, "synonyms": syn, "maps_to": f"{t['name']}.{_anchor(t)}",
                         "kind": "entity", "source": source})
        concepts += [c for col in t["columns"] if (c := _column_concept(t, col, term)) is not None]
    return concepts


def _relationship_entries(profile: dict) -> list[dict]:
    names = {t["name"]: _entity(t["name"])[0] for t in profile["tables"]}
    out = []
    for r in profile["relationships"]:
        src, dst = r["from"].split(".")[0], r["to"].split(".")[0]
        verb = "one" if r["cardinality"] == "many-to-one" else "exactly one"
        out.append(r | {"description": f"Each {names[src].lower()} refers to {verb} {names[dst].lower()} "
                                       f"({r['from']} = {r['to']}).", "source": "profile"})
    return out


def _columns_of(profile: dict) -> dict[str, set[str]]:
    return {t["name"]: {c["name"] for c in t["columns"]} for t in profile["tables"]}


def _template_metrics(profile: dict) -> list[dict]:
    cols = _columns_of(profile)
    out = []
    for name, definition, sql, needs in _METRIC_TEMPLATES:
        if not all(c.split(".")[1] in cols.get(c.split(".")[0], set()) for c in needs):
            continue
        table = needs[0].split(".")[0]
        live = " WHERE deleted_at IS NULL" if "deleted_at" in cols[table] else ""
        out.append({"name": name, "definition": definition, "sql": sql.format(live=live),
                    "tables": sorted({c.split(".")[0] for c in needs}), "source": "glossary"})
    return out


def _heuristic_metrics(profile: dict, covered: set[str], per_table: int = 3) -> list[dict]:
    """SUM or AVG of measure columns for tables that no template covers."""
    out = []
    for t in profile["tables"]:
        if t["name"] in covered:
            continue
        measures = [c["name"] for c in t["columns"] if c["role"] == "measure"][:per_table]
        for col in measures:
            agg = "SUM" if any(w in col.lower() for w in _SUM_WORDS) else "AVG"
            label = "Total" if agg == "SUM" else "Average"
            out.append({"name": f"{label} {_humanise(col).lower()} ({t['name']})",
                        "definition": f"{label} of {t['name']}.{col} over all rows.",
                        "sql": f"SELECT {agg}({col}) AS value FROM {t['name']}", "tables": [t["name"]],
                        "source": "heuristic"})
    return out


def _offline_metrics(profile: dict) -> list[dict]:
    metrics = _template_metrics(profile)
    covered = {t for m in metrics for t in m["tables"]}
    return metrics + _heuristic_metrics(profile, covered)


# ================================================================================================ drafting (LLM)
_SYSTEM = """You draft a semantic layer (a business glossary) for a construction and real-estate company's \
project-controls database, from a schema profile. You see table and column names, types, row counts, null rates, \
distinct counts, candidate keys and confirmed foreign-key candidates; you never see data values.
Reply with ONE JSON object:
{"concepts": [{"term": "...", "description": "...", "synonyms": ["..."], "maps_to": "table.column"}],
 "relationships": [{"from": "table.column", "to": "table.column", "description": "..."}],
 "metrics": [{"name": "...", "definition": "...", "sql": "SELECT ..."}]}
Rules:
- One concept per business entity (map it to the table's key column) and one per meaningful business column; skip \
technical columns such as updated_at and deleted_at.
- maps_to must be a table.column from the profile you were given.
- Relationships only for the foreign-key candidates listed in the profile.
- Each metric is one read-only SELECT over the given tables and columns.
- Descriptions are one plain-English sentence; synonyms are the words site, commercial and sales teams use \
(for example WO, RA bill, GRN, TMT, PSF)."""


def _compact(t: dict) -> dict:
    """What the LLM sees for one table: structure and statistics only."""
    return {"table": t["name"], "rows": t["row_count"], "candidate_keys": t["candidate_keys"],
            "columns": [{"name": c["name"], "type": c["type"], "role": c["role"], "null_rate": c["null_rate"],
                         "distinct": c["distinct"]} for c in t["columns"]],
            "foreign_key_candidates": [{"column": f["column"], "references": f["references"]}
                                       for f in t["foreign_keys"]]}


def safe_select(sql: str, tables: set[str]) -> bool:
    """One read-only SELECT (or WITH ... SELECT) whose FROM/JOIN tables are all known."""
    s = sql.strip().rstrip(";").strip()
    if not re.match(r"(?is)^(select|with)\b", s) or ";" in s or _FORBIDDEN_SQL.search(s):
        return False
    ctes = {m.lower() for m in re.findall(r"(?i)\b(\w+)\s+as\s*\(", s)}
    used = {m.lower() for m in re.findall(r"(?i)\b(?:from|join)\s+([A-Za-z_][\w]*)", s)}
    return bool(used) and used <= ({t.lower() for t in tables} | ctes)


def _clean_concepts(raw: Any, columns: dict[str, set[str]]) -> tuple[list[dict], int]:
    out, dropped = [], 0
    for c in raw if isinstance(raw, list) else []:
        ok = isinstance(c, dict) and isinstance(c.get("term"), str) and c["term"].strip() \
            and isinstance(c.get("maps_to"), str) and c["maps_to"].count(".") == 1
        table, col = c["maps_to"].split(".") if ok else ("", "")
        if not ok or col not in columns.get(table, set()):
            dropped += 1
            continue
        syn = [s.strip() for s in c.get("synonyms") or [] if isinstance(s, str) and s.strip()][:8]
        out.append({"term": c["term"].strip()[:80], "description": str(c.get("description") or "").strip()[:300],
                    "synonyms": syn, "maps_to": c["maps_to"], "kind": "entity" if col == "id" else "attribute",
                    "source": "llm"})
    return out, dropped


def _clean_relationships(raw: Any, confirmed: dict[tuple[str, str], dict]) -> tuple[dict, int]:
    """LLM descriptions for confirmed relationships only; anything else is dropped as unconfirmed."""
    described, dropped = {}, 0
    for r in raw if isinstance(raw, list) else []:
        ok = isinstance(r, dict) and isinstance(r.get("from"), str) and isinstance(r.get("to"), str)
        key = (r["from"], r["to"]) if ok else None
        if key in confirmed and isinstance(r.get("description"), str) and r["description"].strip():
            described[key] = r["description"].strip()[:300]
        else:
            dropped += 1
    return described, dropped


def _clean_metrics(raw: Any, tables: set[str]) -> tuple[list[dict], int]:
    out, dropped = [], 0
    for m in raw if isinstance(raw, list) else []:
        if isinstance(m, dict) and isinstance(m.get("name"), str) and isinstance(m.get("sql"), str) \
                and safe_select(m["sql"], tables):
            used = sorted({u for u in re.findall(r"(?i)\b(?:from|join)\s+(\w+)", m["sql"]) if u in tables})
            out.append({"name": m["name"].strip()[:80], "definition": str(m.get("definition") or "").strip()[:300],
                        "sql": m["sql"].strip().rstrip(";"), "tables": used, "source": "llm"})
        else:
            dropped += 1
    return out, dropped


def _llm_batch(llm: Any, batch: list[dict], profile: dict, confirmed: dict) -> dict | None:
    """Concepts, relationship descriptions and metrics for one batch of tables, or None for an invalid reply."""
    obj = llm_json(llm, _SYSTEM, json.dumps({"tables": [_compact(t) for t in batch]}), max_tokens=4000)
    if obj is None:
        return None
    columns = {t["name"]: {c["name"] for c in t["columns"]} for t in batch}
    concepts, bad_c = _clean_concepts(obj.get("concepts"), columns)
    if not concepts:
        return None
    described, bad_r = _clean_relationships(obj.get("relationships"), confirmed)
    metrics, bad_m = _clean_metrics(obj.get("metrics"), set(_columns_of(profile)))
    return {"concepts": concepts, "described": described, "metrics": metrics,
            "dropped": {"concepts": bad_c, "relationships": bad_r, "metrics": bad_m}}


def _merge_unique(items: list[dict], key: Callable[[dict], Any]) -> list[dict]:
    seen: set = set()
    return [i for i in items if not (key(i) in seen or seen.add(key(i)))]


# ================================================================================================ public API
def draft_semantic_layer(profile: dict, llm: Any = None) -> dict:
    """Draft concepts, relationships and metrics from a profile (offline rules, or the LLM per batch of tables)."""
    tables = profile["tables"]
    relationships = _relationship_entries(profile)
    confirmed = {(r["from"], r["to"]): r for r in relationships}
    concepts: list[dict] = []
    metrics = _offline_metrics(profile)
    notes: list[str] = []
    llm_batches = fallback_batches = 0
    if llm is None:
        concepts = _offline_concepts(tables)
    else:
        for start in range(0, len(tables), LLM_BATCH_TABLES):
            batch = tables[start:start + LLM_BATCH_TABLES]
            got = _llm_batch(llm, batch, profile, confirmed)
            if got is None:
                fallback_batches += 1
                concepts += _offline_concepts(batch)
                names = ", ".join(t["name"] for t in batch)
                notes.append(f"Tables {names}: the AI reply was invalid; drafted by rules.")
                continue
            llm_batches += 1
            concepts += got["concepts"]
            metrics += got["metrics"]
            for key, desc in got["described"].items():
                confirmed[key]["description"], confirmed[key]["source"] = desc, "llm"
            dropped = {k: v for k, v in got["dropped"].items() if v}
            if dropped:
                notes.append(f"Tables {', '.join(t['name'] for t in batch)}: dropped invalid AI items {dropped}.")
    concepts = _qualify(_merge_unique(concepts, lambda c: (c["term"].lower(), c["maps_to"])))
    generated_by = "rules" if not llm_batches else "llm" if not fallback_batches else "llm+rules"
    return {"status": "draft", "generated_by": generated_by,
            "model": str(getattr(llm, "model", "llm")) if llm_batches else None,
            "concepts": concepts, "relationships": relationships,
            "metrics": _merge_unique(metrics, lambda m: m["name"].lower()),
            "certification": "pending",
            "source": {"dialect": profile.get("dialect"), "tables": len(tables),
                       "columns": sum(len(t["columns"]) for t in tables)},
            "review_notes": notes,
            "credit": "Structure (concepts, mappings, relationships, metrics, certification) after NVIDIA Auto "
                      "Ontology (Apache-2.0); implemented independently."}


def save_draft(layer: dict, settings) -> Path:
    """Write the draft to var_dir / "semantic_layer.draft.json" and return the path."""
    path = Path(settings.var_dir) / "semantic_layer.draft.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(layer, indent=2, ensure_ascii=False), encoding="utf-8")
    return path
