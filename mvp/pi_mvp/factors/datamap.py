"""Which factors our data can measure, and where each measurable variable lives.

DATA_MAP: every measurable variable -> where it is stored, its grain (level), its unit, and per target the model
that estimates it plus the catalogue factor whose research it is compared with. `orient` says how the variable
moves that factor: +1 when a higher value means more of the factor (home-loan rate -> F-MAC-EBLR), -1 when it means
less (metro_km: further from the metro means weaker metro access). The research sign of a variable's effect on a
target is orient x the factor's direction for that target ("±" gives no sign).

CATALOGUE_LINKS: catalogue factor id -> the variables that measure it. Built by hand from the catalogue names and
checked by tests (every id must exist). A factor without links is "research only".
"""
from __future__ import annotations

# grain -> what one row is
LEVELS = {"tower_month": "one tower in one month on sale", "unit": "one flat (monthly booking hazard)",
          "tower": "one tower", "head": "one cost head of a completed project",
          "activity": "one activity type of one tower of a completed project"}

# model per (target, grain): how the effect is estimated
MODELS = {
    "sales_panel": {"target": "sales_velocity", "level": "tower_month",
                    "method": "Poisson regression of bookings per tower-month (log link); monthly variables with "
                              "tower fixed effects, tower and project variables pooled; errors clustered",
                    "scale": "log-rate"},
    "unit_hazard": {"target": "sales_velocity", "level": "unit",
                    "method": "discrete-time logit hazard of a flat's booking, with a project effect",
                    "scale": "logit"},
    "price_realisation": {"target": "price_realisation", "level": "tower",
                          "method": "least squares across towers (achieved / list price - 1)", "scale": "fraction"},
    "cost_overrun": {"target": "cost", "level": "head",
                     "method": "least squares across completed projects and heads (final / budget - 1), with head "
                               "dummies", "scale": "fraction"},
    "schedule_slip": {"target": "schedule", "level": "activity",
                      "method": "least squares across activities (actual / planned duration - 1), with activity-type "
                                "dummies", "scale": "fraction"},
}


def _v(label: str, column: str, unit: str, models: dict[str, tuple[str, int]], transform: str = "identity") -> dict:
    return {"label": label, "column": column, "unit": unit, "transform": transform,
            "models": {m: {"factor": f, "orient": o} for m, (f, o) in models.items()}}


DATA_MAP: dict[str, dict] = {
    # ---- tower-month sales panel
    "home_loan_rate": _v("Home-loan rate", "pi_macro_monthly.home_loan_rate", "pp",
                         {"sales_panel": ("F-MAC-EBLR", 1)}),
    "festival_flag": _v("Festival month", "pi_macro_monthly.festival_flag", "flag",
                        {"sales_panel": ("F-SAL-SEASON", 1)}),
    "election_flag": _v("Election month", "pi_macro_monthly.election_flag", "flag",
                        {"sales_panel": ("F-REG-POLICY-ELECTION", 1)}),
    "competitor_launches_nearby": _v("Competitor launches nearby", "pi_sales_monthly.competitor_launches_nearby",
                                     "launch", {"sales_panel": ("F-LOC-LAUNCHES", 1)}),
    "unsold_inventory_months": _v("Unsold inventory (months)", "pi_macro_monthly.unsold_inventory_months", "month",
                                  {"sales_panel": ("F-LOC-UNSOLD", 1), "price_realisation": ("F-LOC-UNSOLD", 1)}),
    "it_hiring_index": _v("IT hiring index (log)", "pi_macro_monthly.it_hiring_index", "log point",
                          {"sales_panel": ("F-MAC-IT_HIRE", 1)}, "log"),
    "hydraa_news_index": _v("HYDRAA news index", "pi_macro_monthly.hydraa_news_index", "index point",
                            {"sales_panel": ("F-REG-HYDRAA-FTL", 1)}),
    "avg_discount_pct": _v("Average discount", "pi_sales_monthly.avg_discount_pct", "pp",
                           {"sales_panel": ("F-SAL-DISCOUNT", 1), "price_realisation": ("F-SAL-DISCOUNT", 1)}),
    "marketing_spend_lakh": _v("Marketing spend (log)", "pi_sales_monthly.marketing_spend_lakh", "log point",
                               {"sales_panel": ("F-SAL-DIGITAL", 1)}, "log"),
    "launch_price_vs_market_pct": _v("Launch price vs market", "pi_project_profile.launch_price_vs_market_pct", "pp",
                                     {"sales_panel": ("F-SAL-BASEPRICE", 1)}),
    "metro_km": _v("Distance to metro", "pi_project_profile.metro_km", "km", {"sales_panel": ("F-LOC-METRO2", -1)}),
    "it_hub_km": _v("Distance to IT hub", "pi_project_profile.it_hub_km", "km",
                    {"sales_panel": ("F-LOC-WESTCONC", -1)}),
    "brand_score": _v("Developer brand score", "pi_project_profile.brand_score", "point (0-10)",
                      {"sales_panel": ("F-SAL-BRAND", 1), "price_realisation": ("F-SAL-BRAND", 1)}),
    "amenities_score": _v("Amenities score", "pi_project_profile.amenities_score", "point (0-10)",
                          {"sales_panel": ("F-PRD-AMENITY", 1)}),
    "main_road_facing": _v("Tower faces the main road", "pi_tower_profile.main_road_facing", "flag",
                           {"sales_panel": ("F-PRD-VIEW", -1)}),
    "park_adjacent": _v("Tower next to a park", "pi_tower_profile.park_adjacent", "flag",
                        {"sales_panel": ("F-PRD-VIEW", 1)}),
    # ---- unit booking hazard (v3 attributes, then v4 layout)
    "facing_E": _v("East-facing (vs south)", "pi_unit_attributes.facing", "flag", {"unit_hazard": ("F-PRD-VASTU", 1)}),
    "facing_N": _v("North-facing (vs south)", "pi_unit_attributes.facing", "flag", {"unit_hazard": ("F-PRD-VASTU", 1)}),
    "facing_W": _v("West-facing (vs south)", "pi_unit_attributes.facing", "flag", {"unit_hazard": ("F-PRD-VASTU", 0)}),
    "corner": _v("Corner flat", "pi_unit_attributes.corner", "flag", {"unit_hazard": ("F-PRD-CORNER", 1)}),
    "bedroom_width": _v("Bedroom width", "pi_unit_attributes.bedroom_width_ft", "ft",
                        {"unit_hazard": ("F-PRD-LOADING", -1)}),
    "cross_vent": _v("Cross-ventilation", "pi_unit_attributes.cross_vent", "flag", {"unit_hazard": ("F-PRD-VENT", 1)}),
    "view_park": _v("Park / open view", "pi_unit_attributes.view", "flag", {"unit_hazard": ("F-PRD-VIEW", 1)}),
    "view_road": _v("Road-facing view", "pi_unit_attributes.view", "flag", {"unit_hazard": ("F-PRD-VIEW", -1)}),
    "floor_low": _v("Floor (up to 10th)", "sales_units.floor", "floor", {"unit_hazard": ("F-PRD-FLOORRISE", 1)}),
    "rel_price": _v("Relative price (log)", "sales_units.price_per_sft", "log point",
                    {"unit_hazard": ("F-SAL-BASEPRICE", 1)}),
    "is_3bhk": _v("3BHK (vs 2BHK)", "sales_units.type", "flag", {"unit_hazard": ("F-PRD-TYPOMIX", 1)}),
    "vastu_entrance_E": _v("Vastu: east entrance", "pi_unit_attributes.vastu_entrance", "flag",
                           {"unit_hazard": ("F-PRD-VASTU", 1)}),
    "vastu_entrance_N": _v("Vastu: north entrance", "pi_unit_attributes.vastu_entrance", "flag",
                           {"unit_hazard": ("F-PRD-VASTU", 1)}),
    "kitchen_se": _v("Vastu: kitchen in the south-east", "pi_unit_attributes.kitchen_se", "flag",
                     {"unit_hazard": ("F-PRD-VASTU", 1)}),
    "master_sw": _v("Vastu: master bedroom in the south-west", "pi_unit_attributes.master_sw", "flag",
                    {"unit_hazard": ("F-PRD-VASTU", 1)}),
    "balconies": _v("Balconies", "pi_unit_attributes.balconies", "balcony", {"unit_hazard": ("F-PRD-BALCONY", 1)}),
    "loading_pct": _v("Super built-up loading", "pi_unit_attributes.loading_pct", "pp",
                      {"unit_hazard": ("F-PRD-LOADING", 1)}),
    # ---- cost overrun per head
    "escalation_clause": _v("Price-variation clause", "pi_head_outcomes.escalation_clause", "flag",
                            {"cost_overrun": ("F-FIN-PV", 1)}),
    "vendor_rating": _v("Vendor rating", "pi_head_outcomes.vendor_rating", "point (1-5)",
                        {"cost_overrun": ("F-VEN-CONTRACTOR-DISTRESS", -1)}),
    "design_changes": _v("Design changes", "pi_head_outcomes.design_changes", "change",
                         {"cost_overrun": ("F-LAB-DESIGNCHG", 1), "schedule_slip": ("F-LAB-DESIGNCHG", 1)}),
    "wastage_pct": _v("Material wastage", "pi_head_outcomes.wastage_pct", "pp", {"cost_overrun": ("F-MAT-WASTE", 1)}),
    "contract_type_labour_only_free_issue": _v("Labour-only contract with free-issue material (vs item rate)",
                                               "pi_head_outcomes.contract_type", "flag",
                                               {"cost_overrun": ("F-FIN-CTYPE", 1)}),
    "contract_type_lump_sum": _v("Lump-sum contract (vs item rate)", "pi_head_outcomes.contract_type", "flag",
                                 {"cost_overrun": ("F-FIN-CTYPE", 0)}),
    "procurement_delay_days": _v("Procurement delay", "pi_head_outcomes.procurement_delay_days", "day",
                                 {"cost_overrun": ("F-FIN-PAYDELAY", 1)}),
    # ---- schedule slip per activity
    "monsoon_overlap": _v("Activity ran through the monsoon", "pi_activity_history.monsoon_overlap", "flag",
                          {"schedule_slip": ("F-LAB-MONSOON", 1)}),
    "labour_shortfall_pct": _v("Labour shortfall", "pi_activity_history.labour_shortfall_pct", "pp",
                               {"schedule_slip": ("F-LAB-MIGSUPPLY", 1)}),
    "formwork_aluminium": _v("Aluminium formwork (vs conventional)", "pi_activity_history.formwork", "flag",
                             {"schedule_slip": ("F-LAB-FORMWORK", 1)}),
    "approval_wait_days": _v("Approval wait", "pi_activity_history.approval_wait_days", "day",
                             {"schedule_slip": ("F-REG-PLAN-REVISION", 1)}),
}

# variables per model, in the order the joint model uses them
MODEL_VARIABLES: dict[str, list[str]] = {m: [v for v, d in DATA_MAP.items() if m in d["models"]] for m in MODELS}

CATALOGUE_LINKS: dict[str, list[str]] = {}
for _var, _d in DATA_MAP.items():
    for _m in _d["models"].values():
        CATALOGUE_LINKS.setdefault(_m["factor"], [])
        if _var not in CATALOGUE_LINKS[_m["factor"]]:
            CATALOGUE_LINKS[_m["factor"]].append(_var)

# what-if inputs that are not data variables: market prices handled by the material driver engine or cost shares
PRICE_INPUTS = {
    "brent_pct": {"label": "Brent crude", "factor": "F-MAC-CRUDE", "unit": "%"},
    "steel_pct": {"label": "Steel (TMT) inputs", "factor": "F-MAT-TMT-PRICE", "unit": "%"},
    "cement_pct": {"label": "Cement price", "factor": "F-MAT-CEM-PRICE", "unit": "%"},
    "sand_price_pct": {"label": "Sand price", "factor": "F-MAT-SAND-POLICY", "unit": "%"},
    "labour_wage_pct": {"label": "Construction wages", "factor": "F-LAB-WAGE", "unit": "%"},
}
# aliases accepted by what_if, mapped to a variable (with a unit conversion factor)
ALIASES = {"repo_rate": ("home_loan_rate", 1.0), "home_loan": ("home_loan_rate", 1.0),
           "discount_pct": ("avg_discount_pct", 1.0), "discount": ("avg_discount_pct", 1.0),
           "competitor_launches": ("competitor_launches_nearby", 1.0), "inventory_months": ("unsold_inventory_months", 1.0),
           "steel_inputs_pct": ("steel_pct", 1.0), "oil_pct": ("brent_pct", 1.0), "sand_pct": ("sand_price_pct", 1.0),
           "wage_pct": ("labour_wage_pct", 1.0), "labour_shortfall": ("labour_shortfall_pct", 1.0)}


def measurable(factor_id: str) -> bool:
    return factor_id in CATALOGUE_LINKS


def variables_for(target: str) -> list[tuple[str, str]]:
    """(model, variable) pairs that estimate effects on `target`."""
    return [(m, v) for m, spec in MODELS.items() if spec["target"] == target for v in MODEL_VARIABLES[m]]
