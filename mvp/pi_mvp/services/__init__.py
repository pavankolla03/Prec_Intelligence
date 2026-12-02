"""Tool registry: the ONLY functions the LLM (or the offline router) can call. Every number in an answer must come
from one of these tools' outputs (checked by pi_mvp.grounding).

Each handler has the signature   handler(repo: Repository, settings: Settings, **arguments) -> dict
and returns a JSON-serialisable result in the common shape:
    {"tool": <name>, "project_id": <id or None>, "headline": <one sentence with the key numbers>,
     "summary": [<short lines with key numbers>], "tables": [fmt.table(...)], "data": {...structured...},
     "evidence": [<basis / method / validation lines>], "caveats": [<limits>]}
"""
from __future__ import annotations

import importlib
import json
import logging

log = logging.getLogger("pi_mvp.services")

TOOL_SPECS: list[dict] = [
    {"name": "list_projects", "handler": "pi_mvp.services.portfolio:list_projects",
     "description": "List all projects with status (completed/live), budget, dates and a one-line health summary.",
     "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
    {"name": "loss_outlook", "handler": "pi_mvp.services.loss:loss_outlook",
     "description": "Forecast final cost and loss vs budget by budget head for a project, with P10/P50/P90, the heads "
                    "driving the loss (rate, overrun history, over-billing) and early-warning flags.",
     "parameters": {"type": "object", "properties": {"project_id": {"type": "string"}},
                    "required": ["project_id"], "additionalProperties": False}},
    {"name": "run_scenario", "handler": "pi_mvp.services.scenario:run_scenario",
     "description": "Stress-test a project's remaining material cost for an external shock (e.g. oil up because of a "
                    "war, steel raw materials up). Returns P10/P50/P90 cost impact, impact by material and quarter, "
                    "and ranked mitigation levers (rate contract, forward-buy, defer, price on unsold flats).",
     "parameters": {"type": "object", "properties": {
         "project_id": {"type": "string"},
         "brent_change_pct": {"type": "number", "description": "Brent change in percent, e.g. 30 for +30%"},
         "steel_inputs_change_pct": {"type": "number", "description": "Steel raw materials (coking coal, iron ore, freight) change in percent", "default": 0},
         "start_month": {"type": "string", "description": "YYYY-MM when the shock starts", "default": "2027-01"},
         "hold_months": {"type": "integer", "default": 6}, "fade_months": {"type": "integer", "default": 4}},
         "required": ["project_id", "brent_change_pct"], "additionalProperties": False}},
    {"name": "find_similar_cases", "handler": "pi_mvp.services.cases:find_similar_cases",
     "description": "Search past projects for similar situations: has this happened before, what was done, what "
                    "worked (outcomes by action) and the recorded takeaways. kind: steel-spike, slab-cycle-slip or "
                    "sales-slowdown. If situation is omitted, the live project's current situation is used; for a "
                    "hypothetical shock (for example after run_scenario) pass it in situation.",
     "parameters": {"type": "object", "properties": {
         "project_id": {"type": "string"},
         "kind": {"type": "string", "enum": ["steel-spike", "slab-cycle-slip", "sales-slowdown"]},
         "situation": {"type": "object", "description": "Optional overrides: stage, steel_3m, brent_3m, cpi, spi, sales_vs_plan, collection_delay, labour_gap, monsoon. Changes are fractions: steel_3m 0.15 = steel +15% over 3 months (use a scenario's steel_inputs_change_pct / 100 and brent_change_pct / 100); monsoon 1 or 0."},
         "k": {"type": "integer", "default": 8}},
         "required": ["kind"], "additionalProperties": False}},
    {"name": "sales_diagnosis", "handler": "pi_mvp.services.sales:sales_diagnosis",
     "description": "Explain why flats sell fast or slow: attribute effects (facing, corner, bedroom width, "
                    "ventilation, view, floor, price) from a time-to-sale model on all units, and, for a tower and/or "
                    "typology, the gap vs the rest of the project split into explained and unexplained parts, with "
                    "pricing and design recommendations.",
     "parameters": {"type": "object", "properties": {
         "project_id": {"type": "string"}, "tower": {"type": "string"},
         "typology": {"type": "string", "enum": ["2BHK", "3BHK"]}},
         "required": ["project_id"], "additionalProperties": False}},
    {"name": "delivery_outlook", "handler": "pi_mvp.services.delivery:delivery_outlook",
     "description": "Probability of handing over by the target date, P50/P80 finish, the activities driving delay "
                    "(criticality), slip ratios learned from completed projects, and recovery levers. Live projects only: for a "
                    "completed project use list_projects (recorded dates) or loss_outlook (recorded final cost).",
     "parameters": {"type": "object", "properties": {"project_id": {"type": "string"},
                                                     "runs": {"type": "integer", "default": 2000}},
                    "required": ["project_id"], "additionalProperties": False}},
    {"name": "search_memory", "handler": "pi_mvp.memory_notes:search_memory",
     "description": "Search the project memory (lessons distilled from past decisions and cases, MeMo-style "
                    "reflection notes) by keywords, optionally filtered by kind.",
     "parameters": {"type": "object", "properties": {"query": {"type": "string"},
                                                     "kind": {"type": "string", "enum": ["steel-spike", "slab-cycle-slip", "sales-slowdown"]},
                                                     "k": {"type": "integer", "default": 5}},
                    "required": ["query"], "additionalProperties": False}},
]

# ---- v4: the factor engine (pi_mvp.factors) over the factor catalogue (pi_mvp.knowledge). The enums are fixed here so
# the registry never has to read the catalogue on import; tests check them against the catalogue.
TARGETS = ["cost", "schedule", "sales_velocity", "price_realisation", "cash"]
DOMAINS = ["macro_finance", "materials_cost", "labour_execution", "approvals_regulatory", "location_market",
           "product_design", "pricing_sales", "finance_contracts", "vendor_quality", "shocks_esg"]
_TARGET = {"type": "string", "enum": TARGETS,
           "description": "cost, schedule (delay), sales_velocity (bookings per month), price_realisation (achieved vs "
                          "list price) or cash"}
_PROJECT = {"type": "string", "description": "Project id, e.g. P15"}
_FACTORS = "pi_mvp.factors.tools"

TOOL_SPECS += [
    {"name": "factor_search", "handler": f"{_FACTORS}:factor_search",
     "description": "Search the factor knowledge base (researched factors across ten domains) by keywords and "
                    "synonyms, optionally only factors that move one target or sit in one domain. Returns factor ids, "
                    "what each moves and whether our tower data can measure it.",
     "parameters": {"type": "object", "properties": {
         "query": {"type": "string", "description": "Keywords, e.g. 'home loan rate', 'sand', 'vastu', 'festival'",
                   "default": ""},
         "target": _TARGET,
         "domain": {"type": "string", "enum": DOMAINS},
         "k": {"type": "integer", "default": 12}},
         "additionalProperties": False}},
    {"name": "factor_detail", "handler": f"{_FACTORS}:factor_detail",
     "description": "One factor in full: mechanism, effect on each target with the research magnitude and sources, "
                    "leading indicators, data needed, graph neighbours, and the estimate from our data with its "
                    "agreement with the research when the factor is measurable.",
     "parameters": {"type": "object", "properties": {
         "factor_id": {"type": "string", "description": "Catalogue id from factor_search, e.g. F-MAC-EBLR"}},
         "required": ["factor_id"], "additionalProperties": False}},
    {"name": "factor_effect", "handler": f"{_FACTORS}:factor_effect",
     "description": "Estimate one variable's effect on a target from our tower data (coefficient, confidence "
                    "interval, n, the effect in plain words and the method), with the research prior, the blended "
                    "estimate and whether data and research agree (supported, contradicted or inconclusive).",
     "parameters": {"type": "object", "properties": {
         "target": _TARGET,
         "variable": {"type": "string", "description": "A measurable data variable, e.g. home_loan_rate, "
                                                       "festival_flag, brand_score; factor_detail names the variables "
                                                       "a factor links to"}},
         "required": ["target", "variable"], "additionalProperties": False}},
    {"name": "all_effects", "handler": f"{_FACTORS}:all_effects",
     "description": "Rank every measurable variable by its effect on a target, from one joint model per data grain "
                    "(so effects are adjusted for each other), with CIs and agreement with the research.",
     "parameters": {"type": "object", "properties": {"target": _TARGET},
                    "required": ["target"], "additionalProperties": False}},
    {"name": "tower_compare", "handler": f"{_FACTORS}:tower_compare",
     "description": "Rank all towers of the portfolio on a target, with portfolio percentiles; optionally only one "
                    "project's towers.",
     "parameters": {"type": "object", "properties": {
         "target": {"type": "string", "default": "sales_velocity",
                    "description": "What to rank on, e.g. sales_velocity (the default) or price_realisation"},
         "project_id": _PROJECT,
         "k": {"type": "integer", "default": 10}},
         "additionalProperties": False}},
    {"name": "tower_profile", "handler": f"{_FACTORS}:tower_profile",
     "description": "Why one tower differs: its targets vs the portfolio, z-scores of its factor values, the "
                    "attribution of its sales-velocity gap to each factor plus the unexplained rest, and its most "
                    "similar towers with how they did.",
     "parameters": {"type": "object", "properties": {
         "project_id": _PROJECT,
         "tower": {"type": "string", "description": "Tower id, e.g. T3"}},
         "required": ["project_id", "tower"], "additionalProperties": False}},
    {"name": "what_if", "handler": f"{_FACTORS}:what_if",
     "description": "Multi-factor what-if for a project: the effect of several changes at once on sales velocity, "
                    "price realisation, cost, schedule and cash over a horizon, each with P10/P50/P90 and the "
                    "contribution of each change. Measurable variables use our data's estimates; research-only "
                    "factors use the research prior, labelled as such.",
     "parameters": {"type": "object", "properties": {
         "changes": {"type": "object", "additionalProperties": {"type": "number"},
                     "description": "Changes in natural units, e.g. {\"home_loan_rate\": 1.0} (+1 percentage point), "
                                    "{\"brent_pct\": 30, \"sand_price_pct\": 15, \"avg_discount_pct\": 2, "
                                    "\"marketing_spend_pct\": 20}; a catalogue factor id also works"},
         "project_id": {**_PROJECT, "default": "P15"},
         "horizon_months": {"type": "integer", "default": 12}},
         "required": ["changes"], "additionalProperties": False}},
    {"name": "validation_report", "handler": "pi_mvp.factors.validation:validation_report",
     "description": "How far to trust the factor engine: for each planted effect in the synthetic data, the estimate, "
                    "its CI and whether it recovers the truth, plus leave-one-project-out checks of the sales and "
                    "cost-overrun models against simple baselines.",
     "parameters": {"type": "object", "properties": {}, "additionalProperties": False}},
]

_BY_NAME = {t["name"]: t for t in TOOL_SPECS}


def tool_available(name: str) -> bool:
    """True when the tool is registered and its handler imports. Handlers resolve at call time, so a tool whose
    module is not written yet stays registered; call_tool then raises ImportError (the API answers 503)."""
    spec = _BY_NAME.get(name)
    if spec is None:
        return False
    try:
        _resolve(spec["handler"])
    except (ImportError, AttributeError):
        return False
    return True


def openai_tools() -> list[dict]:
    """Tool definitions in the OpenAI/OpenRouter function-calling format."""
    return [{"type": "function", "function": {"name": t["name"], "description": t["description"],
                                              "parameters": t["parameters"]}} for t in TOOL_SPECS]


def _resolve(path: str):
    mod, fn = path.split(":")
    return getattr(importlib.import_module(mod), fn)


_JSON_TYPES = {"string": "a string", "integer": "an integer", "number": "a number", "object": "a JSON object",
               "boolean": "true or false", "array": "a list"}


def _coerce(name: str, value, schema: dict):
    """Check one argument against its JSON-schema type (and enum), and normalise harmless variants that models and
    forms send: integral floats for integers (2000.0), numeric strings for numbers ("30"), enum values in another
    case ("2bhk"). Returns the value to pass on; raises ValueError with a message the caller can act on."""
    kind = schema.get("type")
    if kind in ("integer", "number") and isinstance(value, str):
        try:
            value = float(value.strip().rstrip("%"))
        except ValueError:
            raise ValueError(f"argument {name!r} must be {_JSON_TYPES[kind]}") from None
    if kind == "integer":
        if isinstance(value, float) and value.is_integer():
            value = int(value)
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"argument {name!r} must be {_JSON_TYPES[kind]}")
    elif kind == "number":
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"argument {name!r} must be {_JSON_TYPES[kind]}")
    elif kind == "string" and not isinstance(value, str):
        raise ValueError(f"argument {name!r} must be {_JSON_TYPES[kind]}")
    elif kind == "object" and not isinstance(value, dict):
        raise ValueError(f"argument {name!r} must be {_JSON_TYPES[kind]}")
    allowed = schema.get("enum")
    if allowed and value not in allowed:
        match = [a for a in allowed if isinstance(value, str) and a.lower() == value.strip().lower()]
        if not match:
            raise ValueError(f"argument {name!r} must be one of {allowed}")
        value = match[0]
    return value


def call_tool(repo, settings, name: str, arguments: dict | None = None) -> dict:
    """Validate the tool name, argument keys and argument types, call the handler, and return a JSON-serialisable
    dict. Errors come back as {"tool": name, "error": "..."} so the agent can recover instead of crashing:
    bad input (KeyError, ValueError, a wrong argument type) as a plain message; an unexpected failure inside a
    handler also adds "internal": True, so the API can answer 500 instead of blaming the request. A missing handler
    module (ImportError) is raised, so the API can answer 503."""
    spec = _BY_NAME.get(name)
    if spec is None:
        return {"tool": name, "error": f"unknown tool {name!r}; available: {sorted(_BY_NAME)}"}
    args = {k: v for k, v in dict(arguments or {}).items() if v is not None}     # null means "not given"
    props = spec["parameters"].get("properties", {})
    extra = sorted(set(args) - set(props))
    if extra:
        return {"tool": name, "error": f"unexpected arguments {extra}; allowed: {sorted(props)}"}
    missing = [r for r in spec["parameters"].get("required", []) if r not in args]
    if missing:
        return {"tool": name, "error": f"missing required arguments {missing}"}
    try:
        args = {k: _coerce(k, v, props[k]) for k, v in args.items()}
    except ValueError as e:
        return {"tool": name, "error": f"ValueError: {e}"}
    try:
        out = _resolve(spec["handler"])(repo, settings, **args)
        json.dumps(out)                                     # must be serialisable (the API maps NaN to null)
        return out
    except (KeyError, ValueError) as e:
        return {"tool": name, "error": f"{type(e).__name__}: {e}"}
    except ImportError:
        raise
    except Exception as e:  # noqa: BLE001 - a failing handler must come back as a result, never crash the caller
        log.exception("tool %s failed", name)
        return {"tool": name, "error": f"{type(e).__name__}: {e}", "internal": True}
