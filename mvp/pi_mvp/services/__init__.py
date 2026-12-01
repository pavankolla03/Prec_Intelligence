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

_BY_NAME = {t["name"]: t for t in TOOL_SPECS}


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
