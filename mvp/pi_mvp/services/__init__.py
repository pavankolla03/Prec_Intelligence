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
                    "sales-slowdown. If situation is omitted, the live project's current situation is used.",
     "parameters": {"type": "object", "properties": {
         "project_id": {"type": "string"},
         "kind": {"type": "string", "enum": ["steel-spike", "slab-cycle-slip", "sales-slowdown"]},
         "situation": {"type": "object", "description": "Optional overrides: stage, steel_3m, brent_3m, cpi, spi, sales_vs_plan, collection_delay, labour_gap, monsoon"},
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
                    "(criticality), slip ratios learned from completed projects, and recovery levers.",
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


def call_tool(repo, settings, name: str, arguments: dict | None = None) -> dict:
    """Validate the tool name and argument keys, call the handler, and return a JSON-serialisable dict.
    Errors come back as {"tool": name, "error": "..."} so the agent can recover instead of crashing."""
    spec = _BY_NAME.get(name)
    if spec is None:
        return {"tool": name, "error": f"unknown tool {name!r}; available: {sorted(_BY_NAME)}"}
    args = dict(arguments or {})
    allowed = set(spec["parameters"].get("properties", {}))
    extra = sorted(set(args) - allowed)
    if extra:
        return {"tool": name, "error": f"unexpected arguments {extra}; allowed: {sorted(allowed)}"}
    missing = [r for r in spec["parameters"].get("required", []) if r not in args]
    if missing:
        return {"tool": name, "error": f"missing required arguments {missing}"}
    try:
        out = _resolve(spec["handler"])(repo, settings, **args)
        json.dumps(out)                                     # must be serialisable
        return out
    except (KeyError, ValueError) as e:
        return {"tool": name, "error": f"{type(e).__name__}: {e}"}
