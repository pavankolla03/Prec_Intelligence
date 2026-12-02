"""Owner D (v4): the factor catalogue (load, validate, search, graph paths), the tool registry for the factor engine,
and the Ask integration (the swarm entry point and what-if grounding in the single agent).

Registry tests use a stand-in handler module, so they hold before pi_mvp.factors exists; the smoke tests against the
real handlers skip while a handler module is missing. No test touches the network.
"""
from __future__ import annotations

import copy
import inspect
import json
import sys
import types

import pytest

from pi_mvp import agent, services
from pi_mvp.knowledge import catalogue
from pi_mvp.knowledge.catalogue import CatalogueError, UnknownFactorError
from pi_mvp.llm import FakeLLM, LLMResponse, ToolCall

NEW_TOOLS = {"factor_search": "pi_mvp.factors.tools:factor_search",
             "factor_detail": "pi_mvp.factors.tools:factor_detail",
             "factor_effect": "pi_mvp.factors.tools:factor_effect",
             "all_effects": "pi_mvp.factors.tools:all_effects",
             "tower_compare": "pi_mvp.factors.tools:tower_compare",
             "tower_profile": "pi_mvp.factors.tools:tower_profile",
             "what_if": "pi_mvp.factors.tools:what_if",
             "validation_report": "pi_mvp.factors.validation:validation_report"}
V3_TOOLS = {"list_projects", "loss_outlook", "run_scenario", "find_similar_cases", "sales_diagnosis",
            "delivery_outlook", "search_memory"}
# typical arguments per new tool, for the stand-in handlers and the smoke tests against the real ones
SAMPLE_ARGS = {"factor_search": {"query": "home loan", "target": "sales_velocity", "k": 5},
               "factor_detail": {"factor_id": "F-MAC-EBLR"},
               "factor_effect": {"target": "sales_velocity", "variable": "home_loan_rate"},
               "all_effects": {"target": "cost"},
               "tower_compare": {"target": "sales_velocity", "project_id": "P15", "k": 5},
               "tower_profile": {"project_id": "P15", "tower": "T3"},
               "what_if": {"changes": {"home_loan_rate": 1.0}, "project_id": "P15", "horizon_months": 12},
               "validation_report": {}}


# ================================================================================================== the catalogue
@pytest.fixture(scope="module")
def data() -> dict:
    return catalogue.load_catalogue()


def test_catalogue_loads_with_the_researched_counts(data):
    assert len(data["factors"]) == 190 and len(data["edges"]) == 647 and len(data["domains"]) == 10
    assert data["targets"] == ["cost", "schedule", "sales_velocity", "price_realisation", "cash"]
    assert catalogue.load_catalogue() is data                     # cached: read once per process
    assert catalogue.validate(data) == []


def test_every_edge_endpoint_exists(data):
    ids = {f["id"] for f in data["factors"]}
    for e in data["edges"]:
        assert e["from"] in ids, e
        assert e["to"] in ids or e["to"] in data["targets"], e


def test_stats_and_domains_are_computed_from_the_file(data):
    s = catalogue.stats()
    assert (s["n_factors"], s["n_edges"], s["n_domains"]) == (190, 647, 10)
    assert s["n_factor_target_edges"] + s["n_factor_factor_edges"] == 647
    assert s["n_effects"] == s["n_factor_target_edges"]           # every effect has its edge, and back
    assert sum(s["by_domain"].values()) == sum(s["by_priority"].values()) == 190
    assert set(s["by_target"]) == set(data["targets"])
    doms = catalogue.domains()
    assert [d["key"] for d in doms] == [d["key"] for d in data["domains"]]
    assert sum(d["n_factors"] for d in doms) == 190 and all(d["name"] and d["n_factors"] for d in doms)


@pytest.mark.parametrize("mutate, message", [
    (lambda d: d["edges"][0].update(to="F-DOES-NOT-EXIST"), "unknown end 'F-DOES-NOT-EXIST'"),
    (lambda d: d["edges"][1].update({"from": "F-NOWHERE"}), "unknown source 'F-NOWHERE'"),
    (lambda d: d["factors"][0].update(domain="astrology"), "unknown domain 'astrology'"),
    (lambda d: d["factors"].append(copy.deepcopy(d["factors"][0])), "duplicate factor id or alias: F-MAC-CPI"),
    (lambda d: d["factors"][0]["affects"]["cost"].update(direction="up"), "needs a direction"),
    (lambda d: d["factors"][0]["affects"].update(happiness={"direction": "+", "strength": "low"}),
     "unknown target 'happiness'"),
    (lambda d: d["edges"][0].update(sign="-"), "F-MAC-CPI: affects cost + but the edge says -"),
    (lambda d: d.pop("edges"), "missing or not a list: edges"),
])
def test_a_broken_catalogue_is_refused_with_the_reason(tmp_path, data, mutate, message):
    broken = copy.deepcopy(data)
    mutate(broken)
    path = tmp_path / "factor_catalogue.json"
    path.write_text(json.dumps(broken), encoding="utf-8")
    with pytest.raises(CatalogueError, match="problem") as err:
        catalogue.load_catalogue(path)
    assert message in str(err.value)


def test_unreadable_catalogue_is_a_catalogue_error(tmp_path):
    path = tmp_path / "bad.json"
    path.write_text("{not json", encoding="utf-8")
    with pytest.raises(CatalogueError, match="cannot read"):
        catalogue.load_catalogue(path)
    with pytest.raises(CatalogueError, match="cannot read"):
        catalogue.load_catalogue(tmp_path / "missing.json")


# ------------------------------------------------------------------------------------------------------ search
@pytest.mark.parametrize("query, expected, within", [
    ("home loan", "F-MAC-EBLR", 1),
    ("home-loan rates", "F-MAC-EBLR", 1),
    ("sand", "F-MAT-SAND-POLICY", 2),
    ("sand", "F-MAT-MSAND", 2),
    ("vastu", "F-PRD-VASTU", 1),
    ("HYDRAA", "F-REG-HYDRAA-FTL", 1),
    ("festival", "F-SAL-SEASON", 3),
    ("oil", "F-MAC-CRUDE", 1),
    ("war", "F-MAC-CRUDE", 1),
    ("Diwali", "F-SAL-SEASON", 1),                       # a synonym only: the name says "festive"
    ("mortgage", "F-MAC-EBLR", 3),
    ("unsold inventory", "F-LOC-UNSOLD", 1),
    ("labour shortage", "F-LAB-MIGSUPPLY", 1),
])
def test_search_finds_the_factor(query, expected, within):
    ids = [h["id"] for h in catalogue.search(query, k=within)]
    assert expected in ids, (query, ids)


def test_search_by_id_or_alias_puts_that_factor_first():
    assert catalogue.search("F-PRD-VASTU")[0]["id"] == "F-PRD-VASTU"
    assert catalogue.search("f-shk-oilshock")[0]["id"] == "F-MAC-CRUDE"        # an alias from the research swarm


def test_search_hits_are_compact_and_explain_the_match():
    hit = catalogue.search("home loan", target="sales_velocity", k=1)[0]
    assert set(hit) >= {"id", "name", "domain", "priority", "score", "matched", "targets", "testable", "effect"}
    assert hit["matched"] == ["home loan"] and hit["score"] > 0
    assert hit["effect"]["direction"] == hit["targets"]["sales_velocity"]
    json.dumps(hit)


def test_search_filters_by_target_domain_and_priority():
    cash = catalogue.search("rate", target="cash", k=50)
    assert cash and all("cash" in h["targets"] for h in cash)
    design = catalogue.search("", domain="Product design", k=50)                # a domain name works too
    assert len(design) == 18 and {h["domain"] for h in design} == {"product_design"}
    high = catalogue.search("", priority="high", k=200)
    assert len(high) == catalogue.stats()["by_priority"]["high"]
    assert catalogue.search("zqxj flibbertigibbet", k=5) == []


def test_empty_query_lists_by_priority_then_strength_on_the_target():
    hits = catalogue.search("", target="cost", k=200)
    assert len(hits) == catalogue.stats()["by_target"]["cost"]
    order = {"high": 3, "medium": 2, "low": 1}
    keys = [(-order[h["priority"]], -order[h["effect"]["strength"]]) for h in hits]
    assert keys == sorted(keys)
    assert len(catalogue.search("", k=4)) == 4


def test_search_rejects_unknown_filters():
    with pytest.raises(ValueError, match="unknown target"):
        catalogue.search("sand", target="slip")
    with pytest.raises(ValueError, match="unknown domain"):
        catalogue.search("sand", domain="astrology")
    with pytest.raises(ValueError, match="unknown priority"):
        catalogue.search("sand", priority="urgent")


def test_query_expansion_reads_phrases_synonyms_and_plurals():
    concepts = {c["concept"]: [t["term"] for t in c["terms"]] for c in catalogue.expand_query("Home-loan delays?")}
    assert concepts["home loan"][:2] == ["home loan", "housing loan"] and "mortgage" in concepts["home loan"]
    assert concepts["delays"][0] == "delay" and "slip" in concepts["delays"]
    assert catalogue.expand_query("what is the effect of it") == []                  # stop words only


# -------------------------------------------------------------------------------------------- lookups and graph
def test_factor_lookup_returns_a_private_copy():
    f = catalogue.factor("F-PRD-VASTU")
    assert f["domain"] == "product_design" and "sales_velocity" in f["affects"] and f["evidence"]
    f["name"] = "changed"
    assert catalogue.factor("F-PRD-VASTU")["name"] != "changed"
    assert catalogue.factor("F-SHK-OILSHOCK")["id"] == "F-MAC-CRUDE"
    with pytest.raises(UnknownFactorError, match="unknown factor 'F-NOPE'") as err:
        catalogue.factor("F-NOPE")
    assert isinstance(err.value, KeyError)


def test_graph_is_an_adjacency_of_every_edge(data):
    g = catalogue.graph()
    assert set(g) == {f["id"] for f in data["factors"]}
    assert sum(len(v) for v in g.values()) == 647
    assert {"to": "F-MAT-DIESEL", "sign": "+", "strength": "high", "kind": "factor_factor"}.items() <= \
        next(e for e in g["F-MAC-CRUDE"] if e["to"] == "F-MAT-DIESEL").items()
    g["F-MAC-CRUDE"].clear()
    assert catalogue.graph()["F-MAC-CRUDE"]                                       # a fresh copy each call


def test_neighbours_name_both_ends():
    n = catalogue.neighbours("F-MAT-DIESEL")
    assert any(e["from"] == "F-MAC-CRUDE" and e["name"].startswith("Crude oil") for e in n["in"])
    assert any(e["to"] == "cost" and e["name"] == "cost" for e in n["out"])


def test_paths_run_from_oil_to_cost():
    paths = catalogue.paths_to_target("F-MAC-CRUDE", "cost")
    assert paths[0]["nodes"] == ["F-MAC-CRUDE", "cost"] and paths[0]["sign"] == "+" and paths[0]["length"] == 1
    via_diesel = next(p for p in paths if p["nodes"][:2] == ["F-MAC-CRUDE", "F-MAT-DIESEL"])
    assert via_diesel["nodes"][-1] == "cost" and via_diesel["names"][0].startswith("Crude oil")
    assert len(via_diesel["signs"]) == via_diesel["length"] == len(via_diesel["nodes"]) - 1
    assert [p["length"] for p in paths] == sorted(p["length"] for p in paths)
    for p in paths:
        assert len(set(p["nodes"])) == len(p["nodes"])                              # no node twice
        assert p["sign"] in ("+", "-", "±") and p["strength"] in ("low", "medium", "high")


def test_path_signs_multiply_along_the_chain():
    for p in catalogue.paths_to_target("F-MAC-CRUDE", "sales_velocity", max_depth=3, limit=100):
        if "±" in p["signs"]:
            assert p["sign"] == "±"
        else:
            assert p["sign"] == ("-" if p["signs"].count("-") % 2 else "+")


def test_paths_respect_depth_and_reject_unknowns():
    assert all(p["length"] == 1 for p in catalogue.paths_to_target("F-MAC-CRUDE", "cost", max_depth=1))
    assert all(p["length"] <= 2 for p in catalogue.paths_to_target("F-MAC-CRUDE", "cost", max_depth=2))
    assert len(catalogue.paths_to_target("F-MAC-CRUDE", "cost", limit=3)) == 3
    with pytest.raises(ValueError, match="unknown target"):
        catalogue.paths_to_target("F-MAC-CRUDE", "happiness")
    with pytest.raises(KeyError):
        catalogue.paths_to_target("F-NOPE", "cost")


# ================================================================================================ tool registry
def _stand_in_handlers(seen: list) -> dict[str, types.ModuleType]:
    """Modules with handlers that have the exact SPEC_v4 signatures and record what they receive."""
    def record(name: str, **kwargs) -> dict:
        seen.append((name, kwargs))
        return {"tool": name, "project_id": kwargs.get("project_id"), "headline": f"{name} answered.",
                "summary": [], "tables": [], "data": {}, "evidence": [], "caveats": []}

    def factor_search(repo, settings, query="", target=None, domain=None, k=12):
        return record("factor_search", query=query, target=target, domain=domain, k=k)

    def factor_detail(repo, settings, factor_id):
        return record("factor_detail", factor_id=factor_id)

    def factor_effect(repo, settings, target, variable):
        return record("factor_effect", target=target, variable=variable)

    def all_effects(repo, settings, target):
        return record("all_effects", target=target)

    def tower_compare(repo, settings, target="sales_velocity", project_id=None, k=10):
        return record("tower_compare", target=target, project_id=project_id, k=k)

    def tower_profile(repo, settings, project_id, tower):
        return record("tower_profile", project_id=project_id, tower=tower)

    def what_if(repo, settings, changes, project_id="P15", horizon_months=12):
        return record("what_if", changes=changes, project_id=project_id, horizon_months=horizon_months)

    def validation_report(repo, settings):
        return record("validation_report")

    tools = types.ModuleType("pi_mvp.factors.tools")
    for fn in (factor_search, factor_detail, factor_effect, all_effects, tower_compare, tower_profile, what_if):
        setattr(tools, fn.__name__, fn)
    validation = types.ModuleType("pi_mvp.factors.validation")
    validation.validation_report = validation_report
    return {"pi_mvp.factors.tools": tools, "pi_mvp.factors.validation": validation}


@pytest.fixture
def stand_ins(monkeypatch) -> list:
    seen: list = []
    for name, module in _stand_in_handlers(seen).items():
        monkeypatch.setitem(sys.modules, name, module)
    return seen


def test_registry_keeps_the_v3_tools_and_adds_the_factor_tools():
    specs = {t["name"]: t for t in services.TOOL_SPECS}
    assert len(specs) == len(services.TOOL_SPECS)                                  # names are unique
    assert set(specs) == V3_TOOLS | set(NEW_TOOLS)
    assert {name: specs[name]["handler"] for name in NEW_TOOLS} == NEW_TOOLS
    assert "post_finding" not in specs and "read_board" not in specs               # swarm-only tools stay local


def test_every_tool_schema_is_a_closed_object(data):
    for spec in services.TOOL_SPECS:
        params = spec["parameters"]
        assert params["type"] == "object" and params["additionalProperties"] is False, spec["name"]
        assert set(params.get("required", [])) <= set(params["properties"]), spec["name"]
        assert spec["description"] and all(p.get("type") for p in params["properties"].values()), spec["name"]
    tools = services.openai_tools()
    assert [t["function"]["name"] for t in tools] == [t["name"] for t in services.TOOL_SPECS]
    json.dumps(tools)


def test_registry_enums_match_the_catalogue(data):
    assert services.TARGETS == data["targets"]
    assert services.DOMAINS == [d["key"] for d in data["domains"]]
    specs = {t["name"]: t["parameters"]["properties"] for t in services.TOOL_SPECS}
    for name in ("factor_search", "factor_effect", "all_effects"):
        assert specs[name]["target"]["enum"] == data["targets"], name
    assert specs["factor_search"]["domain"]["enum"] == services.DOMAINS


def test_call_tool_passes_checked_arguments_to_each_new_handler(repo, settings, stand_ins):
    for name, args in SAMPLE_ARGS.items():
        out = services.call_tool(repo, settings, name, args)
        assert out.get("error") is None and out["tool"] == name, out
    assert dict(stand_ins) == {**{n: a for n, a in SAMPLE_ARGS.items() if n not in ("factor_search", "tower_compare",
                                                                                     "validation_report")},
                               "factor_search": {"query": "home loan", "target": "sales_velocity", "domain": None,
                                                 "k": 5},
                               "tower_compare": {"target": "sales_velocity", "project_id": "P15", "k": 5},
                               "validation_report": {}}


def test_call_tool_normalises_model_style_arguments(repo, settings, stand_ins):
    services.call_tool(repo, settings, "factor_search", {"query": "sand", "target": "COST", "k": "5", "domain": None})
    services.call_tool(repo, settings, "what_if", {"changes": {"brent_pct": 30}, "horizon_months": 24.0})
    assert stand_ins == [("factor_search", {"query": "sand", "target": "cost", "domain": None, "k": 5}),
                         ("what_if", {"changes": {"brent_pct": 30}, "project_id": "P15", "horizon_months": 24})]


@pytest.mark.parametrize("name, args, message", [
    ("factor_effect", {"target": "happiness", "variable": "x"}, "must be one of"),
    ("factor_detail", {}, "missing required arguments ['factor_id']"),
    ("what_if", {"changes": [1, 2]}, "must be a JSON object"),
    ("all_effects", {"target": "cost", "runs": 5}, "unexpected arguments ['runs']"),
    ("factor_search", {"domain": "astrology"}, "must be one of"),
    ("tower_profile", {"project_id": "P15"}, "missing required arguments ['tower']"),
])
def test_call_tool_refuses_bad_arguments_before_the_handler(repo, settings, stand_ins, name, args, message):
    out = services.call_tool(repo, settings, name, args)
    assert message in out["error"] and stand_ins == []


def test_a_missing_handler_module_is_reported_not_hidden(repo, settings, monkeypatch):
    monkeypatch.setitem(sys.modules, "pi_mvp.factors.tools", None)                 # import of it now fails
    assert services.tool_available("list_projects") and not services.tool_available("factor_search")
    assert not services.tool_available("no_such_tool")
    with pytest.raises(ImportError):
        services.call_tool(repo, settings, "factor_search", {"query": "sand"})
    out, entry = agent.run_tool(repo, settings, "factor_search", {"query": "sand"})   # the agent keeps going
    assert "pi_mvp.factors.tools" in out["error"] and entry["error"] == out["error"]


def _available(name: str) -> bool:
    return services.tool_available(name)


@pytest.mark.parametrize("name", sorted(NEW_TOOLS))
def test_real_handler_signature_matches_its_schema(name):
    if not _available(name):
        pytest.skip(f"{NEW_TOOLS[name]} is not written yet")
    module, fn = NEW_TOOLS[name].split(":")
    params = inspect.signature(getattr(sys.modules[module], fn)).parameters
    schema = next(t for t in services.TOOL_SPECS if t["name"] == name)["parameters"]
    takes_any = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values())
    assert list(params)[:2] == ["repo", "settings"]
    assert takes_any or set(schema["properties"]) <= set(params), name
    needed = {n for n, p in list(params.items())[2:] if p.default is inspect.Parameter.empty
              and p.kind not in (inspect.Parameter.VAR_KEYWORD, inspect.Parameter.VAR_POSITIONAL)}
    assert needed <= set(schema.get("required", [])), name


@pytest.mark.parametrize("name", sorted(NEW_TOOLS))
def test_real_handler_answers_in_the_common_shape(repo, settings, name):
    if not _available(name):
        pytest.skip(f"{NEW_TOOLS[name]} is not written yet")
    out = services.call_tool(repo, settings, name, SAMPLE_ARGS[name])
    assert out.get("error") is None, out.get("error")
    assert out["tool"] == name and isinstance(out["headline"], str) and out["headline"]
    assert {"summary", "tables", "data", "evidence", "caveats"} <= set(out)
    json.dumps(out)


# ================================================================================================ Ask integration
def test_ask_swarm_runs_the_swarm_with_the_keywords_it_takes(repo, settings, monkeypatch):
    calls: list = []

    def run_swarm(question, repo, settings, llm=None, max_agents=6, rounds=2, on_event=None):
        calls.append({"question": question, "llm": llm, "max_agents": max_agents, "rounds": rounds,
                      "on_event": on_event})
        return {"run_id": "r1", "answer_md": "## What will happen\nSwarm answer.", "grounded": True,
                "ungrounded": [], "mode": "offline"}

    module = types.ModuleType("pi_mvp.swarm.orchestrator")
    module.run_swarm = run_swarm
    monkeypatch.setitem(sys.modules, "pi_mvp.swarm.orchestrator", module)
    llm = FakeLLM([])
    out = agent.ask_swarm("Why is T3 selling slower than T1?", repo, settings, llm=llm, max_agents=3,
                          history=[{"role": "user", "content": "hi"}])
    assert calls == [{"question": "Why is T3 selling slower than T1?", "llm": llm, "max_agents": 3, "rounds": 2,
                      "on_event": None}]                                            # history is not a swarm keyword
    assert out["engine"] == "swarm" and out["run_id"] == "r1" and out["fallback"] is None and out["grounded"]


def test_ask_swarm_falls_back_to_the_single_agent(repo, settings, monkeypatch):
    monkeypatch.setitem(sys.modules, "pi_mvp.swarm.orchestrator", None)            # the swarm cannot be imported
    seen: list = []

    def ask(question, repo, settings, llm=None, history=None, prior_outputs=None):
        seen.append({"question": question, "llm": llm, "history": history, "prior_outputs": prior_outputs})
        return {"answer_md": "Single answer.", "mode": "offline", "grounded": True, "ungrounded": [],
                "fallback": None}

    monkeypatch.setattr(agent, "ask", ask)
    history = [{"role": "user", "content": "hi"}]
    out = agent.ask_swarm("Will P15 hand over on time?", repo, settings, history=history, max_agents=3)
    assert seen == [{"question": "Will P15 hand over on time?", "llm": None, "history": history,
                     "prior_outputs": None}]
    assert out["engine"] == "single-agent" and out["fallback"] == agent.SWARM_UNAVAILABLE
    assert out["answer_md"] == "Single answer." and out["grounded"] is True


def test_ask_swarm_fallback_keeps_the_single_agents_own_reason(repo, settings, monkeypatch):
    monkeypatch.setitem(sys.modules, "pi_mvp.swarm.orchestrator", None)
    monkeypatch.setattr(agent, "ask", lambda *a, **k: {"answer_md": "x", "fallback": agent.FALLBACK_TRUNCATED})
    out = agent.ask_swarm("q", repo, settings)
    assert out["fallback"] == f"{agent.SWARM_UNAVAILABLE}; {agent.FALLBACK_TRUNCATED}"


def test_ask_swarm_with_the_real_swarm_offline(repo, settings):
    pytest.importorskip("pi_mvp.swarm.orchestrator", reason="the swarm is not written yet")
    out = agent.ask_swarm("Which factors drive cost overruns across our 15 projects?", repo, settings)
    assert out["engine"] == "swarm" and out["answer_md"].strip()
    assert out["grounded"] is True, out.get("ungrounded")


WHAT_IF = {"tool": "what_if", "project_id": "P15",
           "headline": "P15: bookings change by -18.4% over 12 months at P50 (P10 -26.1%, P90 -10.2%).",
           "summary": [], "tables": [], "data": {}, "evidence": [], "caveats": []}


def _what_if_turn(answer: str, changes: dict) -> FakeLLM:
    call = LLMResponse(None, [ToolCall("c1", "what_if", {"changes": changes, "project_id": "P15"})], "fake", {})
    return FakeLLM([call, LLMResponse(answer, [], "fake", {}), LLMResponse(answer, [], "fake", {})])


def test_single_agent_offers_the_factor_tools_and_grounds_what_if_inputs(repo, settings, monkeypatch):
    monkeypatch.setattr(services, "call_tool", lambda repo, settings, name, args=None: WHAT_IF)
    answer = ("## What will happen\nIf home-loan rates rise 1.5 percentage points, P15's bookings change by -18.4% "
              "over 12 months (P10 -26.1%, P90 -10.2%).")
    llm = _what_if_turn(answer, {"home_loan_rate": 1.5})
    result = agent.ask("What if home-loan rates rise 1.5 points?", repo, settings, llm=llm)
    offered = {t["function"]["name"] for t in llm.calls[0]["tools"]}
    assert set(NEW_TOOLS) <= offered
    assert "factor_search" in llm.calls[0]["messages"][0]["content"]               # the system prompt points to them
    assert result["grounded"] is True, result["ungrounded"]
    assert result["tool_trace"][0]["arguments"]["changes"] == {"home_loan_rate": 1.5}


def test_a_figure_outside_the_what_if_inputs_is_still_caught(repo, settings, monkeypatch):
    monkeypatch.setattr(services, "call_tool", lambda repo, settings, name, args=None: WHAT_IF)
    answer = "## What will happen\nIf home-loan rates rise 1.7 percentage points, bookings change by -18.4%."
    result = agent.ask("What if rates rise?", repo, settings, llm=_what_if_turn(answer, {"home_loan_rate": 1.5}))
    assert result["grounded"] is False and "1.7" in " ".join(result["ungrounded"])
