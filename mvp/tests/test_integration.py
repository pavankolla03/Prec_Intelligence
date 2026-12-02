"""Cross-module contracts: the seams between the owners' modules, checked with the real handlers, the real agent and
the synthetic demo database (offline; no network).

- the tool registry checks argument types and turns handler failures into results;
- the data keys the web UI reads exist in the real tool outputs;
- the offline agent routes the product's reference questions to the right tools, grounded;
- the portfolio's live health and the delivery outlook agree;
- the MeMo export reads the real memory database without losing a note.
"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path

import pytest

from pi_mvp import agent, services
from pi_mvp.memory_notes import build_memory, db_path

MVP = Path(__file__).resolve().parents[1]


def _data(out: dict, dotted: str):
    value = out["data"]
    for key in dotted.split("."):
        assert isinstance(value, dict) and key in value, f"{out['tool']}: data.{dotted} missing"
        value = value[key]
    return value


# ------------------------------------------------------------------------------------------------ tool registry
def test_registry_coerces_harmless_variants_and_rejects_wrong_types(repo, settings):
    out = services.call_tool(repo, settings, "delivery_outlook", {"project_id": "P15", "runs": "300"})
    assert "error" not in out and out["data"]["runs"] == 300
    out = services.call_tool(repo, settings, "sales_diagnosis", {"project_id": "P15", "tower": "T3", "typology": "2bhk"})
    assert "error" not in out, out
    out = services.call_tool(repo, settings, "delivery_outlook", {"project_id": "P15", "runs": "many"})
    assert out["error"] == "ValueError: argument 'runs' must be an integer"
    out = services.call_tool(repo, settings, "find_similar_cases", {"kind": "steel-spike", "situation": "hot"})
    assert "must be a JSON object" in out["error"]
    out = services.call_tool(repo, settings, "find_similar_cases", {"kind": "price-war"})
    assert "must be one of" in out["error"]
    out = services.call_tool(repo, settings, "find_similar_cases", {"kind": "steel-spike", "project_id": None})
    assert "error" not in out                                   # null means "not given"


def test_registry_flags_an_unexpected_handler_failure_as_internal(repo, settings, monkeypatch):
    def broken(repo, settings, **kwargs):
        raise ZeroDivisionError("division by zero")

    monkeypatch.setattr(services, "_resolve", lambda path: broken)
    out = services.call_tool(repo, settings, "loss_outlook", {"project_id": "P15"})
    assert out == {"tool": "loss_outlook", "error": "ZeroDivisionError: division by zero", "internal": True}


# ------------------------------------------------------------------------------------------------ UI contract
UI_KEYS = {
    ("run_scenario", (("project_id", "P15"), ("brent_change_pct", 30), ("steel_inputs_change_pct", 15))):
        ["totals.p10", "totals.p50", "totals.p90", "share_of_remaining", "remaining_spend"],
    ("loss_outlook", (("project_id", "P15"),)):
        ["eac.p10", "eac.p50", "eac.p90", "budget", "forecast_loss", "p_loss"],
    ("delivery_outlook", (("project_id", "P15"),)):
        ["p50_finish", "p80_finish", "p_on_time", "days_late_p50"],
    ("sales_diagnosis", (("project_id", "P15"),)):
        ["gap.observed_ratio", "gap.explained_factor", "gap.unexplained_factor",
         "recommendations.price_change_to_restore"],
    ("find_similar_cases", (("kind", "steel-spike"),)):
        ["repeated.cases", "validation.improvement_profile"],
}


@pytest.mark.parametrize("call", list(UI_KEYS), ids=[c[0] for c in UI_KEYS])
def test_tool_outputs_carry_the_keys_the_ui_reads(repo, settings, call):
    name, args = call
    out = services.call_tool(repo, settings, name, dict(args))
    assert "error" not in out, out
    for key in UI_KEYS[call]:
        assert _data(out, key) is not None
    json.dumps(out, allow_nan=False)


def test_portfolio_health_matches_the_delivery_outlook(repo, settings):
    portfolio = services.call_tool(repo, settings, "list_projects", {})
    delivery = services.call_tool(repo, settings, "delivery_outlook", {"project_id": "P15"})
    live = next(p for p in portfolio["data"]["projects"] if p["id"] == "P15")
    assert json.dumps(live)                                     # plain data
    p_on_time = delivery["data"]["p_on_time"]
    assert any(abs(v - p_on_time) < 1e-9 for v in _numbers(live)), (live, p_on_time)
    assert delivery["data"]["p50_finish"] in json.dumps(live)


def _numbers(obj) -> list[float]:
    if isinstance(obj, dict):
        return [n for v in obj.values() for n in _numbers(v)]
    if isinstance(obj, list):
        return [n for v in obj for n in _numbers(v)]
    return [float(obj)] if isinstance(obj, (int, float)) and not isinstance(obj, bool) else []


# ------------------------------------------------------------------------------------------------ offline agent
REFERENCE_QUESTIONS = [
    ("If a US-Iran war pushes oil up 30% from Jan 2027, what happens to P15's budget?",
     ["run_scenario", "find_similar_cases", "loss_outlook"]),
    ("Has a steel price spike like this happened before? What worked?", ["find_similar_cases"]),
    ("Why is tower T3 2BHK selling slowly in P15?", ["sales_diagnosis"]),
    ("Where will P15 lose money?", ["loss_outlook"]),
    ("Will P15 hand over on time?", ["delivery_outlook"]),
    ("What lessons do we have about slab cycle delays in monsoon?", ["search_memory", "find_similar_cases"]),
    ("List the projects", ["list_projects"]),
    ("hello", ["list_projects"]),
]


@pytest.mark.parametrize("question, tools", REFERENCE_QUESTIONS, ids=[q[:30] for q, _ in REFERENCE_QUESTIONS])
def test_reference_questions_route_and_ground(repo, settings, question, tools):
    result = agent.ask(question, repo, settings)
    assert [t["tool"] for t in result["tool_trace"]] == tools
    assert [t for t in result["tool_trace"] if "error" in t] == []
    assert result["grounded"] is True, result["ungrounded"]
    assert len(result["tool_outputs"]) == len(result["tool_trace"])
    assert [o["tool"] for o in result["tool_outputs"]] == tools          # same order as the trace (the UI pairs them)
    assert result["answer_md"].startswith("## ")


def test_a_hypothetical_spike_finds_past_spikes(repo, settings):
    result = agent.ask("Has a steel price spike like this happened before? What worked?", repo, settings)
    args = result["tool_trace"][0]["arguments"]
    # the situation the default war shock IMPLIES for the steel purchase rate (pass-through), not the raw-material %
    from pi_mvp.services.scenario import similar_cases_situation
    assert args["situation"] == similar_cases_situation(repo, "P15", 30, 15)
    assert args["situation"]["steel_3m"] == pytest.approx(0.14, abs=0.005) and args["situation"]["brent_3m"] == 0.3
    assert result["tool_outputs"][0]["headline"].startswith("Yes")
    assert "default war shock" in result["answer_md"] and "steel purchase rate +14.0%" in result["answer_md"]
    assert result["grounded"] is True, result["ungrounded"]


def test_like_this_refers_to_the_earlier_scenario_question(repo, settings):
    history = [{"role": "user", "content": "What if oil goes up 50% and steel 20%?"},
               {"role": "assistant", "content": "..."}]
    result = agent.ask("Has a spike like this happened before?", repo, settings, history=history)
    from pi_mvp.services.scenario import similar_cases_situation
    assert result["tool_trace"][0]["arguments"]["situation"] == similar_cases_situation(repo, "P15", 50, 20)
    assert result["tool_trace"][0]["arguments"]["situation"]["brent_3m"] == 0.5
    assert result["grounded"] is True, result["ungrounded"]


def test_delivery_question_on_a_completed_project_uses_the_portfolio(repo, settings):
    result = agent.ask("Will P07 hand over on time?", repo, settings)
    assert [t["tool"] for t in result["tool_trace"]] == ["list_projects"]
    assert "P07 is completed" in result["answer_md"] and "## What you can ask" not in result["answer_md"]
    assert result["grounded"] is True, result["ungrounded"]


# ------------------------------------------------------------------------------------------------ MeMo export
def test_memo_export_reads_the_real_memory_without_losing_notes(repo, settings, tmp_path):
    built = build_memory(repo, settings)
    spec = importlib.util.spec_from_file_location("export_reflection_qa",
                                                  MVP / "integrations" / "memo" / "export_reflection_qa.py")
    exporter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(exporter)

    out = tmp_path / "qa.json"
    assert exporter.export(db_path(settings), out) == built["notes"]
    pairs = [p for rec in json.loads(out.read_text())["qa_pairs_cache"] for p in rec["qa_pairs"]]
    assert len({p["question"] for p in pairs}) == len(pairs)
    direct = next(p for p in pairs if p["step"] == "direct")
    assert direct["case_ids"] and direct["decision_ids"] and direct["projects"]
    assert {"kind", "action", "stats", "model", "created_at"} <= direct.keys()


# ------------------------------------------------------------------------------------------------ API seam
def test_api_accepts_enum_values_in_any_case_and_maps_tool_failures(settings, monkeypatch):
    from fastapi.testclient import TestClient

    from pi_mvp.api import create_app
    with TestClient(create_app(settings)) as client:
        r = client.get("/api/sales/P15", params={"tower": "T3", "typology": "2bhk"})
        assert r.status_code == 200 and r.json()["tool"] == "sales_diagnosis"
        assert client.get("/api/cases", params={"kind": "Steel-Spike"}).status_code == 200
        assert client.get("/api/sales/P15", params={"typology": "4bhk"}).status_code == 400

        def broken(repo, settings, **kwargs):
            raise ZeroDivisionError("secret detail")
        monkeypatch.setattr(services, "_resolve", lambda path: broken)
        r = client.get("/api/loss/P15")
        assert r.status_code == 500 and "secret detail" not in r.text


@pytest.mark.parametrize("text", ["If a US-Iran war pushes oil up 30% from Jan 2027, what happens to P15's budget?",
                                  "Oil doubles from March", "Brent up 30 percent and steel inputs up 15% from Q2 2027 "
                                  "for 9 months", "What if oil prices fall 20% for 4 months?"])
def test_ask_and_scenario_lab_read_scenario_text_the_same_way(text):
    from pi_mvp.scenario_parser import parse_scenario
    lab = parse_scenario(text)
    routed = agent.scenario_args(text, "P15")
    for key, value in routed.items():
        assert lab[key] == value, key
    assert routed["brent_change_pct"] == lab["brent_change_pct"]


def test_router_keeps_its_fallback_when_the_parser_finds_no_driver():
    assert agent.scenario_args("What happens if diesel goes up 20%?")["brent_change_pct"] == 20
    assert agent.scenario_args("What if material prices escalate?") == {
        "project_id": "P15", "brent_change_pct": 30, "steel_inputs_change_pct": 15}



# ------------------------------------------------------------------------------------ review fixes, real data
WAR = "A US-Iran war pushes oil prices up. What happens to P15's budget, and has a steel spike happened before?"


def test_offline_war_answer_quotes_the_loss_after_the_shock(repo, settings):
    result = agent.ask(WAR, repo, settings)
    assert [t["tool"] for t in result["tool_trace"]] == ["run_scenario", "find_similar_cases", "loss_outlook"]
    assert result["grounded"] is True, result
    assert "Forecast loss after the shock" in result["answer_md"]
    situation = result["tool_trace"][1]["arguments"]["situation"]
    assert situation == result["tool_outputs"][0]["data"]["similar_cases_situation"]


def test_llm_mode_war_question_matches_offline_on_real_data(repo, settings):
    """The model's oil-only call gets the steel default, its past-case search gets the scenario's situation, and the
    answer can quote the loss after the shock; a hand-made sum of two tools' figures is flagged."""
    from pi_mvp.llm import FakeLLM, LLMResponse, ToolCall
    from pi_mvp.services.scenario import similar_cases_situation
    seen: dict = {}

    def responder(messages, tools):
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            return LLMResponse(None, [ToolCall("a", "run_scenario", {"project_id": "P15", "brent_change_pct": 30}),
                                      ToolCall("b", "loss_outlook", {"project_id": "P15"})], "fake")
        if len(tool_msgs) == 2:
            return LLMResponse(None, [ToolCall("c", "find_similar_cases", {"kind": "steel-spike", "k": 8})], "fake")
        scenario = json.loads(tool_msgs[0]["content"])
        seen["after"] = scenario["data"]["loss_after_shock"]["p50"]
        return LLMResponse(seen.get("answer", "ok"), [], "fake")

    seen["answer"] = "placeholder"
    result = agent.ask(WAR, repo, settings, llm=FakeLLM(responder=responder))
    args = [t["arguments"] for t in result["tool_trace"]]
    assert args[0]["steel_inputs_change_pct"] == 15 and result["tool_trace"][0]["applied"]
    assert args[2]["situation"] == similar_cases_situation(repo, "P15", 30, 15)
    outputs = result["tool_outputs"]
    from pi_mvp.grounding import check
    after = outputs[0]["data"]["loss_after_shock"]
    assert check(f"Forecast loss after the shock ₹{after['p50'] / 1e7:.2f} Cr at P50.", outputs)["grounded"]
    assert not check("P(loss) 1.22%; 8.3% of budget", outputs)["grounded"]
    assert check("114 steel-spike episodes", outputs)["mislabelled"] == ["114"]
    assert check("33 steel-spike episodes are recorded", outputs)["grounded"]


def test_server_databases_open_read_only_sessions(monkeypatch):
    """Read-only is enforced by the database session, not only by the role (repository and schema profiling)."""
    from pi_mvp import ontology
    from pi_mvp.data import repository
    seen = []
    monkeypatch.setattr(repository, "create_engine", lambda url, **kw: seen.append((url, kw)) or object())
    repository.read_only_engine("postgresql+psycopg://ro@db.example/erp")
    ontology._engine("postgresql+psycopg://ro@db.example/erp")
    repository.read_only_engine("sqlite:////tmp/x.db")
    assert seen[0][1] == seen[1][1] == {"connect_args": {"options": "-c default_transaction_read_only=on"}}
    assert seen[2] == ("sqlite:///file:/tmp/x.db?mode=ro&uri=true", {})
