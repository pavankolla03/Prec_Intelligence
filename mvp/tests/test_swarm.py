"""The agent swarm: blackboard, offline swarm for six question types, LLM mode with FakeLLM keyed by role, the
cross-checker, grounding of the synthesis, the budget cap and degrade-on-error."""
import json
import threading

import pytest

from pi_mvp.llm import FakeLLM, LLMError, LLMResponse, ToolCall
from pi_mvp.swarm import critic
from pi_mvp.swarm.agents import Budget, BudgetExceeded
from pi_mvp.swarm.blackboard import Blackboard
from pi_mvp.swarm.orchestrator import offline_plan, parse_changes, run_swarm

QUESTIONS = {
    "slow tower": "Why is T3 selling slower than T1 in P15?",
    "rates and steel": "What happens to budget and sales if home-loan rates rise 1% and steel rises 15%?",
    "cost drivers": "Which factors drive cost overruns across our 15 projects?",
    "war": "US-Iran war: oil +30%: impact on P15?",
    "schedule": "Will P15 hand over on time and what is delaying it?",
    "interest rate": "What if the repo rate rises by 50 bps?",
}


# ------------------------------------------------------------------------------------------------ blackboard
def test_blackboard_events_findings_and_stream():
    b = Blackboard("q")
    assert len(b.run_id) == 32
    b.post_event("a", "plan", {"x": 1})
    f = b.add_finding("a", "macro_finance", "Rates up 1 pp", target="sales_velocity", direction="-",
                      evidence="nonsense", confidence="??")
    assert f["id"] == "F1" and f["evidence"] == "research" and f["confidence"] == "low" and f["check"] == "untested"
    got = []
    t = threading.Thread(target=lambda: got.extend(b.stream(0, timeout=5, poll=0.05)))
    t.start()
    b.post_event("o", "done")
    t.join(5)
    assert [e["kind"] for e in got] == ["plan", "finding", "done"] and b.done
    assert [e["seq"] for e in b.events(1)] == [2, 3]
    with pytest.raises(ValueError):
        b.post_event("a", "bogus")
    with pytest.raises(ValueError):
        b.add_finding("a", "d", "   ")


# ------------------------------------------------------------------------------------------------ planning
def test_parse_changes_reads_rates_materials_and_war_defaults():
    assert parse_changes("home-loan rates rise 1% and steel rises 15%") == {"home_loan_rate": 1.0, "steel_pct": 15.0}
    assert parse_changes("repo rate rises by 50 bps") == {"home_loan_rate": 0.5}
    assert parse_changes("interest rates fall 0.5%") == {"home_loan_rate": -0.5}
    assert parse_changes("US-Iran war") == {"brent_pct": 30.0, "steel_pct": 15.0}


def test_offline_plan_picks_targets_domains_and_tower(repo):
    p = offline_plan(QUESTIONS["slow tower"], repo)
    assert p["tower"] == "T3" and p["project_id"] == "P15" and p["targets"] == ["sales_velocity"]
    assert p["tower_owner"] in p["domains"] and len(p["domains"]) >= 3
    p = offline_plan(QUESTIONS["rates and steel"], repo, max_agents=3)
    assert len(p["domains"]) == 3 and p["whatif_owner"] in p["domains"] and "cash" in p["targets"]


# ------------------------------------------------------------------------------------------------ offline swarm
@pytest.mark.parametrize("kind", list(QUESTIONS))
def test_offline_swarm_answers_every_question_type(repo, settings, kind):
    out = run_swarm(QUESTIONS[kind], repo, settings)
    assert out["mode"] == "offline" and out["grounded"], out["ungrounded"]
    assert len(out["findings"]) >= 3 and len({f["domain"] for f in out["findings"]}) >= 3
    assert "### How sure we are" in out["answer_md"] and out["factor_table"]
    assert all(f["check"] in ("supported", "contradicted", "inconclusive", "untested") for f in out["findings"])
    assert any(f["round"] == 2 for f in out["findings"])                    # agents built on each other


def test_round_two_builds_on_round_one(repo, settings):
    out = run_swarm(QUESTIONS["cost drivers"], repo, settings)
    ids = {f["id"] for f in out["findings"] if f["round"] == 1}
    links = [f for f in out["findings"] if f["round"] == 2]
    assert links and all(set(f["builds_on"]) <= ids and f["builds_on"] for f in links)


def test_slow_tower_answer_leads_with_the_tower_profile(repo, settings):
    out = run_swarm(QUESTIONS["slow tower"], repo, settings)
    lead = out["answer_md"].split("### What will happen")[1].split("###")[0]
    assert "P15-T3" in lead and "unexplained" in lead.lower()


def test_events_stream_through_on_event(repo, settings):
    seen = []
    out = run_swarm(QUESTIONS["schedule"], repo, settings, on_event=seen.append, max_agents=3, rounds=1)
    kinds = [e["kind"] for e in seen]
    assert kinds[0] == "plan" and kinds[-1] == "done" and "answer" in kinds and "check" in kinds
    assert len(seen) == out["events_count"] + 2                          # + the answer and done events


# ------------------------------------------------------------------------------------------------ cross-checker
def test_cross_checker_tests_claims_against_data(repo, settings):
    b = Blackboard("q")
    b.add_finding("x", "macro_finance", "Higher home-loan rates lift bookings", target="sales_velocity",
                  direction="+", variables=["home_loan_rate"])
    b.add_finding("y", "macro_finance", "Higher rates cut bookings", target="sales_velocity", direction="-",
                  variables=["home_loan_rate"])
    b.add_finding("z", "shocks_esg", "Pandemics hurt sales", target="sales_velocity", factor_ids=["F-SHK-PANDEMIC"])
    b.add_finding("w", "macro_finance", "Rates rose 7.77 pp", target="sales_velocity", numbers=["7.77"])
    critic.cross_check(b, repo)
    f = {x["agent"]: x for x in b.findings()}
    assert f["x"]["check"] == "contradicted" and f["y"]["check"] == "supported" and f["z"]["check"] == "untested"
    assert f["x"]["conflicts_with"] == ["F2"]
    assert f["w"]["grounded"] is False


# ------------------------------------------------------------------------------------------------ LLM mode
def _role(messages):
    sys = messages[0]["content"]
    if "Pick the specialist domains" in sys:
        return "planner"
    if "You are the lead analyst" in sys:
        return "synth"
    return "agent"


def make_responder(synth_text=None, synth_repair=None):
    """FakeLLM responder keyed by role: planner JSON; agents call all_effects, then post a finding quoting the tool,
    then stop; the synthesiser returns synth_text (and synth_repair after a repair request)."""
    def respond(messages, tools):
        role = _role(messages)
        if role == "planner":
            return LLMResponse(json.dumps({"domains": ["macro_finance", "pricing_sales", "location_market"],
                                           "targets": ["sales_velocity"], "reason": "sales question"}))
        if role == "synth":
            repair = any("not supported by the tool outputs" in str(m.get("content")) for m in messages)
            return LLMResponse(synth_repair if repair and synth_repair else synth_text or "No numbers here.")
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if not tool_msgs:
            return LLMResponse(None, [ToolCall("c1", "all_effects", {"target": "sales_velocity"})])
        if len(tool_msgs) == 1:
            headline = json.loads(tool_msgs[0]["content"])["headline"]
            return LLMResponse(None, [ToolCall("c2", "post_finding", {
                "claim": headline[:200], "target": "sales_velocity", "direction": "-",
                "variables": ["home_loan_rate"], "evidence": "both", "confidence": "high"})])
        return LLMResponse("done")
    return respond


def test_llm_swarm_runs_both_rounds_with_role_keyed_fake(repo, settings):
    llm = FakeLLM(responder=make_responder("Bookings fall when home-loan rates rise."), model="fake-main")
    out = run_swarm("Why are sales slow?", repo, settings, llm=llm, max_agents=3, rounds=2)
    assert out["mode"] == "llm" and out["plan"]["planner"] == "model" and not out["degraded"]
    assert {f["round"] for f in out["findings"]} == {1, 2} and len(out["findings"]) == 6
    assert out["answer_md"] == "Bookings fall when home-loan rates rise." and out["grounded"]
    assert out["usage"]["llm_calls"] == 1 + 3 * 2 * 3 + 1
    assert all(f["check"] == "supported" for f in out["findings"])


def test_synthesis_with_an_invented_number_is_repaired_or_replaced(repo, settings):
    llm = FakeLLM(responder=make_responder("The overrun will be ₹9,876 Cr.", "The overrun will be ₹8,765 Cr."))
    out = run_swarm("Why are sales slow?", repo, settings, llm=llm, max_agents=3, rounds=1)
    assert out["grounded"] and "9,876" not in out["answer_md"] and "8,765" not in out["answer_md"]
    assert "not fully grounded" in out["synthesis_note"]


def test_budget_cap_degrades_agents_to_offline(repo, settings, monkeypatch):
    monkeypatch.setenv("PI_SWARM_MAX_LLM_CALLS", "2")
    llm = FakeLLM(responder=make_responder())
    out = run_swarm("Why are sales slow?", repo, settings, llm=llm, max_agents=3, rounds=1)
    assert out["usage"]["llm_calls"] <= 2 and out["degraded"]
    assert len(out["findings"]) >= 3 and out["grounded"]
    b = Budget(max_calls=1)
    b.take()
    with pytest.raises(BudgetExceeded):
        b.take()


def test_llm_errors_degrade_to_offline(repo, settings):
    def boom(messages, tools):
        raise LLMError("HTTP 429 rate limited")
    out = run_swarm(QUESTIONS["cost drivers"], repo, settings, llm=FakeLLM(responder=boom), max_agents=3)
    assert set(out["degraded"]) == set(out["plan"]["domains"]) and out["grounded"]
    assert "429" in next(iter(out["degraded"].values()))
    assert len({f["domain"] for f in out["findings"]}) >= 3


def test_cli_swarm_prints_one_grounded_answer(settings, capsys):
    from pi_mvp import cli
    assert cli.main(["swarm", QUESTIONS["cost drivers"], "--agents", "3", "--rounds", "1"], settings=settings) == 0
    out = capsys.readouterr().out
    assert "### How sure we are" in out and "-- swarm: offline agents | grounded |" in out


def test_agent_that_forgets_to_post_is_nudged_once(repo, settings):
    def respond(messages, tools):
        role = _role(messages)
        if role == "planner":
            return LLMResponse("not json")                                 # planner falls back to rules
        if role == "synth":
            return LLMResponse("Rates matter.")
        if any("not posted a finding yet" in str(m.get("content")) for m in messages):
            return LLMResponse(None, [ToolCall("p", "post_finding", {"claim": "Rates drive sales.",
                                                                     "target": "sales_velocity"})])
        return LLMResponse("I think rates drive sales.")                   # forgets post_finding
    out = run_swarm("Why are sales slow?", repo, settings, llm=FakeLLM(responder=respond), max_agents=3, rounds=1)
    assert not out["degraded"] and out["plan"]["planner"] == "rules"
    assert {f["claim"] for f in out["findings"]} == {"Rates drive sales."}
    assert {f["agent"] for f in out["findings"]} == set(out["plan"]["domains"])
