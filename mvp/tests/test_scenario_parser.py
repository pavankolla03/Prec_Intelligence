"""Scenario parser: rules on varied phrasings, LLM json_mode with validation, and the rules fallback."""
from __future__ import annotations

import json

import pytest

from pi_mvp.llm import FakeLLM, LLMResponse
from pi_mvp.scenario_parser import RUN_ARGS, link_figures, parse_json_object, parse_scenario, scenario_args
from pi_mvp.services import TOOL_SPECS


def _llm(content: str) -> FakeLLM:
    return FakeLLM(responder=lambda messages, tools: LLMResponse(content=content, model="fake"))


def _has(notes: list[str], *words: str) -> bool:
    return any(all(w.lower() in n.lower() for w in words) for n in notes)


# ------------------------------------------------------------------------------------------------ rules
def test_war_sentence_with_oil_duration_and_start():
    out = parse_scenario("Iran war pushes oil up 30% for 6 months from Jan 2027")
    assert out["parsed_by"] == "rules"
    assert out["project_id"] == "P15"
    assert out["brent_change_pct"] == 30.0
    assert out["steel_inputs_change_pct"] == 15.0                     # war with no steel figure
    assert (out["start_month"], out["hold_months"], out["fade_months"]) == ("2027-01", 6, 4)
    assert _has(out["assumptions"], "war", "steel", "15")
    assert _has(out["assumptions"], "P15")


def test_brent_and_steel_figures_are_linked_to_their_drivers():
    out = parse_scenario("brent +45% and steel 20%")
    assert (out["brent_change_pct"], out["steel_inputs_change_pct"]) == (45.0, 20.0)
    assert _has(out["assumptions"], "steel raw-material inputs")
    assert _has(out["assumptions"], "No start month", "2027-01")


def test_crude_doubles():
    out = parse_scenario("crude doubles")
    assert out["brent_change_pct"] == 100.0
    assert out["steel_inputs_change_pct"] == 0.0


def test_unsupported_material_becomes_an_assumption_note():
    out = parse_scenario("cement up 10%")
    assert (out["brent_change_pct"], out["steel_inputs_change_pct"]) == (0.0, 0.0)
    assert _has(out["assumptions"], "cement", "not a scenario driver")


@pytest.mark.parametrize("text, brent, steel, start, hold, fade, project", [
    ("oil falls 25% for two quarters from 2027-03 in P14, easing over 2 months", -25.0, 0.0, "2027-03", 6, 2, "P14"),
    ("a 30% rise in oil and steel up 10% for a year from March", 30.0, 10.0, "2027-03", 12, 4, "P15"),
    ("oil and steel up 20% in Q2 2027", 20.0, 20.0, "2027-04", 6, 4, "P15"),
    ("crude 1.5x from December", 50.0, 0.0, "2026-12", 6, 4, "P15"),
    ("TMT prices jump 12 percent, Brent halves", -50.0, 12.0, "2027-01", 6, 4, "P15"),
    ("conflict in the gulf: crude +40% lasting 9 months", 40.0, 15.0, "2027-01", 9, 4, "P15"),
])
def test_varied_phrasings(text, brent, steel, start, hold, fade, project):
    out = parse_scenario(text)
    got = (out["brent_change_pct"], out["steel_inputs_change_pct"], out["start_month"], out["hold_months"],
           out["fade_months"], out["project_id"])
    assert got == (brent, steel, start, hold, fade, project)


def test_values_outside_the_simulator_range_are_clamped_with_a_note():
    out = parse_scenario("crude up 500% for 60 months")
    assert out["brent_change_pct"] == 300.0
    assert out["hold_months"] == 36
    assert _has(out["assumptions"], "outside", "300")


def test_unlinked_figure_is_reported():
    linked, orphans = link_figures("prices up 10%. oil steady")
    assert linked == {} and orphans == [10.0]
    out = parse_scenario("prices up 10%. oil steady")
    assert _has(out["assumptions"], "could not be linked")


def test_empty_text_is_rejected():
    with pytest.raises(ValueError):
        parse_scenario("   ")


def test_output_feeds_run_scenario():
    spec = next(t for t in TOOL_SPECS if t["name"] == "run_scenario")
    args = scenario_args(parse_scenario("steel +10%"))
    assert set(args) == set(RUN_ARGS) <= set(spec["parameters"]["properties"])
    assert set(spec["parameters"]["required"]) <= set(args)


# ------------------------------------------------------------------------------------------------ LLM mode
def test_llm_reply_is_validated_and_used():
    reply = {"project_id": "P15", "brent_change_pct": 30, "steel_inputs_change_pct": 15, "start_month": "2027-01",
             "hold_months": 6, "fade_months": 4, "assumptions": ["War implies steel inputs +15%."]}
    llm = _llm(json.dumps(reply))
    out = parse_scenario("Iran war pushes oil up 30% for 6 months from Jan 2027", llm=llm)
    assert out["parsed_by"] == "llm"
    assert out["brent_change_pct"] == 30.0 and out["hold_months"] == 6
    assert out["assumptions"] == ["War implies steel inputs +15%."]
    assert llm.calls[0]["json_mode"] is True
    assert llm.calls[0]["messages"][1]["content"].startswith("Iran war")


def test_llm_reply_in_a_code_fence_is_accepted():
    reply = {"brent_change_pct": 100, "steel_inputs_change_pct": 0, "start_month": "2027-01", "hold_months": 6,
             "fade_months": 4, "assumptions": []}
    out = parse_scenario("crude doubles", llm=_llm("```json\n" + json.dumps(reply) + "\n```"))
    assert out["parsed_by"] == "llm" and out["brent_change_pct"] == 100.0


def test_invalid_json_from_llm_falls_back_to_rules():
    out = parse_scenario("brent +45% and steel 20%", llm=_llm("Sure! Brent goes up 45 percent."))
    assert out["parsed_by"] == "rules"
    assert (out["brent_change_pct"], out["steel_inputs_change_pct"]) == (45.0, 20.0)
    assert _has(out["assumptions"], "AI reply", "rules")


@pytest.mark.parametrize("bad", [
    {"brent_change_pct": 37, "steel_inputs_change_pct": 0, "start_month": "2027-01", "hold_months": 6,
     "fade_months": 4},                                                     # 37 is not in the text: invented
    {"brent_change_pct": "lots", "steel_inputs_change_pct": 0},             # wrong type
    {"brent_change_pct": 45, "steel_inputs_change_pct": 20, "start_month": "January"},   # bad month format
    ["not", "an", "object"],
])
def test_untrustworthy_llm_replies_fall_back_to_rules(bad):
    out = parse_scenario("brent +45% and steel 20%", llm=_llm(json.dumps(bad)))
    assert out["parsed_by"] == "rules"
    assert out["brent_change_pct"] == 45.0


def test_llm_values_are_clamped():
    reply = {"brent_change_pct": 500, "steel_inputs_change_pct": 0, "start_month": "2027-01", "hold_months": 6,
             "fade_months": 4, "assumptions": []}
    out = parse_scenario("crude up 500%", llm=_llm(json.dumps(reply)))
    assert out["parsed_by"] == "llm" and out["brent_change_pct"] == 300.0
    assert _has(out["assumptions"], "outside")


def test_llm_transport_error_falls_back_to_rules():
    out = parse_scenario("crude doubles", llm=FakeLLM(script=[]))         # FakeLLM raises LLMError when exhausted
    assert out["parsed_by"] == "rules" and out["brent_change_pct"] == 100.0


def test_parse_json_object():
    assert parse_json_object('{"a": 1}') == {"a": 1}
    assert parse_json_object("```json\n{\"a\": 1}\n```") == {"a": 1}
    assert parse_json_object("[1, 2]") is None
    assert parse_json_object("nope") is None
    assert parse_json_object(None) is None
