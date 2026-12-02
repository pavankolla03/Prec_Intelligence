"""Owner B: external drivers (run_scenario), pattern memory (find_similar_cases) and sales (sales_diagnosis).

Every test runs on the synthetic demo database from conftest, offline. The effects checked here are planted in the
synthetic generator (pi_engine.intel_synth), so the services must recover them.
"""
from __future__ import annotations

import json
import math

import pytest
from pi_engine.intel_synth import TRUE_LAGS

from pi_mvp.services import call_tool
from pi_mvp.services import cases as cases_svc
from pi_mvp.services import sales as sales_svc
from pi_mvp.services.cases import find_similar_cases
from pi_mvp.services.sales import booking_pace, sales_diagnosis
from pi_mvp.services.scenario import run_scenario

SHAPE = {"tool", "project_id", "headline", "summary", "tables", "data", "evidence", "caveats"}
STEEL_SPIKE = {"stage": 0.45, "steel_3m": 0.12, "brent_3m": 0.30}


def assert_shape(out: dict, tool: str) -> None:
    assert SHAPE <= set(out)
    assert out["tool"] == tool
    assert out["headline"] and out["summary"] and out["evidence"] and out["caveats"]
    for t in out["tables"]:
        assert set(t) == {"title", "columns", "rows"}
        assert all(len(row) == len(t["columns"]) for row in t["rows"])
    json.dumps(out)                                                  # JSON-serialisable for the agent and the API


# ================================================================== run_scenario
@pytest.fixture(scope="module")
def oil(repo, settings) -> dict:
    return run_scenario(repo, settings, "P15", brent_change_pct=30)


@pytest.fixture(scope="module")
def war(repo, settings) -> dict:
    return run_scenario(repo, settings, "P15", brent_change_pct=30, steel_inputs_change_pct=15)


def test_war_costs_more_than_oil_only(oil, war):
    assert_shape(war, "run_scenario")
    o, w = oil["data"]["totals"], war["data"]["totals"]
    assert 0 < o["p10"] < o["p50"] < o["p90"]
    assert 0 < w["p10"] < w["p50"] < w["p90"]
    assert w["p50"] > o["p50"] and w["p90"] > o["p90"]
    assert war["data"]["by_material"]["steel"]["p50"] > oil["data"]["by_material"]["steel"]["p50"]
    assert war["data"]["by_material"]["diesel"]["p50"] == pytest.approx(oil["data"]["by_material"]["diesel"]["p50"])


def test_zero_shock_gives_zero(repo, settings):
    out = run_scenario(repo, settings, "P15", brent_change_pct=0)
    t = out["data"]["totals"]
    assert t["p10"] == t["p50"] == t["p90"] == t["point"] == 0.0
    assert all(v == {"p10": 0.0, "p50": 0.0, "p90": 0.0} for v in out["data"]["by_material"].values())
    assert out["data"]["share_of_remaining"] == 0.0
    assert out["data"]["price_recovery"] is None


@pytest.mark.parametrize("args", [
    {"brent_change_pct": -81}, {"brent_change_pct": 301}, {"brent_change_pct": 30, "steel_inputs_change_pct": 400},
    {"brent_change_pct": 30, "steel_inputs_change_pct": -90}, {"brent_change_pct": float("nan")},
    {"brent_change_pct": 30, "start_month": "2027-13"}, {"brent_change_pct": 30, "start_month": "2029-01"},
    {"brent_change_pct": 30, "hold_months": -1}, {"brent_change_pct": 30, "fade_months": 2.5},
    {"brent_change_pct": 30, "hold_months": 0, "fade_months": 0},
    {"brent_change_pct": 0, "steel_inputs_change_pct": 15, "hold_months": 0, "fade_months": 0},
])
def test_out_of_range_inputs_raise(repo, settings, args):
    with pytest.raises(ValueError):
        run_scenario(repo, settings, "P15", **args)


def test_unknown_or_completed_project_raises(repo, settings):
    with pytest.raises(ValueError, match="unknown project"):
        run_scenario(repo, settings, "P99", brent_change_pct=30)
    with pytest.raises(ValueError, match="no remaining material plan"):
        run_scenario(repo, settings, "P01", brent_change_pct=30)


def test_registry_turns_validation_errors_into_messages(repo, settings):
    out = call_tool(repo, settings, "run_scenario", {"project_id": "P15", "brent_change_pct": 500})
    assert "error" in out and "outside the accepted range" in out["error"]


def test_levers_ranked_and_defer_bitumen_negative(war):
    levers = war["data"]["levers"]
    nets = [lv["net"] for lv in levers]
    assert nets == sorted(nets, reverse=True)
    defer = next(lv for lv in levers if lv["material"] == "bitumen")
    assert defer["net"] < 0 and defer["recommended"] is False
    lock = next(lv for lv in levers if lv["lever"].startswith("Rate contract"))
    assert lock["net"] > 0 and lock["recommended"] is True
    assert all(lv["recommended"] == (lv["net"] > 0) for lv in levers)
    verdicts = [row[-1] for row in war["tables"][-1]["rows"]]
    assert verdicts[-1] == "don't"


def test_price_recovery_matches_p50_and_slows_sales(war):
    pr = war["data"]["price_recovery"]
    assert pr["unsold_units"] > 0
    assert pr["price_rise"] == pytest.approx(war["data"]["totals"]["p50"] / pr["unsold_value"])
    assert 0 < pr["hazard_multiplier"] < 1


def test_pass_through_recovers_planted_elasticities(war):
    for e in war["data"]["elasticities"]:
        assert abs(e["long_run"] - sum(TRUE_LAGS[e["material"]])) < 3 * e["long_run_se"]
        assert e["months"] >= 100


def test_quarters_and_share_add_up(war):
    d = war["data"]
    assert sum(q["impact"] for q in d["by_quarter"]) == pytest.approx(d["totals"]["point"])
    assert d["share_of_remaining"] == pytest.approx(d["totals"]["p50"] / d["remaining_spend"])
    assert d["inputs"] == {"brent_change_pct": 30.0, "steel_inputs_change_pct": 15.0, "start_month": "2027-01",
                           "hold_months": 6, "fade_months": 4}


def test_seeded_and_shock_already_under_way(repo, settings, oil):
    again = run_scenario(repo, settings, "P15", brent_change_pct=30)
    assert again["data"]["totals"] == oil["data"]["totals"]
    started = run_scenario(repo, settings, "P15", brent_change_pct=30, start_month="2026-10")
    assert 0 < started["data"]["totals"]["p50"] < oil["data"]["totals"]["p50"]     # part of the shock already passed


# ================================================================== find_similar_cases
def test_live_situation_is_derived_from_data(repo, settings):
    out = find_similar_cases(repo, settings, "steel-spike")
    assert_shape(out, "find_similar_cases")
    assert out["project_id"] == "P15"
    sit, src = out["data"]["situation"], out["data"]["situation_sources"]
    tasks = repo.schedule("P15")
    stage = sum(t["actual_pct"] * t["duration"] for t in tasks) / sum(t["duration"] for t in tasks)
    rates, drv = repo.purchase_rates(), repo.driver_index()
    units = repo.units("P15")
    recent = sum(1 for u in units if u["sold_month"] is not None and u["sold_month"] >= u["months_observed"] - 6)
    assert sit["stage"] == pytest.approx(stage)
    assert sit["steel_3m"] == pytest.approx(rates["steel"][-1] / rates["steel"][-4] - 1)
    assert sit["brent_3m"] == pytest.approx(drv["brent"][-1] / drv["brent"][-4] - 1)
    assert sit["sales_vs_plan"] == pytest.approx(recent / 54)
    assert sit["monsoon"] == 0.0                                                    # data date is November
    assert 0.8 < sit["cpi"] < 1.2
    for f in ("stage", "steel_3m", "brent_3m", "cpi", "sales_vs_plan", "monsoon"):
        assert src[f].startswith("derived"), f
    for f, v in {"spi": 0.93, "collection_delay": 42.0, "labour_gap": 0.05}.items():
        assert sit[f] == v and src[f].startswith("default")


def test_cases_report_repeated_counts_and_outcomes_by_action(repo, settings):
    out = find_similar_cases(repo, settings, "steel-spike", situation=STEEL_SPIKE, k=8)
    d = out["data"]
    assert d["repeated"]["cases"] >= 3 and len(d["repeated"]["projects"]) >= 2
    assert out["headline"].startswith(f"Yes: {d['repeated']['cases']} similar")
    assert len(d["neighbours"]) == 8 and all(n["project"] != "P15" for n in d["neighbours"])
    assert sum(a["n"] for a in d["by_action"]) == 8
    for a in d["by_action"]:
        assert a["min"] <= a["median"] <= a["max"] and a["takeaway"]
    medians = [a["median"] for a in d["by_action"]]
    assert medians == sorted(medians)                                  # cost outcomes: lower is better, best first
    assert d["by_action"][-1]["action"] == "no action"                 # planted: waiting cost the most
    assert all(d["situation_sources"][f] == "given" for f in STEEL_SPIKE)


def test_sales_slowdown_best_first_is_highest_booking_gain(repo, settings):
    out = find_similar_cases(repo, settings, "sales-slowdown", situation={"sales_vs_plan": 0.55})
    medians = [a["median"] for a in out["data"]["by_action"]]
    assert medians == sorted(medians, reverse=True)
    assert out["data"]["by_action"][-1]["action"] == "no action"
    assert out["data"]["better"] == "higher"


@pytest.mark.parametrize("kind", ["steel-spike", "slab-cycle-slip", "sales-slowdown"])
def test_profile_weighted_lopo_beats_equal_weights(repo, settings, kind):
    val = find_similar_cases(repo, settings, kind)["data"]["validation"]
    assert val["n"] >= 20
    assert val["improvement_profile"] > val["improvement_equal"]
    assert cases_svc.validation(repo) is cases_svc.validation(repo)               # cached per process


@pytest.mark.parametrize("kwargs", [
    {"kind": "flood"}, {"kind": "steel-spike", "situation": {"weather": 1}},
    {"kind": "steel-spike", "situation": {"stage": "high"}}, {"kind": "steel-spike", "k": 0},
    {"kind": "steel-spike", "project_id": "P99"},
])
def test_case_search_rejects_bad_inputs(repo, settings, kwargs):
    with pytest.raises(ValueError):
        find_similar_cases(repo, settings, **kwargs)


# ================================================================== sales_diagnosis
@pytest.fixture(scope="module")
def diagnosis(repo, settings) -> dict:
    return sales_diagnosis(repo, settings, "P15")


def test_slowest_group_is_p15_t3_2bhk_with_planted_gap(diagnosis):
    assert_shape(diagnosis, "sales_diagnosis")
    d = diagnosis["data"]
    assert (d["pace"][0]["tower"], d["pace"][0]["typology"]) == ("T3", "2BHK")
    assert d["group"] == {"tower": "T3", "typology": "2BHK", "label": "T3 2BHK", "chosen_by": "slowest booking pace",
                          "reference": "2BHK in T1, T2"}
    gap = d["gap"]
    assert gap["observed_ratio"] < 1
    assert gap["explained_factor"] < 1                                  # narrower bedrooms, more west-facing stacks
    assert gap["unexplained_factor"] < 0.95                             # planted: a cause outside the attributes
    paces = [g["pace"] for g in d["pace"]]
    assert paces == sorted(paces)


def test_explicit_group_matches_automatic_choice(repo, settings, diagnosis):
    out = sales_diagnosis(repo, settings, "P15", tower="t3", typology="2bhk")
    assert out["data"]["gap"]["observed_ratio"] == pytest.approx(diagnosis["data"]["gap"]["observed_ratio"])
    assert out["data"]["group"]["chosen_by"] == "your selection"


def test_effects_have_planted_signs(diagnosis):
    eff = {e["feature"]: e for e in diagnosis["data"]["effects"]}
    assert eff["facing_E"]["speed"] > 1 and eff["facing_E"]["lo"] > 1
    assert eff["facing_W"]["speed"] < 1 and eff["facing_W"]["hi"] < 1
    assert eff["facing_E"]["price_equivalent"] > 0 > eff["facing_W"]["price_equivalent"]
    assert eff["rel_price"]["per_step"]["speed"] < 1                   # dearer flats sell slower


def test_recommendations(diagnosis):
    rec = diagnosis["data"]["recommendations"]
    ratio, bp = diagnosis["data"]["gap"]["observed_ratio"], diagnosis["data"]["price_coef"]
    assert rec["price_change_to_restore"] == pytest.approx(math.exp(math.log(1 / ratio) / bp) - 1)
    assert rec["price_change_to_restore"] < 0
    stacks = rec["target_stacks"]
    assert stacks and all(s["unsold"] > 0 and s["stack"].startswith("T3 stack") for s in stacks)
    speeds = [s["relative_speed"] for s in stacks]
    assert speeds == sorted(speeds) and speeds[0] < 1
    assert any("West-facing" in line for line in rec["design_brief"])
    assert diagnosis["data"]["validation"]["c_index_mean"] > 0.55


def test_tower_only_and_typology_only_groups(repo, settings):
    tower = sales_diagnosis(repo, settings, "P15", tower="T3")["data"]
    assert tower["group"]["reference"] == "towers T1, T2" and tower["gap"]["observed_ratio"] < 1
    typ = sales_diagnosis(repo, settings, "P15", typology="3BHK")["data"]
    assert typ["group"]["reference"] == "2BHK"


def test_booking_pace_counts_flat_months():
    units = [{"sold_month": 0, "months_observed": 10}, {"sold_month": 3, "months_observed": 10},
             {"sold_month": None, "months_observed": 10}]
    assert booking_pace(units) == pytest.approx(2 / (1 + 4 + 10))
    assert booking_pace([]) == 0.0


def test_sales_model_cached_and_inputs_validated(repo, settings):
    assert sales_svc.fitted_model(repo) is sales_svc.fitted_model(repo)
    for kwargs in ({"tower": "T9"}, {"typology": "4BHK"}):
        with pytest.raises(ValueError):
            sales_diagnosis(repo, settings, "P15", **kwargs)
    with pytest.raises(ValueError, match="unknown project"):
        sales_diagnosis(repo, settings, "P99")


@pytest.mark.parametrize("name,args", [
    ("run_scenario", {"project_id": "P15", "brent_change_pct": 30, "steel_inputs_change_pct": 15}),
    ("find_similar_cases", {"kind": "slab-cycle-slip"}),
    ("sales_diagnosis", {"project_id": "P15", "tower": "T3", "typology": "2BHK"}),
])
def test_tools_run_through_the_registry(repo, settings, name, args):
    assert_shape(call_tool(repo, settings, name, args), name)



# ================================================================== combined figures (no arithmetic left to the LLM)
def test_loss_after_the_shock_is_combined_draw_by_draw(repo, settings, war):
    from pi_mvp.services.loss import loss_outlook
    after, totals = war["data"]["loss_after_shock"], war["data"]["totals"]
    base = loss_outlook(repo, settings, "P15")
    assert after["before"]["p50"] == pytest.approx(base["data"]["forecast_loss"], abs=1)       # the same simulation
    assert after["p10"] < after["p50"] < after["p90"] and after["p50"] > after["before"]["p50"]
    assert after["p_loss"] >= after["p_loss_before"]
    assert "Forecast loss after the shock" in war["headline"] and war["summary"][0].startswith("Forecast loss after")
    assert any("counted twice" in c for c in war["caveats"])
    # the tool prints the combined figure, so the model can quote it; percentiles do not add (P90 + P90 > P90)
    from pi_mvp.grounding import check
    assert check(f"Loss after the shock ₹{after['p50'] / 1e7:.2f} Cr at P50", [war])["grounded"]
    hand_p90 = after["before"]["p90"] + totals["p90"]
    assert hand_p90 > after["p90"] * 1.01
    assert not check(f"₹{hand_p90 / 1e7:.2f} Cr in the worst case", [war])["grounded"]


def test_the_scenario_gives_the_past_case_situation_it_implies(repo, oil, war):
    from pi_mvp.services.scenario import similar_cases_situation
    assert oil["data"]["implied_3m_change"]["steel"] == pytest.approx(0.040, abs=0.002)        # oil alone moves steel
    assert war["data"]["implied_3m_change"]["steel"] == pytest.approx(0.140, abs=0.002)        # not the raw 15%
    assert war["data"]["implied_3m_change"]["brent"] == pytest.approx(0.30)
    assert war["data"]["similar_cases_situation"] == similar_cases_situation(repo, "P15", 30, 15)
    assert oil["data"]["similar_cases_situation"]["steel_3m"] == pytest.approx(0.0396, abs=0.001)
    assert similar_cases_situation(repo, "P15", -20) == {}                                     # falls: today's data


def test_war_scenario_matches_the_engine_reference(war):
    """Parity with 03_engine intelligence_v03.md, scenario B "war" (Brent +30%, steel inputs +15%, from 2027-01).
    Price recovery deviates on purpose (see SPEC: per-sft flat prices halve the unsold value)."""
    lakh = 1e5
    assert war["data"]["totals"]["p50"] == pytest.approx(121.9 * lakh, rel=0.015)
    assert war["data"]["by_material"]["steel"]["p50"] == pytest.approx(91.0 * lakh, rel=0.015)
    net = {lv["lever"].split(" ")[0]: lv["net"] for lv in war["data"]["levers"]}
    assert net["Rate"] == pytest.approx(75.3 * lakh, rel=0.02)
    assert net["Forward-buy"] == pytest.approx(18.9 * lakh, rel=0.03)
    assert net["Defer"] == pytest.approx(-2.3 * lakh, abs=0.2 * lakh)
    price = war["data"]["price_recovery"]
    assert price["unsold_units"] == 167 and 0.0080 <= price["price_rise"] <= 0.0095    # reference 0.44%: documented


def test_case_counts_are_labelled_with_their_scope(repo, settings):
    out = find_similar_cases(repo, settings, "steel-spike", "P15")
    d = out["data"]
    assert d["n_episodes_all_kinds"] == sum(d["case_counts_by_kind"].values()) == 114
    assert d["n_episodes_of_kind"] == d["case_counts_by_kind"]["steel-spike"] == 33
    assert out["headline"].startswith("33 steel-spike episodes recorded in")
    assert "none is close to P15's current situation" in out["headline"]
    assert out["evidence"][0].startswith("Case base: 114 recorded episodes of all kinds (")
    assert "33 steel-spike" in out["evidence"][0]
    from pi_mvp.grounding import check
    assert check("114 steel-spike episodes", [out])["mislabelled"] == ["114"]
    assert check("33 steel-spike episodes", [out])["grounded"]


def test_typical_onset_is_shown_only_when_nothing_is_close(repo, settings):
    today = find_similar_cases(repo, settings, "steel-spike", "P15")
    typical = today["data"]["typical_onset"]
    assert typical and typical["repeated"]["cases"] > 0 and "steel_3m" in typical["features"]
    assert any(line.startswith("At a typical steel-spike onset") for line in today["summary"])
    given = find_similar_cases(repo, settings, "steel-spike", "P15", situation=STEEL_SPIKE)
    assert given["data"]["typical_onset"] is None and given["headline"].startswith("Yes:")


def test_completed_project_sales_get_no_live_price_advice(repo, settings):
    out = sales_diagnosis(repo, settings, "P01")
    assert not any("Price alone" in line or "Target stacks" in line for line in out["summary"])
    assert out["data"]["recommendations"]["target_stacks"] == [] and any("retrospective" in c for c in out["caveats"])
    live = sales_diagnosis(repo, settings, "P15", tower="T3", typology="3BHK")
    assert all(st["relative_speed"] < 1.0 for st in live["data"]["recommendations"]["target_stacks"])
    assert "chosen by your selection" in live["summary"][0] or "chosen by your selection" in " ".join(live["summary"])
