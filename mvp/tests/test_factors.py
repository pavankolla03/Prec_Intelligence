"""Factor engine: data map, effects vs planted truth, research agreement, towers, what-if and the tool handlers."""
import json

import pytest

from pi_mvp.data import synthetic_truth as T
from pi_mvp.factors import effects as E
from pi_mvp.factors import towers as TW
from pi_mvp.factors import whatif as W
from pi_mvp.factors.datamap import CATALOGUE_LINKS, DATA_MAP, MODEL_VARIABLES, MODELS
from pi_mvp.knowledge import catalogue
from pi_mvp.services import call_tool

# ------------------------------------------------------------------------------------------------ data map
def test_every_linked_factor_exists_in_the_catalogue():
    for fid in CATALOGUE_LINKS:
        assert catalogue.factor(fid)["id"] == fid


def test_every_planted_variable_is_mapped_to_its_model():
    for e in T.PLANTED:
        assert e.variable in DATA_MAP, e.variable
        assert e.model in DATA_MAP[e.variable]["models"], (e.variable, e.model)


def test_models_cover_the_four_modelled_targets():
    assert {m["target"] for m in MODELS.values()} == {"sales_velocity", "price_realisation", "cost", "schedule"}
    assert all(MODEL_VARIABLES[m] for m in MODELS)


# ------------------------------------------------------------------------------------------------ effects
@pytest.mark.parametrize("effect", T.PLANTED, ids=lambda e: f"{e.model}:{e.variable}")
def test_planted_effects_are_recovered(repo, effect):
    row = E.effect_in_model(repo, effect.model, effect.variable)
    assert (row["coef"] > 0) == (effect.effect > 0)
    assert abs(row["coef"] - effect.effect) < 3.5 * row["se"]


def test_all_effects_are_ranked_and_complete(repo):
    rows = E.all_effects(repo, "sales_velocity")
    assert len(rows) == len(MODEL_VARIABLES["sales_panel"]) + len(MODEL_VARIABLES["unit_hazard"])
    assert [abs(r["std_effect"]) for r in rows] == sorted((abs(r["std_effect"]) for r in rows), reverse=True)
    assert E.all_effects(repo, "cash") == []


def test_agreement_follows_the_research_sign(repo):
    hl = E.factor_effect(repo, "sales_velocity", "home_loan_rate")
    assert hl["research"]["sign"] == -1 and hl["agreement"] == "supported"
    assert hl["ci95"][0] < hl["coef"] < hl["ci95"][1]
    assert E._agreement(1, -0.5, -0.1) == "contradicted" and E._agreement(1, -0.1, 0.2) == "inconclusive"
    assert E._agreement(0, 0.1, 0.2) == "inconclusive"


def test_blend_sits_between_prior_and_data(repo):
    e = E.factor_effect(repo, "schedule", "approval_wait_days")
    lo, hi = sorted([e["std_effect"], e["research"]["prior_mean"]])
    assert lo - 1e-9 <= e["blended"]["mean"] <= hi + 1e-9


def test_factor_effect_rejects_bad_input(repo):
    with pytest.raises(ValueError):
        E.factor_effect(repo, "sales_velocity", "no_such_variable")
    with pytest.raises(ValueError):
        E.factor_effect(repo, "cost", "home_loan_rate")
    with pytest.raises(ValueError):
        E.factor_effect(repo, "profit", "home_loan_rate")


# ------------------------------------------------------------------------------------------------ towers
def test_tower_table_has_45_towers_with_outcomes(repo):
    table = TW.tower_table(repo)
    assert len(table) == 45
    assert all(t["sales_velocity"] and t["sales_velocity"] > 0 for t in table)


def test_tower_compare_ranks_and_filters(repo):
    c = TW.tower_compare(repo, "sales_velocity", k=5)
    assert len(c["towers"]) == 5 and c["towers"][0]["percentile"] == 1.0
    p15 = TW.tower_compare(repo, "sales_velocity", "P15")
    assert {t["tower"] for t in p15["towers"]} == {"T1", "T2", "T3"}
    slip = TW.tower_compare(repo, "schedule", k=45)["towers"]
    assert slip[0]["value"] <= slip[-1]["value"]                    # lower slip ranks first
    with pytest.raises(ValueError):
        TW.tower_compare(repo, "nonsense")


def test_attribution_adds_up_and_flags_the_planted_slow_tower(repo):
    pid, tower = T.S.SLOW_TOWER[:2]
    a = TW.attribution(repo, pid, tower)
    assert a["explained_log"] + a["unexplained_log"] == pytest.approx(a["gap_log"])
    assert sum(p["contribution"] for p in a["parts"]) == pytest.approx(a["explained_log"])
    assert a["unexplained_log"] < -0.2                                  # the cause no column explains
    prof = TW.tower_profile(repo, pid, tower)
    assert len(prof["similar"]) == 3 and all(s["tower"] for s in prof["similar"])


# ------------------------------------------------------------------------------------------------ what-if
def test_what_if_signs_and_ranges(repo, settings):
    w = W.what_if(repo, {"home_loan_rate": 1.0, "steel_pct": 15, "marketing_spend_pct": 20}, "P15", 12,
                  runs=500, settings=settings)
    i = w["impacts"]
    for k in ("sales_velocity", "price_realisation", "cost", "schedule", "cash"):
        assert i[k]["p10"] <= i[k]["p50"] <= i[k]["p90"]
    assert i["cost"]["p50"] > 0 and i["cash"]["p50"] < 0
    rate = next(c for c in w["changes"] if c["change"] == "home_loan_rate")
    mkt = next(c for c in w["changes"] if c["change"] == "marketing_spend_pct")
    assert rate["impacts"]["sales_velocity"] < 0 < mkt["impacts"]["sales_velocity"]


def test_what_if_research_only_factor_is_labelled(repo, settings):
    w = W.what_if(repo, {"F-SHK-URBFLOOD": 1.0}, "P15", 12, runs=300, settings=settings)
    assert w["changes"][0]["basis"] == "research prior"
    assert w["impacts"]["schedule"]["p50"] > 0
    with pytest.raises(ValueError):
        W.what_if(repo, {"made_up": 1.0}, "P15", settings=settings)
    with pytest.raises(ValueError):
        W.what_if(repo, {}, "P15", settings=settings)


def test_what_if_is_deterministic(repo, settings):
    a = W.what_if(repo, {"avg_discount_pct": 2}, "P15", runs=300, settings=settings)
    b = W.what_if(repo, {"avg_discount_pct": 2}, "P15", runs=300, settings=settings)
    assert a["impacts"] == b["impacts"]


# ------------------------------------------------------------------------------------------------ tools
@pytest.mark.parametrize("name,args", [
    ("factor_search", {"query": "vastu"}), ("factor_detail", {"factor_id": "F-MAC-EBLR"}),
    ("factor_detail", {"factor_id": "F-SHK-PANDEMIC"}),
    ("factor_effect", {"target": "schedule", "variable": "monsoon_overlap"}), ("all_effects", {"target": "cost"}),
    ("all_effects", {"target": "cash"}), ("tower_compare", {"target": "price_realisation"}),
    ("tower_profile", {"project_id": "P15", "tower": "T3"}),
    ("what_if", {"changes": {"brent_pct": 30}, "project_id": "P15"})])
def test_tools_return_the_standard_shape(repo, settings, name, args):
    out = call_tool(repo, settings, name, args)
    assert set(out) == {"tool", "project_id", "headline", "summary", "tables", "data", "evidence", "caveats"}
    assert out["tool"] == name and out["headline"]
    json.dumps(out)


def test_factor_search_marks_measurable_factors(repo, settings):
    hits = call_tool(repo, settings, "factor_search", {"query": "home loan"})["data"]["hits"]
    assert any(h["id"] == "F-MAC-EBLR" and h["measurable"] for h in hits)
