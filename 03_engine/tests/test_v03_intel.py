"""v0.3 intelligence layer (D18): external drivers, pattern memory, sales drivers. All data synthetic, effects planted."""
import math

import numpy as np
import pytest

from pi_engine import cases as C
from pi_engine import drivers as D
from pi_engine import intel_synth as S
from pi_engine import sales_drivers as SD


@pytest.fixture(scope="module")
def drv():
    d = S.drivers()
    return d, S.purchase_rates(d)


@pytest.fixture(scope="module")
def pts(drv):
    d, rates = drv
    ctrl = {"steel": d["steel_raw"], "cement": d["cement_dem"], "bitumen": None, "diesel": None}
    return {m: D.estimate(rates[m], d["brent"], ctrl[m], 2, m) for m in rates}


@pytest.fixture(scope="module")
def sales():
    us = S.units()
    return us, SD.fit(us)


# ------------------------------------------------------------------ external drivers
def test_pass_through_recovers_planted_elasticities(pts):
    for m, pt in pts.items():
        assert abs(pt.long_run - sum(S.TRUE_LAGS[m])) < 3 * pt.long_run_se, (m, pt.long_run, pt.long_run_se)


def test_response_is_linear_and_lagged():
    lvl = np.zeros(10)
    lvl[2] = 1.0                                                       # impulse in month 2
    r = D.response([0.5, 0.3, 0.1], lvl)
    assert r[2] == 0.5 and r[3] == 0.3 and r[4] == 0.1 and r[5] == 0 and r[:2].sum() == 0
    path = D.shock_path([f"m{i}" for i in range(10)], "m1", 0.3, 3, 2)
    assert np.allclose(D.response([0.2, 0.1], 2 * path), 2 * D.response([0.2, 0.1], path))
    assert not D.response([0.2, 0.1], np.zeros(10)).any()


def test_fixed_rate_share_shields_exposure():
    q, resp = np.full(4, 100.0), np.full(4, math.log(1.1))
    free = D.cost_impact(q, 1000.0, resp, np.zeros(4)).sum()
    assert math.isclose(D.cost_impact(q, 1000.0, resp, np.full(4, 0.4)).sum(), 0.6 * free)
    assert D.cost_impact(q, 1000.0, resp, np.ones(4)).sum() == 0


def test_monte_carlo_ordering_and_war_scenario_costs_more(pts, drv):
    _, rates = drv
    months = S.month_list("2026-12", "2028-06")
    exp = S.live_exposure(months)
    cur = {m: float(rates[m][-1]) for m in rates}
    lvl = D.shock_path(months, "2027-01", 0.30, 6, 4)
    a = D.simulate(pts, exp, cur, lvl, n=1000)
    b = D.simulate(pts, exp, cur, lvl, n=1000, control_lvl={"steel": D.shock_path(months, "2027-01", 0.15, 6, 4)})
    assert a["p10"] <= a["p50"] <= a["p90"] and b["p50"] > a["p50"]
    zero = D.simulate(pts, exp, cur, np.zeros(len(months)), n=200)
    assert zero["p90"] == 0
    draws = a["total_draws"]                    # the draws behind the percentiles, for draw-by-draw combination
    assert draws.shape == (1000,)
    assert np.percentile(draws, [10, 50, 90]).tolist() == [a["p10"], a["p50"], a["p90"]]


def test_levers():
    q, fixed = np.full(8, 100.0), np.zeros(8)
    resp = np.full(8, math.log(1.2))
    fb = D.lever_forward_buy(q, 1000.0, resp, fixed, start=0, storage_cap=250)
    assert fb["curve"][0]["net"] == 0 and fb["best"]["qty"] <= 250 and fb["best"]["net"] >= 0
    flat = np.full(8, math.log(1.2))                                    # a shock that never fades: deferring saves nothing
    d = D.lever_defer(q, 1000.0, flat, fixed, 3, 5000.0)
    assert math.isclose(d["impact_before"], d["impact_after"]) and math.isclose(d["net"], -15000.0)
    lock = D.lever_rate_lock(q, 1000.0, np.zeros(8), fixed, 0, 6, 0.02)
    assert math.isclose(lock["net"], -0.02 * 600 * 1000.0)


# ------------------------------------------------------------------ pattern memory
def test_case_search_basics():
    cb = C.CaseBase(S.case_base(), S.CASE_FEATURES)
    c0 = cb.cases[0]
    top = cb.search(c0["features"], k=1)[0]
    assert math.isclose(top["similarity"], 1.0) and top["project"] == c0["project"]
    assert all(n["project"] != c0["project"] for n in cb.search(c0["features"], k=10, exclude_project=c0["project"]))
    loose, tight = cb.repeated(c0["features"], 0.4), cb.repeated(c0["features"], 0.8)
    assert loose["cases"] >= tight["cases"] >= 1
    groups = C.CaseBase.by_action(cb.search(c0["features"], k=12, kind=c0["kind"]))
    assert sum(g["n"] for g in groups) == 12 and all(g["min"] <= g["median"] <= g["max"] for g in groups)


def test_situation_profiles_beat_equal_weights_leave_one_project_out():
    cb = C.CaseBase(S.case_base(), S.CASE_FEATURES)
    eq, pr = C.lopo_validation(cb), C.lopo_validation(cb, profiles=S.SITUATION_PROFILES)
    assert pr["improvement"] > eq["improvement"] and pr["improvement"] > 0.1
    for kind in ("sales-slowdown", "slab-cycle-slip"):
        assert pr["by_kind"][kind]["improvement"] > 0.15


# ------------------------------------------------------------------ sales drivers
def test_person_period_handles_censoring():
    u_sold = {"project": "A", "x": {f: 0.0 for f in SD.FEATURES}, "sold_month": 3, "months_observed": 10}
    u_open = {"project": "A", "x": {f: 0.0 for f in SD.FEATURES}, "sold_month": None, "months_observed": 5}
    X, y = SD.person_period([u_sold, u_open], SD.FEATURES, ["A"])
    assert len(y) == 4 + 5 and y[:4].tolist() == [0, 0, 0, 1] and y[4:].sum() == 0


def test_hazard_model_recovers_planted_effects(sales):
    _, m = sales
    for f in ("facing_E", "facing_W", "corner", "bedroom_width", "view_park", "rel_price"):
        c, se = m.coef(f)
        assert abs(c - S.TRUE_HAZARD[f]) < 3 * se, (f, c, se)


def test_slow_tower_gap_split(sales):
    us, m = sales
    pick = lambda p, tw, inv=False: [u for u in us if u["project"] == p and (u["tower"] != tw if inv else u["tower"] == tw)  # noqa: E731
                                     and u["typology"] == "2BHK"]
    slow = SD.explain_gap(m, pick("P15", "T3"), pick("P15", "T3", inv=True))
    assert slow["observed_ratio"] < 0.7 and slow["explained_factor"] < 0.9 and slow["unexplained_factor"] < 0.95
    assert "bedroom_width" in [c["feature"] for c in slow["contributions"][:2]]
    control = SD.explain_gap(m, pick("P14", "T3"), pick("P14", "T3", inv=True))
    assert 0.75 < control["unexplained_factor"] < 1.33


def test_c_index_and_lopo(sales):
    us, _ = sales
    toy = [{"sold_month": t, "months_observed": 10} for t in (1, 3, 5)] + [{"sold_month": None, "months_observed": 10}]
    assert SD.c_index(toy, [3, 2, 1, 0]) == 1.0 and SD.c_index(toy, [0, 1, 2, 3]) == 0.0
    assert SD.lopo(us)["mean"] > 0.55
