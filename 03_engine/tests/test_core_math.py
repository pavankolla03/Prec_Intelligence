import math

import pytest

from pi_engine.bayes import BayesianEAC, ErrorCalibration, calibrate_cpi_errors, normal_update, partial_pool
from pi_engine.evm import earned_schedule, evm
from pi_engine.montecarlo import simulate_final_cost
from pi_engine.reference_class import (Comparable, kish_n_eff, median_ci_ranks, prob_sample_max_exceeds_quantile,
                                       reference_class)
from pi_engine.units import MaterialProps, UnitError, convert, normalise_unit, steel_kg_per_m


# ---------------------------------------------------------------- units
@pytest.mark.parametrize("text,code", [("Cum", "m3"), ("cu.m", "m3"), ("m³", "m3"), ("SFT", "sqft"), ("Sq.Ft", "sqft"),
                                       ("MT", "t"), ("Rmt", "m"), ("Nos.", "nos"), ("Bags", "bag"), ("cft", "cft")])
def test_unit_aliases(text, code):
    assert normalise_unit(text) == code


def test_conversions():
    assert convert(100, "cft", "m3") == pytest.approx(2.8316846592)
    assert convert(1, "brass", "cft") == pytest.approx(100.0)
    assert convert(20, "bag", "kg", MaterialProps(kg_per_bag=50)) == pytest.approx(1000.0)
    assert steel_kg_per_m(12) == pytest.approx(144 / 162.2, rel=1e-3)          # the site rule d^2/162
    assert convert(10, "m", "kg", MaterialProps(kg_per_m=steel_kg_per_m(12))) == pytest.approx(8.878, rel=1e-3)
    with pytest.raises(UnitError):
        convert(1, "bag", "kg")                                                 # no bag weight -> refuse, never guess
    with pytest.raises(UnitError):
        normalise_unit("lorry")


# ---------------------------------------------------------------- EVM / earned schedule
def test_evm_textbook():
    r = evm(bac=100, pv=50, ev=40, ac=45)
    assert r.cpi == pytest.approx(40 / 45)
    assert r.spi == pytest.approx(0.8)
    assert r.eac_cpi == pytest.approx(112.5)
    assert r.eac_budget == pytest.approx(105.0)
    assert r.tcpi_bac == pytest.approx(60 / 55)


def test_earned_schedule_interpolation():
    es = earned_schedule([10, 25, 45, 70, 100], ev=40, actual_time=3)
    assert es["es"] == pytest.approx(2.75)
    assert es["spi_t"] == pytest.approx(2.75 / 3)
    assert es["ieac_t"] == pytest.approx(5 / (2.75 / 3))


# ---------------------------------------------------------------- small-sample statistics
def test_order_statistics_for_15_projects():
    lo, hi, cov = median_ci_ranks(15, 0.95)
    assert (lo, hi) == (4, 12) and cov == pytest.approx(0.96484, abs=1e-4)
    assert prob_sample_max_exceeds_quantile(15, 0.9) == pytest.approx(1 - 0.9 ** 15)
    assert kish_n_eff([1.0] * 15) == pytest.approx(15)


def test_reference_class_gates_and_weights():
    base = {"project_type": "villa", "quality_grade": "premium", "built_up_area_sqft": 4000, "floors_above_ground": 2,
            "location_zone": "W", "structural_system": "rcc_frame", "contract_scope": "turnkey"}
    comps = [Comparable("A", dict(base), 0.10), Comparable("B", dict(base, built_up_area_sqft=4400), 0.12),
             Comparable("C", dict(base, project_type="apartment", built_up_area_sqft=40000, floors_above_ground=6), 0.02),
             Comparable("D", dict(base, contract_scope="labour_only"), 0.50)]
    rc = reference_class(base, comps)
    assert [x[0] for x in rc.excluded] == ["D"]                       # dissimilar contract scope never compared
    assert rc.weights["A"] > rc.weights["C"] and rc.n_eff < 3
    assert rc.p10 < rc.p50 < rc.p90


# ---------------------------------------------------------------- Bayesian updating
def test_normal_update_limits():
    m, v, w = normal_update(0.10, 0.01, 0.20, 0.01)
    assert m == pytest.approx(0.15) and v == pytest.approx(0.005) and w == pytest.approx(0.5)
    m, _, w = normal_update(0.10, 0.01, 0.30, 1e9)                       # useless observation -> prior
    assert m == pytest.approx(0.10, abs=1e-6) and w < 1e-6


def test_partial_pool_shrinks_toward_grand_mean():
    res = partial_pool({"a": [0.30, 0.32, 0.28], "b": [0.0, 0.02, -0.02], "c": [0.10]})
    assert 0.0 <= res["c"].shrink_factor <= 1.0
    for g, r in res.items():
        lo, hi = sorted([r.raw_mean, r.shrunk_mean])
        assert lo - 1e-12 <= r.shrunk_mean <= hi + 1e-12


def test_calibration_variance_is_non_increasing_and_forecast_sane():
    traj = {f"P{i}": [(x / 10, 0.05 + 0.01 * i * (1 - x / 10)) for x in range(1, 10)] for i in range(8)}
    finals = {f"P{i}": 0.06 + 0.002 * i for i in range(8)}
    cal = calibrate_cpi_errors(traj, finals)
    assert all(b <= a + 1e-12 for a, b in zip(cal.var, cal.var[1:]))
    fc = BayesianEAC(cal).forecast(bac=100.0, ev=50.0, ac=55.0, prior_mean=0.08, prior_var=0.004, contingency_pct=0.05)
    assert fc.p10 <= fc.p50 <= fc.p90 and fc.p10 >= 55.0
    assert 0 < fc.weight_on_progress < 1 and 0 <= fc.prob_over_contingency <= fc.prob_over_budget <= 1


def test_calibration_tiny_error_means_trust_progress():
    cal = ErrorCalibration([0.1, 0.9], [0.0, 0.0], [1e-8, 1e-8], [10, 10], [])
    fc = BayesianEAC(cal).forecast(100.0, 50.0, 60.0, prior_mean=0.0, prior_var=0.01)
    assert fc.weight_on_progress > 0.999 and fc.p50 == pytest.approx(120.0, rel=1e-3)


# ---------------------------------------------------------------- Monte Carlo
def test_monte_carlo_degenerate_and_contributions():
    r = simulate_final_cost(10.0, {"a": 50.0, "b": 40.0}, {"a": (math.log(1.1), 0.0), "b": (0.0, 0.0)}, bac=100.0, rho=0.0, n=1000)
    assert r["p50"] == pytest.approx(10 + 55 + 40)
    r = simulate_final_cost(10.0, {"a": 50.0, "b": 40.0}, {"a": (0.0, 0.2), "b": (0.0, 0.1)}, bac=100.0, rho=0.3, n=20000)
    assert sum(r["variance_contribution"].values()) == pytest.approx(1.0, abs=1e-6)
    assert r["variance_contribution"]["a"] > r["variance_contribution"]["b"]
