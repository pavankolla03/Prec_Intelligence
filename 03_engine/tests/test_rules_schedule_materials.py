import pytest

from pi_engine.cpm import Activity, cpm, crash_plan, status_update
from pi_engine.materials import reconcile
from pi_engine.matching import CatalogItem, MaterialMatcher
from pi_engine.optimize import SupplierOffer, optimise_procurement
from pi_engine.rules import RuleError, compile_expr


# ---------------------------------------------------------------- rules
def test_all_embedded_rule_tests_pass(rulebook):
    results = rulebook.test_all()
    assert results and all(ok for tests in results.values() for _, ok, _ in tests)


@pytest.mark.parametrize("expr", ["__import__('os').system('ls')", "a.b > 1", "x[0] > 1", "[y for y in z]",
                                  "lambda: 1", "open('f')", "a ** 1000"])
def test_rule_expressions_are_sandboxed(expr):
    with pytest.raises(RuleError):
        compile_expr(expr)


def test_version_selection_prefers_latest_approved(rulebook):
    active = {r.id: r.version for r in rulebook.active("2026-11-01")}
    assert active["MAT-001"] == 2                       # v1 is retired
    assert "MAT-001" not in {r.id for r in rulebook.active("2025-06-01")}   # v2 not yet effective, v1 retired


# ---------------------------------------------------------------- CPM
def _net():
    return {"A": Activity("A", "A", 10), "B": Activity("B", "B", 5, [("A", 0)]), "C": Activity("C", "C", 8, [("A", 0)]),
            "D": Activity("D", "D", 4, [("B", 0), ("C", 0)], crash_max=3, crash_cost_per_day=1000.0)}


def test_cpm_critical_path_and_float():
    r = cpm(_net())
    assert r.finish == 22 and r.critical == ["A", "C", "D"] and r.tf["B"] == pytest.approx(3)


def test_cycle_detection():
    acts = _net()
    acts["A"].preds = [("D", 0)]
    with pytest.raises(ValueError):
        cpm(acts)


def test_actual_dates_override_logic_and_crashing():
    acts = _net()
    acts["A"].actual_start, acts["A"].actual_finish = 0, 12          # finished 2 days late
    acts["C"].actual_start, acts["C"].remaining = 12, 6              # in progress
    durs, floors, fixed = status_update(acts, data_date=14)
    r = cpm(acts, durs, floors, fixed)
    assert r.es["C"] == 12 and r.finish == pytest.approx(12 + 2 + 6 + 4)
    plan = crash_plan(acts, durs, floors, target_finish=22, data_date=14, fixed=fixed)
    assert plan["fully_recovered"] and plan["plan"] == {"D": 2.0} and plan["cost"] == 2000.0


# ---------------------------------------------------------------- materials
def test_material_reconciliation_arithmetic():
    req = {"CEM": {"theoretical": 1000.0, "allowable": 1020.0, "allowable_pct": 0.02, "uom": "kg", "sources": ["x"]}}
    from datetime import date
    tx = [{"material": "CEM", "txn_type": "RECEIPT", "qty": 1200.0, "rate": 7.0, "txn_date": date(2026, 1, 5)},
          {"material": "CEM", "txn_type": "ISSUE", "qty": 1080.0, "rate": None, "txn_date": date(2026, 1, 20)},
          {"material": "CEM", "txn_type": "STOCK_COUNT", "qty": 100.0, "rate": None, "txn_date": date(2026, 1, 31)}]
    (ln,) = reconcile(req, tx, {"CEM": {"allowable": 50.0}})
    assert ln.wastage_pct == pytest.approx(0.08) and ln.excess_qty == pytest.approx(60.0)
    assert ln.excess_value_inr == pytest.approx(420.0) and ln.unaccounted_qty == pytest.approx(20.0)
    assert ln.surplus_qty == pytest.approx(1200 - 1080 - 50)


# ---------------------------------------------------------------- matching (master data without AI)
CATALOG = [CatalogItem("STL-FE500D-12", "steel", "TMT bar Fe500D 12 mm", {"steel_grade": "Fe500D", "dia_mm": 12}),
           CatalogItem("STL-FE500D-16", "steel", "TMT bar Fe500D 16 mm", {"steel_grade": "Fe500D", "dia_mm": 16}),
           CatalogItem("CEM-OPC53", "cement", "OPC 53 grade cement", {"cement_type": "OPC", "cement_grade": 53}),
           CatalogItem("CEM-PPC", "cement", "PPC cement", {"cement_type": "PPC"}),
           CatalogItem("SND-MSAND", "sand", "Manufactured sand (M-sand)", {"sand_type": "manufactured"}, ("robo sand",)),
           CatalogItem("AGG-20", "aggregate", "Coarse aggregate 20 mm", {"agg_size_mm": 20}),
           CatalogItem("AGG-12", "aggregate", "Coarse aggregate 12 mm", {"agg_size_mm": 12})]


def test_matcher_specs_drive_the_match():
    m = MaterialMatcher(CATALOG)
    r = m.match("TMT 12mm Fe500D (Vizag)")
    assert r.best_code == "STL-FE500D-12" and not r.needs_review and r.specs["brand"] == "vizag"
    assert m.match("OPC 53 Grade Cement - Ultratech").best_code == "CEM-OPC53"
    assert m.match("Robo Sand").method == "alias"
    assert m.match("Jelly 20 mm").best_code == "AGG-20"


def test_matcher_never_auto_merges_a_different_grade():
    m = MaterialMatcher(CATALOG)
    r = m.match("16 mm TMT Fe 500")                       # Fe500 is not Fe500D: different steel, human must decide
    assert r.needs_review and r.best_code is None
    m.confirm("16 mm TMT Fe 500", "STL-FE500D-16")        # after a QS decision the answer is deterministic
    assert m.match("16 mm TMT Fe 500").method == "alias"


# ---------------------------------------------------------------- optimisation
def test_procurement_milp_feasible_and_not_worse_than_baseline():
    offers = [SupplierOffer("INC", (100, 102, 104), (50, 50, 50), 1, 50.0),
              SupplierOffer("BULK", (97, 99, 101), (80, 80, 80), 30, 120.0)]
    res = optimise_procurement([20, 20, 20], offers, holding_cost=1.0, storage_cap=60, opening_stock=0, safety_stock=0)
    assert res["status"] == "optimal" and res["total_cost"] <= res["baseline_cost"] + 1e-6
    stock = 0.0
    for t in range(3):
        bought = sum(res["plan"][s][t] for s in res["plan"])
        stock += bought - 20
        assert stock == pytest.approx(res["inventory"][t], abs=1e-6) and stock >= -1e-6
        assert res["plan"]["BULK"][t] == pytest.approx(0, abs=1e-6) or res["plan"]["BULK"][t] >= 30 - 1e-6   # MOQ
