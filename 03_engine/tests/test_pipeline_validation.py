from pi_engine.pipeline import analyse, history
from pi_engine.synth import LIVE
from pi_engine.validation import lopo_backtest


def test_live_analysis_finds_planted_problems(dataset, norms, rulebook):
    res = analyse(dataset, LIVE, norms, rulebook)
    fc = res["forecast"]
    assert fc.p10 <= fc.p50 <= fc.p90 and fc.p10 >= res["now"]["ac"]
    fired = {(a.rule_id, a.subject_ref) for a in res["alerts"]}
    assert ("PRC-002", "invoice_line:INV-P16-STL-FE500D-05") in fired          # planted duplicate invoice
    assert any(r == "PRC-001" and "CEM-OPC53-07" in s for r, s in fired)      # planted overpriced cement
    assert ("MAT-001", "material:STL-FE500D") in fired                         # planted steel wastage
    assert any(r == "SCH-003" for r, _ in fired)                               # internal plastering drives delay
    assert any(i.check_code == "DQ-DUP-DOC" for i in res["dq_issues"])
    assert "P16" not in res["training_projects"]


def test_analysis_is_deterministic(dataset, norms, rulebook):
    a = analyse(dataset, LIVE, norms, rulebook)
    b = analyse(dataset, LIVE, norms, rulebook)
    assert a["inputs_sha256"] == b["inputs_sha256"] and a["forecast"].p50 == b["forecast"].p50


def test_lopo_has_no_leakage(dataset):
    bt = lopo_backtest(dataset, n_boot=200)
    assert bt["projects"], "back-test produced no folds"
    for held_out, fold in bt["folds"].items():
        assert held_out not in fold["training"]
    # history() for a fold must not contain the held-out project
    some = bt["projects"][0]
    h = history(dataset, bt["folds"][some]["training"])
    assert some not in h.finals and some not in h.trajectories
    for m in ("approved_budget", "cpi_eac", "reference_class", "bayes_blend"):
        assert m in bt["overall"]
