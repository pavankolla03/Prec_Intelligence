"""Tests for the factor-engine validation: estimators, recovery of planted effects, held-out checks, the tool."""
import importlib.util
import sys

import numpy as np
import pytest

from pi_mvp import services
from pi_mvp.data import synthetic_truth as T
from pi_mvp.factors import validation as V

ROOT = V.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def report(repo):
    return V.build_report(repo)


# ------------------------------------------------------------------------------------------------ estimators
def test_ols_recovers_a_known_line():
    rng = np.random.default_rng(3)
    X = rng.normal(size=(4000, 2))
    y = 1.0 + 0.5 * X[:, 0] - 0.25 * X[:, 1] + rng.normal(0, 0.1, 4000)
    b, se = V.ols(y, X)
    assert b == pytest.approx([0.5, -0.25], abs=3 * se.max()) and se.max() < 0.01


def test_poisson_fit_and_clustered_errors_recover_a_known_rate():
    rng = np.random.default_rng(4)
    x = rng.normal(size=6000)
    groups = np.repeat(np.arange(60), 100)
    y = rng.poisson(np.exp(0.4 + 0.3 * x)).astype(float)
    A = np.column_stack([np.ones(6000), x])
    b, se = V.poisson_clustered(y, A, groups)
    assert abs(b[1] - 0.3) < 3 * se[1] and abs(b[0] - 0.4) < 3 * se[0]


def test_poisson_deviance_is_zero_for_a_perfect_fit_and_grows_with_error():
    y = np.array([0.0, 1.0, 3.0, 5.0])
    assert V.poisson_deviance(y, y + 1e-12) == pytest.approx(0.0, abs=1e-6)
    assert V.poisson_deviance(y, np.full(4, 2.0)) > V.poisson_deviance(y, np.array([0.5, 1.0, 3.0, 4.0]))


# ------------------------------------------------------------------------------------------------ recovery
def test_every_planted_effect_has_one_recovery_row(report):
    keys = [(r["model"], r["variable"]) for r in report["recovery"]]
    assert keys == [(e.model, e.variable) for e in T.PLANTED]
    assert {r["target"] for r in report["recovery"]} == {t for t in T.TRUTH if T.TRUTH[t]}


def test_planted_effects_are_recovered_with_the_right_sign(report):
    rows = report["recovery"]
    assert all(r["sign_ok"] for r in rows), [r["variable"] for r in rows if not r["sign_ok"]]
    assert all(r["within_3se"] for r in rows), [r["variable"] for r in rows if not r["within_3se"]]
    assert report["summary"]["covered"] >= 0.9 * len(rows)


def test_recovery_rows_are_internally_consistent(report):
    for r in report["recovery"]:
        lo, hi = r["ci95"]
        assert lo < r["estimate"] < hi and r["se"] > 0
        assert r["covered"] == (lo <= r["truth"] <= hi)
        assert r["z"] == pytest.approx((r["estimate"] - r["truth"]) / r["se"])


def test_summary_counts_and_lists_the_misses():
    rows = [{"target": "cost", "model": "m", "variable": "a", "covered": True, "sign_ok": True, "within_3se": True},
            {"target": "cost", "model": "m", "variable": "b", "covered": False, "sign_ok": True, "within_3se": True},
            {"target": "schedule", "model": "n", "variable": "c", "covered": False, "sign_ok": False,
             "within_3se": False}]
    s = V.recovery_summary(rows)
    assert (s["n"], s["covered"], s["sign_ok"], s["within_3se"]) == (3, 1, 2, 2)
    assert s["missed"] == ["m.b", "n.c"] and s["by_target"]["cost"]["n"] == 2


def test_a_wrong_estimate_is_flagged_not_hidden():
    row = V._entry("cost_overrun", "escalation_clause", est=0.05, se=0.005, n=100, method="test")   # truth is -0.03
    assert not row["covered"] and not row["sign_ok"] and not row["within_3se"] and row["z"] > 10


# ------------------------------------------------------------------------------------------------ held-out projects
def test_leave_one_project_out_beats_the_baselines(report):
    checks = report["lopo"]
    assert [c["n_projects"] for c in checks.values()] == [15, 14, 14]
    for c in checks.values():
        assert c["model_mae"] < c["baseline_mae"] and c["skill"]["mae"] > 0
        assert c["projects_won"] > c["n_projects"] / 2
        assert len(c["folds"]) == c["n_projects"] and sum(f["n"] for f in c["folds"]) == c["n_rows"]
    assert checks["sales_panel"]["model_deviance"] < checks["sales_panel"]["baseline_deviance"]


def test_project_final_cost_error_is_reported(report):
    e = report["lopo"]["cost_overrun"]["project_final_cost_error"]
    assert 0 < e["model_mape"] < e["baseline_mape"] < 0.2 and e["n_projects"] == 14


def test_the_report_is_deterministic(repo, report):
    again = V.build_report(repo)
    assert again["recovery"] == report["recovery"] and again["lopo"] == report["lopo"]


# ------------------------------------------------------------------------------------------------ tool and files
def test_validation_report_tool_has_the_common_shape_and_grounded_numbers(repo, settings, report):
    out = V.validation_report(repo, settings)
    assert set(out) == {"tool", "project_id", "headline", "summary", "tables", "data", "evidence", "caveats"}
    assert out["tool"] == "validation_report" and out["project_id"] is None
    s = report["summary"]
    assert f"{s['covered']} of {s['n']}" in out["headline"]
    assert [t["title"] for t in out["tables"]][0].startswith("Planted effects")
    assert len(out["tables"][0]["rows"]) == len(T.PLANTED)
    assert out["data"]["summary"]["n"] == len(T.PLANTED)
    assert V.cached_report(repo) is V.cached_report(repo)


def test_the_tool_is_registered_and_callable(repo, settings):
    assert services.tool_available("validation_report")
    out = services.call_tool(repo, settings, "validation_report", {})
    assert out["tool"] == "validation_report" and "planted effects" in out["headline"]


def test_markdown_report_has_every_section_and_effect(report, tmp_path):
    md = V.render_markdown(report)
    for part in ("# Validation report", "## Verdict", "## Every planted effect", "## Leave-one-project-out",
                 "sales_panel", "cost_overrun", "schedule_slip"):
        assert part in md
    assert all(f"| {e.variable} |" in md for e in T.PLANTED if e.model in ("cost_overrun", "price_realisation"))
    path = V.write_report(report, tmp_path / "deep" / "validation_v4.md")
    assert path.read_text(encoding="utf-8") == md


def test_script_writes_the_report(demo_db, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("PI_DB_URL", f"sqlite:///{demo_db}")
    spec = importlib.util.spec_from_file_location("validate_v4", ROOT / "scripts" / "validate_v4.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules["validate_v4"] = module
    spec.loader.exec_module(module)
    target = tmp_path / "validation_v4.md"
    assert module.main(["--out", str(target)]) == 0
    assert target.read_text(encoding="utf-8").startswith("# Validation report")
    assert "planted effects fall inside" in capsys.readouterr().out
