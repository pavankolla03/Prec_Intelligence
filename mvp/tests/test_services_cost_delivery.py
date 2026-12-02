"""Tests for owner A: loss_outlook, delivery_outlook and list_projects.

The synthetic database plants known effects (pi_mvp.data.ccs_demo): head overrun means, activity slip ratios, one
work order committed 8% above its budget line, and two work orders billed ahead of physical progress. These tests
check that the engines find exactly those effects, plus the basic laws every forecast must obey.
"""
from __future__ import annotations

import json
import time

import pytest

from pi_mvp.data.ccs_demo import HEAD_OVERRUN, SLIP
from pi_mvp.services import call_tool
from pi_mvp.services import delivery as delivery_mod
from pi_mvp.services.delivery import delivery_outlook, slip_ratios
from pi_mvp.services.loss import loss_outlook, overrun_memory
from pi_mvp.services.portfolio import list_projects

SHAPE = {"tool", "project_id", "headline", "summary", "tables", "data", "evidence", "caveats"}


def _assert_shape(out: dict, tool: str) -> None:
    assert SHAPE <= set(out), out.get("error")
    assert out["tool"] == tool
    json.dumps(out, allow_nan=False)                         # serialisable, no NaN/inf
    for t in out["tables"]:
        assert {"title", "columns", "rows"} <= set(t)
        assert all(len(r) == len(t["columns"]) for r in t["rows"])


@pytest.fixture(scope="module")
def loss(repo, settings) -> dict:
    return loss_outlook(repo, settings, "P15")


@pytest.fixture(scope="module")
def delivery(repo, settings) -> dict:
    delivery_mod.clear_cache()
    return delivery_outlook(repo, settings, "P15")


# --------------------------------------------------------------------------- loss: planted effects
def test_overrun_memory_recovers_planted_head_means(repo):
    heads = overrun_memory(repo)["heads"]
    for head, planted in HEAD_OVERRUN.items():
        assert heads[head]["n"] == 14
        assert abs(heads[head]["mean"] - planted) < 0.03, (head, heads[head]["mean"], planted)
        assert heads[head]["p10"] < heads[head]["mean"] < heads[head]["p90"]
    by_mean = sorted(HEAD_OVERRUN, key=lambda h: -heads[h]["mean"])
    by_rate = sorted(HEAD_OVERRUN, key=lambda h: -heads[h]["rate"])
    assert set(by_mean[:2]) == {"FIN", "EXT"}                # the riskiest heads
    assert set(by_rate[:2]) == {"FIN", "EXT"}


def test_commitment_above_budget_flags_mep_t2(loss):
    flags = [f for f in loss["data"]["flags"] if f["type"] == "commitment_over_budget"]
    mep = [f for f in flags if "WO-P15-MEP-T2" in f["wo_ids"]]
    assert len(mep) == 1
    assert abs(mep[0]["excess_pct"] - 0.08) < 0.005
    assert mep[0]["committed"] > mep[0]["budget"]


def test_over_billing_flags_exactly_the_planted_work_orders(loss):
    flagged = {f["wo_id"] for f in loss["data"]["flags"] if f["type"] == "over_billing"}
    assert flagged == {"WO-P15-FIN-T2", "WO-P15-STR-T3"}
    for f in loss["data"]["flags"]:
        if f["type"] == "over_billing":
            assert f["excess_pct"] > 0.02 and f["billed"] > f["earned"]


def test_high_overrun_history_flags_include_fin_and_ext(loss):
    flagged = {f["head"] for f in loss["data"]["flags"] if f["type"] == "high_overrun_history"}
    assert {"FIN", "EXT"} <= flagged
    assert not {"FND", "LIFT"} & flagged


# --------------------------------------------------------------------------- loss: laws and shape
def test_loss_outlook_shape_quantiles_and_floors(loss):
    _assert_shape(loss, "loss_outlook")
    d = loss["data"]
    assert d["eac"]["p10"] <= d["eac"]["p50"] <= d["eac"]["p90"]
    assert d["eac"]["p50"] >= d["billed"]
    assert 0.0 <= d["p_loss"] <= 1.0
    assert d["forecast_loss"] == d["eac"]["p50"] - d["budget"]
    assert {h["head"] for h in d["heads"]} == set(HEAD_OVERRUN)
    for h in d["heads"]:
        assert h["eac"]["p10"] <= h["eac"]["p50"] <= h["eac"]["p90"]
        assert h["eac"]["p10"] >= h["billed"]
        assert 0.0 <= h["p_loss"] <= 1.0


def test_headline_and_summary_cite_top_three_heads_by_forecast_loss(loss):
    d = loss["data"]
    ranked = [h["head"] for h in sorted(d["heads"], key=lambda h: -h["forecast_loss"])][:3]
    assert d["top_heads"] == ranked
    assert {"FIN", "EXT"} <= set(ranked)
    for head in ranked:
        assert head in loss["headline"]
        assert any(line.startswith(f"{head}:") for line in loss["summary"])
    assert "₹" in loss["headline"] and "Cr" in loss["headline"]


def test_loss_outlook_is_deterministic(repo, settings, loss):
    assert loss_outlook(repo, settings, "P15") == loss


class _FakeRepo:
    """One FIN line: budget 120, one WO of 100, physical 50%, history of exactly +10% overrun."""

    def __init__(self, billed: float):
        self.billed = billed

    def project(self, pid):
        return {"id": pid, "status": "live", "data_date": "2026-11-01"}

    def head_outcomes(self):
        return [{"project_id": f"Q{i}", "head": "FIN", "budget": 100.0, "final_cost": 110.0} for i in range(3)]

    def budget_lines(self, pid):
        return [{"head": "FIN", "location": "T1", "budget": 120.0, "version": "V1"}]

    def work_orders(self, pid):
        return [{"wo_id": "WO-1", "head": "FIN", "location": "T1", "vendor_id": "V", "vendor": "Vendor",
                 "vendor_rating": 3.0, "value": 100.0, "date": "2026-01-01"}]

    def bills(self, pid):
        return [{"bill_id": "B1", "wo_id": "WO-1", "head": "FIN", "date": "2026-06-01", "gross": self.billed,
                 "retention": 0.0, "status": "certified"}]

    def progress_by_head(self, pid):
        return {("FIN", "T1"): 0.5}

    def schedule(self, pid):
        return [{"head": "FIN", "duration": 100.0, "actual_pct": 0.5}]


@pytest.mark.parametrize("billed", [50.0, 60.0])
def test_eac_formula_and_over_billing_not_counted_as_progress(settings, billed):
    # EAC = billed + remaining + unawarded + (remaining + over-billed + unawarded) × 10%.
    # Billing 60 for 50 of physical work is a cash advance, so the forecast must not fall: both cases give 127.
    out = loss_outlook(_FakeRepo(billed), settings, "PZ")
    fin = out["data"]["heads"][0]
    assert fin["unawarded"] == 20 and fin["remaining_committed"] == 100 - billed
    assert fin["overbilled"] == billed - 50
    assert fin["eac"]["p50"] == pytest.approx(127, abs=1)
    flagged = [f for f in out["data"]["flags"] if f["type"] == "over_billing"]
    assert bool(flagged) == (billed > 52)


def test_completed_project_reports_recorded_final_cost(repo, settings):
    out = loss_outlook(repo, settings, "P03")
    _assert_shape(out, "loss_outlook")
    d = out["data"]
    assert d["status"] == "completed"
    assert d["loss"] == d["final_cost"] - d["budget"]


def test_unknown_project_raises_key_error(repo, settings):
    with pytest.raises(KeyError):
        loss_outlook(repo, settings, "P99")
    with pytest.raises(KeyError):
        delivery_outlook(repo, settings, "P99")
    assert "error" in call_tool(repo, settings, "loss_outlook", {"project_id": "P99"})


# --------------------------------------------------------------------------- delivery: planted slip
def test_slip_ratios_recover_planted_values(repo):
    slips = slip_ratios(repo)
    assert abs(slips["FIN"]["median"] - 1.25) < 0.03
    for kind in ("MAS", "MEP", "LIFT"):
        assert abs(slips[kind]["median"] - SLIP[kind]) < 0.03, (kind, slips[kind])
    for kind in ("FND", "S1", "S2", "S3"):                   # monsoon slows foundations and slabs
        assert slips[kind]["monsoon"] > slips[kind]["dry"]
        assert SLIP[kind] - 0.03 < slips[kind]["median"] < SLIP[kind] * 1.06 + 0.03
    assert max(slips, key=lambda k: slips[k]["median"]) == "FIN"


# --------------------------------------------------------------------------- delivery: laws and shape
def test_delivery_outlook_shape_and_probabilities(delivery):
    _assert_shape(delivery, "delivery_outlook")
    d = delivery["data"]
    assert 0.0 <= d["p_on_time"] <= 1.0
    assert d["p80_finish"] >= d["p50_finish"] >= d["data_date"]
    assert d["runs"] == 2000 and d["target_handover"] == "2027-12-31"
    assert all(0.0 <= c <= 1.0 for c in d["criticality"].values())
    assert "T1-FND" not in d["criticality"]                  # finished tasks are fixed, not simulated
    assert 0 < len(d["drivers"]) <= 5
    delays = [x["expected_critical_delay_days"] for x in d["drivers"]]
    assert delays == sorted(delays, reverse=True)
    assert d["drivers"][0]["task_id"] in {"T3-FIN", "T3-MAS"}
    assert d["slip_ratios"]["FIN"]["median"] == pytest.approx(1.25, abs=0.03)


def test_levers_improve_the_outlook(delivery):
    d = delivery["data"]
    assert len(d["levers"]) == 3
    names = " ".join(x["lever"] for x in d["levers"])
    assert "Second shift" in names and "Aluminium formwork" in names and "Resequence finishes" in names
    for x in d["levers"]:                                    # same draws: a lever can only help or do nothing
        assert x["days_saved_p50"] >= 0 and x["days_saved_p80"] >= 0
        assert x["p_on_time"] >= d["p_on_time"]
        assert x["p50_finish"] <= d["p50_finish"]
    best = d["levers"][0]
    assert best["days_saved_p50"] > 0 and best["p_on_time"] > d["p_on_time"]


def test_same_seed_gives_same_result_and_cache_is_safe(repo, settings):
    delivery_mod.clear_cache()
    a = delivery_outlook(repo, settings, "P15", runs=300)
    delivery_mod.clear_cache()
    b = delivery_outlook(repo, settings, "P15", runs=300)
    assert a == b
    b["data"]["p_on_time"] = -1.0                            # mutating a result must not corrupt the cache
    assert delivery_outlook(repo, settings, "P15", runs=300) == a


def test_delivery_is_fast_and_cached(repo, settings):
    delivery_mod.clear_cache()
    t0 = time.perf_counter()
    delivery_outlook(repo, settings, "P15", runs=2000)
    first = time.perf_counter() - t0
    t0 = time.perf_counter()
    delivery_outlook(repo, settings, "P15", runs=2000)
    cached = time.perf_counter() - t0
    assert first < 10.0
    assert cached < 0.5


def test_delivery_rejects_bad_runs_and_completed_projects(repo, settings):
    with pytest.raises(ValueError):
        delivery_outlook(repo, settings, "P15", runs=10)
    with pytest.raises(ValueError):
        delivery_outlook(repo, settings, "P01")


# --------------------------------------------------------------------------- portfolio
def test_list_projects(repo, settings):
    out = list_projects(repo, settings)
    _assert_shape(out, "list_projects")
    d = out["data"]
    assert d["counts"] == {"total": 15, "live": 1, "completed": 14}
    p15 = next(p for p in d["projects"] if p["id"] == "P15")
    assert p15["status"] == "live"
    assert 0.0 <= p15["health"]["p_on_time"] <= 1.0 and 0.0 <= p15["health"]["p_loss"] <= 1.0
    assert p15["health"]["forecast_loss"] > 0
    assert "P15" in out["headline"] and "on time" in out["headline"]
    done = [p for p in d["projects"] if p["status"] == "completed"]
    assert all("overrun" in p["health"] for p in done)
    assert len(out["tables"][0]["rows"]) == 15
    assert all("₹" in row[3] for row in out["tables"][0]["rows"])


def test_tools_through_registry(repo, settings):
    for name, args in (("list_projects", {}), ("loss_outlook", {"project_id": "P15"}),
                       ("delivery_outlook", {"project_id": "P15", "runs": 300})):
        out = call_tool(repo, settings, name, args)
        assert "error" not in out, out
        _assert_shape(out, name)



def test_delivery_cache_follows_the_data_date(repo, settings, monkeypatch):
    """A refreshed database (new data date or progress) is recomputed, not served from the cache."""
    delivery_mod.clear_cache()
    calls = []
    real = delivery_mod._compute
    monkeypatch.setattr(delivery_mod, "_compute", lambda r, p, n: calls.append(p["data_date"]) or real(r, p, n))
    delivery_outlook(repo, settings, "P15", runs=200)
    delivery_outlook(repo, settings, "P15", runs=200)
    assert len(calls) == 1

    class Refreshed:
        def __init__(self, inner):
            self._inner, self.engine = inner, inner.engine

        def __getattr__(self, name):
            return getattr(self._inner, name)

        def project(self, pid):
            return {**self._inner.project(pid), "data_date": "2026-12-01"}

    delivery_outlook(Refreshed(repo), settings, "P15", runs=200)
    assert len(calls) == 2 and calls[-1] == "2026-12-01"
    delivery_mod.clear_cache()
