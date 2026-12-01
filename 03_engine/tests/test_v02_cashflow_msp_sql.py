"""Prototype v0.2: cash flow + TVM parity, MSPDI round-trip, SQL sync, commitments and planted findings (SYNTHETIC)."""
from __future__ import annotations

import json
import sqlite3
from collections import defaultdict
from datetime import date, datetime
from pathlib import Path

import pytest

from pi_engine import cashflow as cf
from pi_engine import commitments as cm
from pi_engine import mis_synth, msp, sql_source

HERE = Path(__file__).parent
MAPPING = HERE.parent / "mappings" / "precision_mis_v1.toml"


# ---- TVM parity with a client case study (private fixture) ---------------------------------------------------------------------------------
def _series(name: str) -> dict:
    d = json.loads((HERE / "fixtures" / "deck_tvm_series.json").read_text())[name]
    return {tuple(map(int, k.split("-"))): v for k, v in d.items()}


_DECK = Path(__file__).resolve().parent / "fixtures" / "deck_tvm_series.json"
_private = pytest.mark.skipif(not _DECK.exists(), reason="client deck fixture is kept private (not in the public repo)")


@_private
def test_tvm_reproduces_deck_scenario_a_to_the_rupee():
    exp = json.loads(_DECK.read_text())["expected"]
    assert abs(cf.tvm_budget(_series("A"), 0.12) - exp["A_tvm"]) < 1.0


@_private
def test_tvm_scenario_b_differs_from_deck_by_exactly_one_crore():
    # The printed scenario-B figure differs from the method by exactly 1 crore (every other digit matches), so the
    # printed figure most likely carries a typo. Recorded as a parity finding for Phase 0.
    exp = json.loads(_DECK.read_text())["expected"]
    assert abs(cf.tvm_budget(_series("B"), 0.12) - (exp["B_tvm_printed"] - 10_000_000)) < 1.0


# ---- Payment logic ---------------------------------------------------------------------------------------------------
def test_payments_sum_to_line_amount_with_advance_and_retention():
    acts = {"a": cf.SchedActivity("a", date(2025, 1, 10), date(2025, 9, 20)),
            "b": cf.SchedActivity("b", date(2025, 6, 1), date(2026, 2, 28))}
    ln = cf.BudgetLine("STR", "T1", 1e8, cf.PaymentLogic(0.10, 1, 2, 45, 0.05, 12), ("a", "b"))
    pay = cf.payments(ln, acts)
    assert sum(pay.values()) == pytest.approx(1e8)
    assert min(pay) == (2024, 12)                                     # advance one month before work starts
    assert pay[(2027, 2)] == pytest.approx(0.05 * 1e8)                # retention released 12 months after finish


def test_zero_velocity_projects_no_bookings():
    s = cf.SalesScenario(100, 1e7, 0, date(2026, 11, 1), {"CLP-T1": 1.0})
    assert cf.projected_bookings(s) == []


def test_fund_flow_input_needed_equals_floor_minus_lowest_balance():
    ff = cf.fund_flow({(2026, 1): 10.0, (2026, 2): 10.0}, {(2026, 3): 25.0}, opening_balance=5.0, floor=2.0)
    assert ff.balance == [-5.0, -15.0, 10.0]
    assert ff.fund_input_needed == 17.0 and ff.first_deficit_month == (2026, 1)


# ---- MSPDI -----------------------------------------------------------------------------------------------------------
def test_mspdi_round_trip_keeps_links_durations_and_lags(tmp_path):
    t0 = datetime(2025, 1, 1, 8)
    tasks = [msp.MspTask(1, "Slabs", t0, datetime(2025, 3, 1, 17), 60.0, 0.5, fields={"Text1": "STR", "Text2": "T1"},
                         baseline_start=t0, baseline_finish=datetime(2025, 3, 1, 17)),
             msp.MspTask(2, "Masonry", datetime(2025, 2, 1, 8), datetime(2025, 5, 1, 17), 90.0,
                         preds=[(1, "SS", 30.0)], fields={"Text1": "MAS", "Text2": "T1"}),
             msp.MspTask(3, "Slab 5 cast", datetime(2025, 3, 1, 17), datetime(2025, 3, 1, 17), 0.0, 1.0, milestone=True,
                         fields={"Text3": "T1-M5"}),
             msp.MspTask(4, "Unlinked task", t0, datetime(2025, 1, 5, 17), 5.0)]
    path = tmp_path / "p.xml"
    msp.write_mspdi(msp.MspProject("X", t0, datetime(2025, 2, 15), 480, tasks), path)
    p = msp.read_mspdi(path)
    assert [t.uid for t in p.tasks] == [1, 2, 3, 4]
    assert p.tasks[0].duration_days == pytest.approx(60.0) and p.tasks[0].pct_complete == 0.5
    assert p.tasks[1].preds == [(1, "SS", pytest.approx(30.0))]
    links = msp.budget_links(p)
    assert links["links"] == {1: ("STR", "T1"), 2: ("MAS", "T1")} and links["orphans"] == [4]
    _, issues = msp.to_cpm(p)
    assert any("SS link" in i for i in issues)                        # non-FS links are reported, not silently changed


def test_mspdi_parser_rejects_entity_expansion(tmp_path):
    bomb = tmp_path / "bomb.xml"
    bomb.write_text('<?xml version="1.0"?><!DOCTYPE x [<!ENTITY a "aaaa"><!ENTITY b "&a;&a;&a;">]>'
                    '<Project xmlns="http://schemas.microsoft.com/project"><Name>&b;</Name></Project>')
    with pytest.raises(Exception):
        msp.read_mspdi(bomb)


# ---- SQL sync + monthly cycle on the synthetic MIS -------------------------------------------------------------------
@pytest.fixture(scope="module")
def mis(tmp_path_factory):
    d = tmp_path_factory.mktemp("mis")
    info = mis_synth.generate(d)
    store = sql_source.EngineStore(d / "store.db")
    mapping = sql_source.load_mapping(MAPPING)
    url = f"sqlite:///{info['db']}"
    first = sql_source.sync(url, mapping, store)
    return {"info": info, "store": store, "mapping": mapping, "url": url, "first": first, "dir": d}


def test_sync_reads_mapped_columns_only_and_never_buyer_pii(mis):
    assert all(not r.issues for r in mis["first"])
    rec = mis["store"].records("booking")
    assert rec and not any("buyer" in k for k in rec[0])
    assert len(mis["store"].records("bill")) == mis["info"]["bills"]


def test_resync_without_changes_is_idempotent(mis):
    reps = sql_source.sync(mis["url"], mis["mapping"], mis["store"])
    assert sum(r.inserted + r.updated + r.deleted for r in reps) == 0


def test_schema_drift_is_reported_not_crashing(mis, tmp_path):
    bad = tmp_path / "bad.toml"
    bad.write_text(MAPPING.read_text().replace('vendor = "vendor"', 'vendor = "vendor_name"'))
    store = sql_source.EngineStore(tmp_path / "s.db")
    reps = {r.table: r for r in sql_source.sync(mis["url"], sql_source.load_mapping(bad), store)}
    assert "schema drift" in reps["mis_work_order"].issues[0] and reps["mis_bill"].inserted > 0


def test_planted_findings_are_detected(mis):
    s = mis["store"]
    R = {t: s.records(t) for t in ("budget", "work_order", "bill", "payment", "booking", "payment_plan", "collection")}
    irr = cm.irregularities(R["budget"], R["work_order"], R["bill"])
    assert {(i["check"], i["ref"]) for i in irr} == {("WO-ABOVE-BUDGET", "MEP/T2"), ("BILL-DUPLICATE", "WO-STR-T1-RA05-DUP")}
    status = msp.read_mspdi(mis["dir"] / "PQ_A_status.xml")
    rec = {r["wo_no"]: r for r in cm.wo_reconciliation(R["work_order"], [b for b in R["bill"] if b["certified"] != "N"],
                                                       cm.physical_progress(status.tasks))}
    assert rec["WO-FIN-T2"]["over_billing"] > 0 and rec["WO-STR-T3"]["over_billing"] > 0
    assert rec["WO-LIFT-T2"]["over_billing"] < 0
    plans = defaultdict(list)
    for r in R["payment_plan"]:
        plans[r["plan_code"]].append(r)
    done = {t.fields["Text3"]: t.finish.date() for t in status.tasks if "Text3" in t.fields and t.pct_complete >= 1}
    missed = cm.missed_demands(R["booking"], plans, R["collection"], done, status.status_date.date())
    assert len(missed) == mis["info"]["missed_demands"] == 5 and {m["milestone"] for m in missed} == {"Slab 5"}


def test_status_table_counts_advances_and_excludes_uncertified(mis):
    s = mis["store"]
    st = cm.status_table(s.records("budget"), s.records("work_order"), s.records("bill"), s.records("payment"))
    assert sum(r["paid"] for r in st) == pytest.approx(sum(float(p["amount"]) for p in s.records("payment")))
    certified = sum(float(b["gross"]) for b in s.records("bill") if b["certified"] != "N")
    assert sum(r["billed"] for r in st) == pytest.approx(certified)


def test_next_month_incremental_sync_finds_new_changed_and_deleted_rows(mis):
    nxt = mis_synth.add_next_month(mis["info"]["db"])
    reps = {r.table: r for r in sql_source.sync(mis["url"], mis["mapping"], mis["store"])}
    assert reps["mis_bill"].inserted == nxt["bills"] and reps["mis_bill"].deleted == 1
    assert reps["mis_collection"].updated == nxt["receipts_updated"]
    assert reps["mis_budget"].inserted == 1
    assert not any(b["bill_no"].endswith("-DUP") for b in mis["store"].records("bill"))
    src = sqlite3.connect(mis["info"]["db"])
    assert src.execute("SELECT count(*) FROM mis_bill").fetchone()[0] == len(mis["store"].records("bill"))
