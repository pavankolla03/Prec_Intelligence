"""Auto-Ontology-lite: deterministic profile, offline and FakeLLM drafts, validation of AI items, save_draft."""
from __future__ import annotations

import dataclasses
import json
import sqlite3

import pytest
from sqlalchemy import create_engine, text

from pi_mvp import ontology as onto
from pi_mvp.llm import FakeLLM, LLMResponse


@pytest.fixture(scope="module")
def profile(settings):
    return onto.profile_schema(settings.db_url)


def _table(profile: dict, name: str) -> dict:
    return next(t for t in profile["tables"] if t["name"] == name)


def _rels(profile_or_layer: dict) -> dict[str, str]:
    return {r["from"]: r["to"] for r in profile_or_layer["relationships"]}


# ------------------------------------------------------------------------------------------------ profile
def test_profile_finds_every_table_with_exact_row_counts(profile, repo, demo_db):
    assert {t["name"] for t in profile["tables"]} == set(repo.table_names)
    conn = sqlite3.connect(demo_db)
    try:
        for t in profile["tables"]:
            assert t["row_count"] == conn.execute(f"SELECT COUNT(*) FROM {t['name']}").fetchone()[0]
    finally:
        conn.close()
    assert profile["dialect"] == "sqlite" and profile["min_containment"] == onto.MIN_CONTAINMENT


def test_profile_finds_fk_candidates_by_inclusion(profile):
    rels = _rels(profile)
    assert rels["work_orders.vendor_id"] == "vendors.id"
    assert rels["work_orders.project_id"] == "projects.id"
    assert rels["grn_items.grn_id"] == "grns.id"
    assert rels["grns.vendor_id"] == "vendors.id"
    assert rels["ra_bills.woitem_id"] == "work_orders.id"               # found by the data, not the name
    assert rels["pi_unit_attributes.unit_id"] == "sales_units.id"
    assert "budget_items.head_id" not in rels and "work_orders.cat_head_id" not in rels
    vendor = next(f for f in _table(profile, "work_orders")["foreign_keys"] if f["column"] == "vendor_id")
    assert vendor["containment"] == 1.0 and vendor["cardinality"] == "many-to-one" and vendor["name_match"] == 3
    assert all(r["basis"] == "inclusion test" and r["containment"] >= 0.9 for r in profile["relationships"])


def test_profile_candidate_keys_and_null_rates(profile):
    assert _table(profile, "work_orders")["candidate_keys"][0] == ["id"]
    assert _table(profile, "pi_driver_index")["candidate_keys"] == [["month"]]
    assert _table(profile, "pi_head_outcomes")["candidate_keys"] == [["project_id", "head_id"]]
    assert _table(profile, "pi_activity_history")["candidate_keys"] == [["project_id", "activity_type", "tower"]]
    cols = {c["name"]: c for c in _table(profile, "work_orders")["columns"]}
    assert cols["deleted_at"]["null_rate"] == 1.0 and cols["id"]["null_rate"] == 0.0
    roles = (cols["id"]["role"], cols["vendor_id"]["role"], cols["total_amt"]["role"])
    assert roles == ("key", "foreign_key", "measure")
    assert _table(profile, "sales_units")["sample_rows"] == onto.SAMPLE_ROWS


def test_profile_holds_no_data_values(profile):
    blob = json.dumps(profile)
    for value in ("Civil contractor A", "SYNTHETIC", "WO-P15", "CASE-001", "Hyderabad"):
        assert value not in blob


def test_name_affinity():
    assert onto.name_affinity("vendor_id", "vendors") == 3
    assert onto.name_affinity("unit_id", "sales_units") == 2
    assert onto.name_affinity("woitem_id", "work_orders") == 1
    assert onto.name_affinity("head_id", "vendors") == 0


# ------------------------------------------------------------------------------------------------ offline draft
def test_offline_draft_uses_the_glossary_and_valid_mappings(profile):
    layer = onto.draft_semantic_layer(profile)
    assert (layer["status"], layer["certification"], layer["generated_by"]) == ("draft", "pending", "rules")
    terms = {c["term"] for c in layer["concepts"]}
    assert {"Budget line", "Work order", "RA bill", "Goods receipt (GRN)", "GRN line", "Unit (flat)", "Case"} <= terms
    assert len(terms) == len(layer["concepts"])                          # unique terms
    columns = {f"{t['name']}.{c['name']}" for t in profile["tables"] for c in t["columns"]}
    assert all(c["maps_to"] in columns for c in layer["concepts"])
    wo = next(c for c in layer["concepts"] if c["term"] == "Work order")
    assert wo["maps_to"] == "work_orders.id" and "WO" in wo["synonyms"]
    assert not any(c["maps_to"].endswith((".updated_at", ".deleted_at")) for c in layer["concepts"])
    rel = next(r for r in layer["relationships"] if r["from"] == "work_orders.vendor_id")
    assert rel["to"] == "vendors.id" and "vendor" in rel["description"].lower()


def test_offline_metric_sql_runs_on_the_demo_db(profile, demo_db):
    layer = onto.draft_semantic_layer(profile)
    names = {m["name"] for m in layer["metrics"]}
    assert {"Budget by head", "Committed value by head", "Weighted purchase rate", "Case outcome by action"} <= names
    engine = create_engine(f"sqlite:///{demo_db}")
    with engine.connect() as conn:
        for m in layer["metrics"]:
            assert onto.safe_select(m["sql"], {t["name"] for t in profile["tables"]})
            assert conn.execute(text(m["sql"])).fetchall(), m["name"]
    engine.dispose()


def test_safe_select():
    known = {"vendors", "work_orders"}
    assert onto.safe_select("SELECT AVG(rating) FROM vendors", known)
    assert onto.safe_select("WITH v AS (SELECT * FROM vendors) SELECT COUNT(*) FROM v", known)
    assert not onto.safe_select("DELETE FROM vendors", known)
    assert not onto.safe_select("SELECT * FROM vendors; DROP TABLE vendors", known)
    assert not onto.safe_select("SELECT * FROM secrets", known)


# ------------------------------------------------------------------------------------------------ LLM draft
def _ontology_llm(invalid_first: bool = False) -> FakeLLM:
    """Per batch: one good concept per table, a concept on a missing column, a confirmed and an invented
    relationship, a valid metric and a destructive one."""
    state = {"calls": 0}

    def responder(messages, tools):
        state["calls"] += 1
        if invalid_first and state["calls"] == 1:
            return LLMResponse(content="I cannot do JSON today", model="fake")
        tables = json.loads(messages[1]["content"])["tables"]
        concepts = [{"term": f"AI {t['table']}", "description": "Drafted.", "synonyms": ["x", 3],
                     "maps_to": f"{t['table']}.{t['columns'][0]['name']}"} for t in tables]
        concepts.append({"term": "Ghost", "description": "Not a column.", "synonyms": [], "maps_to": "nope.nothing"})
        fks = [(t["table"], f) for t in tables for f in t["foreign_key_candidates"]]
        rels = [{"from": f"{t}.{f['column']}", "to": f["references"], "description": "AI says it links."}
                for t, f in fks[:1]]
        rels.append({"from": "vendors.trade", "to": "projects.id", "description": "Invented."})
        metrics = [{"name": f"AI rows of {tables[0]['table']}", "definition": "Row count.",
                    "sql": f"SELECT COUNT(*) AS n FROM {tables[0]['table']}"},
                   {"name": "Wipe", "definition": "Bad.", "sql": "DELETE FROM vendors"}]
        return LLMResponse(content=json.dumps({"concepts": concepts, "relationships": rels, "metrics": metrics}),
                           model="fake")
    return FakeLLM(responder=responder)


def test_llm_draft_keeps_only_validated_items(profile):
    llm = _ontology_llm()
    layer = onto.draft_semantic_layer(profile, llm=llm)
    n_batches = -(-len(profile["tables"]) // onto.LLM_BATCH_TABLES)
    assert len(llm.calls) == n_batches and all(c["json_mode"] for c in llm.calls)
    assert layer["generated_by"] == "llm" and layer["model"] == "fake" and layer["certification"] == "pending"
    assert {c["term"] for c in layer["concepts"]} == {f"AI {t['name']}" for t in profile["tables"]}
    assert all(c["synonyms"] == ["x"] for c in layer["concepts"])        # non-string synonyms dropped
    assert "Wipe" not in {m["name"] for m in layer["metrics"]}
    assert any(m["source"] == "llm" for m in layer["metrics"])
    assert any(m["source"] == "glossary" for m in layer["metrics"])       # templates stay in LLM mode
    assert _rels(layer) == _rels(profile)                                  # invented relationship not added
    assert any(r["source"] == "llm" and r["description"] == "AI says it links." for r in layer["relationships"])
    assert layer["review_notes"] and all("dropped invalid AI items" in n for n in layer["review_notes"])


def test_llm_sees_the_profile_but_no_data_values(profile):
    llm = _ontology_llm()
    onto.draft_semantic_layer(profile, llm=llm)
    sent = json.dumps([c["messages"] for c in llm.calls])
    assert "work_orders" in sent and "vendor_id" in sent
    for value in ("Civil contractor A", "SYNTHETIC", "WO-P15", "Hyderabad"):
        assert value not in sent


def test_invalid_llm_json_falls_back_to_rules(profile):
    llm = FakeLLM(responder=lambda m, t: LLMResponse(content="not json", model="fake"))
    layer = onto.draft_semantic_layer(profile, llm=llm)
    offline = onto.draft_semantic_layer(profile)
    assert layer["generated_by"] == "rules" and layer["model"] is None
    assert layer["concepts"] == offline["concepts"]
    assert len(layer["review_notes"]) == -(-len(profile["tables"]) // onto.LLM_BATCH_TABLES)


def test_mixed_batches(profile):
    layer = onto.draft_semantic_layer(profile, llm=_ontology_llm(invalid_first=True))
    assert layer["generated_by"] == "llm+rules"
    sources = {c["source"] for c in layer["concepts"]}
    assert "llm" in sources and sources & {"glossary", "heuristic"}


# ------------------------------------------------------------------------------------------------ save
def test_save_draft_writes_the_file(profile, settings, tmp_path):
    local = dataclasses.replace(settings, var_dir=tmp_path / "var")
    layer = onto.draft_semantic_layer(profile)
    path = onto.save_draft(layer, local)
    assert path == tmp_path / "var" / "semantic_layer.draft.json" and path.exists()
    assert json.loads(path.read_text(encoding="utf-8")) == layer
