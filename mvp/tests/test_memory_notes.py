"""MeMo-style memory notes: offline and FakeLLM builds, the self-containment rule, and search_memory as a tool."""
from __future__ import annotations

import dataclasses
import json
import sqlite3
import statistics

import pytest

from pi_mvp import memory_notes as mn
from pi_mvp.llm import FakeLLM, LLMResponse
from pi_mvp.services import call_tool

SHAPE = {"tool", "project_id", "headline", "summary", "tables", "data", "evidence", "caveats"}


@pytest.fixture()
def fresh(settings, tmp_path):
    """Settings with an empty var_dir, so each test owns its memory.db."""
    return dataclasses.replace(settings, var_dir=tmp_path)


def _stored(settings) -> list[sqlite3.Row]:
    conn = sqlite3.connect(mn.db_path(settings))
    conn.row_factory = sqlite3.Row
    try:
        return conn.execute("SELECT * FROM notes ORDER BY id").fetchall()
    finally:
        conn.close()


def _action_of(facts: dict) -> str:
    return facts.get("action") or facts.get("best_action") or facts.get("action_a")


def _phrasing_llm(invent_for_direct: bool = False) -> FakeLLM:
    """Echo each item as a phrased note that names kind and action and uses no new numbers. Optionally invent a
    number for the first direct item of every batch (that note must keep its template)."""
    def responder(messages, tools):
        items = json.loads(messages[1]["content"])["items"]
        notes = []
        for it in items:
            f = it["facts"]
            answer = f"In {f['kind']} situations the recorded response {_action_of(f)} is summarised here."
            if invent_for_direct and it["id"] == "n0" and "outcome" in f:
                answer += " It saved 99.7% of cost."
            notes.append({"id": it["id"], "question": f"What is the {f['kind']} lesson about {_action_of(f)}?",
                          "answer": answer})
        return LLMResponse(content=json.dumps({"notes": notes}), model="fake")
    return FakeLLM(responder=responder)


# ------------------------------------------------------------------------------------------------ build
def test_build_offline_follows_the_four_steps(repo, fresh):
    out = mn.build_memory(repo, fresh)
    cases, decisions = repo.cases(), repo.decision_log()
    pairs = {(c["kind"], c["action"]) for c in cases}
    kinds = {c["kind"] for c in cases}
    assert out["by_step"]["direct"] == len(decisions)
    assert out["by_step"]["consolidated"] == len(pairs)
    assert out["by_step"]["cross_project"] == len(kinds) * (1 + 3)          # overview + 3 pairs of 3 actions
    assert out["by_step"]["self_containment"] == {"checked": out["notes"], "fixed": 0, "dropped": 0}
    assert out["notes"] == len(decisions) + len(pairs) + len(kinds) * 4
    assert out["mode"] == "offline" and out["model"] == "template" and out["llm_phrased"] == 0
    rows = _stored(fresh)
    assert len(rows) == out["notes"]
    assert {r["step"] for r in rows} == set(mn.STEPS)
    assert all(r["model"] == "template" and r["created_at"] for r in rows)


def test_offline_build_is_deterministic(repo, fresh):
    mn.build_memory(repo, fresh)
    first = [(r["question"], r["answer"], r["case_ids"]) for r in _stored(fresh)]
    mn.build_memory(repo, fresh)
    assert first == [(r["question"], r["answer"], r["case_ids"]) for r in _stored(fresh)]


def test_consolidated_numbers_are_computed_from_the_cases(repo, fresh):
    mn.build_memory(repo, fresh)
    cases = [c for c in repo.cases() if (c["kind"], c["action"]) == ("steel-spike", "forward-buy steel")]
    row = next(r for r in _stored(fresh) if r["step"] == "consolidated" and r["action"] == "forward-buy steel")
    stats = json.loads(row["stats"])
    assert stats["n"] == len(cases)
    assert stats["median"] == round(statistics.median(c["outcome"] for c in cases), 2)
    assert (stats["min"], stats["max"]) == (round(min(c["outcome"] for c in cases), 2),
                                           round(max(c["outcome"] for c in cases), 2))
    assert sorted(json.loads(row["case_ids"])) == sorted(c["id"] for c in cases)
    assert f"{stats['median']:+.2f}" in row["answer"] and f"Across {stats['n']} steel-spike cases" in row["answer"]


def test_direct_notes_link_decisions_to_cases(repo, fresh):
    mn.build_memory(repo, fresh)
    direct = [r for r in _stored(fresh) if r["step"] == "direct"]
    linked = [r for r in direct if json.loads(r["case_ids"])]
    assert len(linked) == len(direct)
    assert all(json.loads(r["decision_ids"])[0].startswith("DEC-") for r in direct)


def test_cross_project_notes_rank_actions_by_the_right_direction(repo, fresh):
    mn.build_memory(repo, fresh)
    overview = {r["kind"]: json.loads(r["stats"]) for r in _stored(fresh)
                if r["step"] == "cross_project" and json.loads(r["stats"])["type"] == "overview"}
    sales = overview["sales-slowdown"]
    assert sales["better"] == "higher" and sales["actions"][0]["median"] == max(a["median"] for a in sales["actions"])
    steel = overview["steel-spike"]
    assert steel["better"] == "lower" and steel["actions"][0]["median"] == min(a["median"] for a in steel["actions"])


def test_build_with_llm_phrases_notes_but_keeps_numbers_grounded(repo, fresh):
    llm = _phrasing_llm(invent_for_direct=True)
    out = mn.build_memory(repo, fresh, llm=llm)
    rows = _stored(fresh)
    batches = -(-len(repo.decision_log()) // 12)
    assert all(c["json_mode"] for c in llm.calls)
    assert len(llm.calls) == batches + 2                                     # direct batches + 1 + 1
    assert out["mode"] == "llm" and out["model"] == "fake"
    assert out["llm_phrased"] == out["notes"] - batches                     # one invented number per direct batch
    assert sum(r["model"] == "template" for r in rows) == batches
    assert not any("99.7" in r["answer"] for r in rows)
    sent = json.dumps([c["messages"] for c in llm.calls])
    assert "project manager" not in sent                                     # the owner field is never sent


def test_build_with_invalid_llm_json_keeps_templates(repo, fresh):
    llm = FakeLLM(responder=lambda m, t: LLMResponse(content="not json at all", model="fake"))
    out = mn.build_memory(repo, fresh, llm=llm)
    assert out["llm_phrased"] == 0
    assert all(r["model"] == "template" for r in _stored(fresh))


def test_self_containment_fixes_or_drops():
    base = {"step": "direct", "sources": {"cases": [], "decisions": []}, "projects": [], "stats": {}, "model": "x"}
    notes = [base | {"kind": "steel-spike", "action": "rate contract", "question": "What worked?",
                     "answer": "It held costs."},
             base | {"kind": "steel-spike", "action": "rate contract", "question": "Steel spike: rate contract?",
                     "answer": "Held costs."},
             base | {"kind": "steel-spike", "action": "rate contract", "question": "Q?", "answer": "  "}]
    kept, report = mn.self_contain(notes)
    assert report == {"checked": 3, "fixed": 1, "dropped": 1}
    assert "steel-spike" in kept[0]["question"] and "rate contract" in kept[0]["answer"]
    assert kept[1]["question"] == "Steel spike: rate contract?"


# ------------------------------------------------------------------------------------------------ search
def test_search_returns_relevant_notes_with_provenance(repo, fresh):
    mn.build_memory(repo, fresh)
    out = mn.search_memory(repo, fresh, "TMT price spike, should we forward buy?")
    assert set(out) == SHAPE and out["tool"] == "search_memory" and out["project_id"] is None
    json.dumps(out)
    notes = out["data"]["notes"]
    assert 1 <= len(notes) <= 5 and out["data"]["found_by"] == "keywords"
    assert {"steel", "rebar", "tmt"} <= set(out["data"]["terms"])             # thesaurus expansion
    assert notes[0]["kind"] == "steel-spike" and notes[0]["action"] == "forward-buy steel"
    for n in notes:
        assert n["sources"]["cases"] and all(c.startswith("CASE-") for c in n["sources"]["cases"])
        assert n["projects"] and all(p.startswith("P") for p in n["projects"])
        assert n["step"] in mn.STEPS and n["model"] == "template"
    assert out["tables"][0]["rows"] and len(out["tables"][0]["columns"]) == len(out["tables"][0]["rows"][0])
    assert out["summary"][0].startswith(notes[0]["answer"])


def test_search_uses_the_thesaurus_and_kind_filter(repo, fresh):
    mn.build_memory(repo, fresh)
    out = mn.search_memory(repo, fresh, "slabs running late", kind="slab-cycle-slip", k=4)
    assert {"delay", "slip", "late"} <= set(out["data"]["terms"])
    assert len(out["data"]["notes"]) == 4
    assert all(n["kind"] == "slab-cycle-slip" for n in out["data"]["notes"])


def test_search_without_keywords_shows_summary_notes(repo, fresh):
    mn.build_memory(repo, fresh)
    out = mn.search_memory(repo, fresh, "what lessons do we have?", k=3)
    assert out["data"]["found_by"] == "summary"
    assert all(n["step"] in ("cross_project", "consolidated") for n in out["data"]["notes"])
    assert any("summary notes" in c for c in out["caveats"])


def test_search_with_no_match_says_so(repo, fresh):
    mn.build_memory(repo, fresh)
    out = mn.search_memory(repo, fresh, "zebra crossing")
    assert out["data"]["notes"] == [] and out["headline"].startswith("No memory notes")


def test_search_builds_memory_when_empty(repo, fresh):
    assert mn.note_count(fresh) == 0
    out = mn.search_memory(repo, fresh, "booking slowdown")
    assert out["data"]["built_now"] is True and mn.note_count(fresh) > 0
    assert out["data"]["notes"][0]["kind"] == "sales-slowdown"
    assert any("built from templates" in c for c in out["caveats"])


def test_search_rejects_an_unknown_kind(repo, fresh):
    with pytest.raises(ValueError):
        mn.search_memory(repo, fresh, "steel", kind="flood")


def test_like_fallback_without_fts5(repo, fresh, monkeypatch):
    monkeypatch.setattr(mn, "FTS_DDL", "CREATE VIRTUAL TABLE notes_fts USING no_such_module(x)")
    assert mn.build_memory(repo, fresh)["backend"] == "like"
    out = mn.search_memory(repo, fresh, "rebar spike", k=3)
    assert out["data"]["backend"] == "like" and out["data"]["notes"]
    assert all(n["kind"] == "steel-spike" for n in out["data"]["notes"])


def test_registered_tool_handler(repo, fresh):
    out = call_tool(repo, fresh, "search_memory", {"query": "payment plan", "k": 2})
    assert "error" not in out and set(out) == SHAPE
    assert out["data"]["notes"][0]["action"] == "payment-plan offer"



def test_note_grounding_is_unit_aware():
    """Notes are checked by the same rules as answers: a -0.18% median is not a ₹0.18 Cr saving."""
    facts = {"median_pct": -0.18, "n": 18}
    assert not mn._grounded("Forward-buy saved ₹0.18 Cr on 18 lakh", facts)
    assert mn._grounded("Forward-buy: median -0.18% over 18 cases", facts)
    assert not mn._grounded("1,22,000 tonnes", {"x": 122})
