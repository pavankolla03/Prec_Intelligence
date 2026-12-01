"""Tests for the MeMo QA export, using a small synthetic memory.db."""
import importlib.util
import json
import sqlite3
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location("export_reflection_qa", HERE / "export_reflection_qa.py")
exp = importlib.util.module_from_spec(spec)
spec.loader.exec_module(exp)

ROWS = [
    (1, "steel_price", "forward_buy", "direct", "What happened when steel was forward-bought in P03?",
     "Cost stayed within budget.", '["P03:C1"]', "offline", "2026-11-01"),
    (2, "steel_price", "forward_buy", "consolidation", "Across projects, what is the median outcome of forward-buying steel?",
     "Median -4.0% (n=3, range -7.0% to -1.0%).", '["P03:C1","P05:C9"]', "offline", "2026-11-01"),
    (3, "steel_price", "forward_buy", "cross_project", "Across projects, what is the median outcome of forward-buying steel?",
     "duplicate question", "[]", "offline", "2026-11-01"),
    (4, "delay", "add_shift", "direct", "  ", "empty question dropped", "[]", "offline", "2026-11-01"),
]


@pytest.fixture()
def memory_db(tmp_path):
    p = tmp_path / "memory.db"
    con = sqlite3.connect(p)
    con.execute("CREATE TABLE other (x)")
    con.execute("CREATE TABLE memory_notes (id INTEGER PRIMARY KEY, kind, action, step, question, answer, sources, model, created_at)")
    con.executemany("INSERT INTO memory_notes VALUES (?,?,?,?,?,?,?,?,?)", ROWS)
    con.commit()
    con.close()
    return p


def test_finds_notes_table_by_shape(memory_db):
    con = sqlite3.connect(memory_db)
    assert exp.find_notes_table(con) == "memory_notes"


def test_pairs_are_clean_and_deduplicated(memory_db):
    pairs = exp.to_pairs(exp.read_notes(memory_db))
    assert [p["answer"][:6] for p in pairs] == ["Cost s", "Median"]
    assert pairs[1]["sources"] == ["P03:C1", "P05:C9"]


def test_cache_format_matches_memo_loader(memory_db, tmp_path):
    out = tmp_path / "qa.json"
    assert exp.export(memory_db, out) == 2
    data = json.loads(out.read_text())
    recs = data["qa_pairs_cache"]
    assert recs and all({"doc_id", "type", "qa_pairs"} <= r.keys() for r in recs)
    assert all(p["question"] and p["answer"] for r in recs for p in r["qa_pairs"])


def test_jsonl_format(memory_db, tmp_path):
    out = tmp_path / "qa.jsonl"
    assert exp.export(memory_db, out, "jsonl") == 2
    lines = [json.loads(line) for line in out.read_text().splitlines()]
    assert lines[0]["question"].startswith("What happened") and lines[0]["kind"] == "steel_price"


def test_missing_table_and_missing_db(tmp_path):
    empty = tmp_path / "e.db"
    sqlite3.connect(empty).execute("CREATE TABLE t (a)").connection.commit()
    with pytest.raises(ValueError):
        exp.read_notes(empty)
    assert exp.main(["--db", str(tmp_path / "none.db")]) == 2
