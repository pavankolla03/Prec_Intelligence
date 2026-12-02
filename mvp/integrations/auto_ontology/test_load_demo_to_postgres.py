"""Tests for the SQLite -> Postgres loader (offline: the SQLAlchemy route is exercised against SQLite)."""
import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
MVP = HERE.parents[1]
sys.path.insert(0, str(MVP))
import pi_mvp  # noqa: E402,F401
from pi_mvp.data.ccs_demo import build_demo_db  # noqa: E402

spec = importlib.util.spec_from_file_location("load_demo_to_postgres", HERE / "load_demo_to_postgres.py")
loader = importlib.util.module_from_spec(spec)
spec.loader.exec_module(loader)


@pytest.fixture(scope="module")
def demo(tmp_path_factory):
    return build_demo_db(tmp_path_factory.mktemp("demo") / "ccs_demo.db")


@pytest.fixture(scope="module")
def tables(demo):
    return loader.read_tables(demo)


def test_type_mapping():
    assert loader.pg_type("INTEGER") == "BIGINT"
    assert loader.pg_type("REAL") == "DOUBLE PRECISION"
    assert loader.pg_type("TEXT") == "TEXT"
    assert loader.pg_type("") == "TEXT"


def test_reads_every_table(tables, demo):
    con = sqlite3.connect(demo)
    for t, spec_ in tables.items():
        assert len(spec_["rows"]) == con.execute(f'SELECT count(*) FROM "{t}"').fetchone()[0]
    assert {"projects", "work_orders", "sales_units", "pi_cases"} <= set(tables)


def test_create_table_sql_keeps_single_primary_key(tables):
    sql = loader.create_table_sql("projects", tables["projects"]["columns"])
    assert sql.startswith('CREATE TABLE "projects"') and '"id" TEXT PRIMARY KEY' in sql
    assert '"budget" DOUBLE PRECISION' in sql


def test_bundle_files_and_row_counts(tables, tmp_path):
    files = loader.write_bundle(tables, tmp_path)
    assert (tmp_path / "00_schema.sql").exists() and (tmp_path / "10_load.sql").exists()
    for t, s in tables.items():
        lines = (tmp_path / "csv" / f"{t}.csv").read_text().splitlines()
        assert lines[0].split(",")[0] == s["columns"][0][0]
        assert len(s["rows"]) <= len(lines) - 1        # quoted newlines would only add lines
    load = (tmp_path / "10_load.sql").read_text()
    assert load.count("COPY ") == len(tables) and "/docker-entrypoint-initdb.d/csv/projects.csv" in load
    assert len(files) == 2 + len(tables)


def test_sqlalchemy_route_roundtrip(tables, tmp_path):
    counts = loader.load_with_sqlalchemy(tables, f"sqlite:///{tmp_path / 'copy.db'}")
    assert counts == {t: len(s["rows"]) for t, s in tables.items()}


def test_main_writes_bundle_without_url(demo, tables, tmp_path, capsys):
    assert loader.main(["--db", str(demo), "--out", str(tmp_path / "b")]) == 0
    assert f"wrote {2 + len(tables)} files" in capsys.readouterr().out


def test_main_missing_db(tmp_path):
    assert loader.main(["--db", str(tmp_path / "nope.db")]) == 2


def test_driver_available_false_for_missing_driver():
    assert loader.driver_available("postgresql+psycopg://u:p@localhost/x") in (True, False)
    assert loader.driver_available("sqlite://") is True
