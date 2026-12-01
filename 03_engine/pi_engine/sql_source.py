"""Read-only, incremental sync from the client's SQL database into the engine store (declarative TOML mapping).

Works with any SQLAlchemy URL: SQL Server (mssql+pyodbc), MySQL (mysql+pymysql),
PostgreSQL (postgresql+psycopg) or SQLite (demo).
For each mapped table the sync:
  1. checks the source columns still exist (schema drift → a data-quality issue, not a crash);
  2. selects only the mapped columns WHERE watermark > last value (or all rows on the first run);
  3. renames and converts the values and upserts them by key into the engine store;
  4. records the new watermark, row counts and a schema fingerprint.
A table without a usable watermark can use change detection by row hash (mode = "hash").
Deletions are found by an optional key reconciliation (full_key_scan) and kept as tombstones.
The engine never writes to the source: every statement it runs is a SELECT on the mapped columns only.
The production store is PostgreSQL. The demo store is SQLite with the same generic layout.
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import tomllib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import create_engine, inspect, text


@dataclass
class TableMap:
    source: str
    target: str
    key: list[str]
    columns: dict[str, str]                  # target column -> source column
    watermark: str | None = None             # source column; None => hash mode
    full_key_scan: bool = False


@dataclass
class Mapping:
    name: str
    version: str
    tables: list[TableMap]


def load_mapping(path: str | Path) -> Mapping:
    d = tomllib.loads(Path(path).read_text(encoding="utf-8"))
    tables = [TableMap(t["source"], t["target"], list(t["key"]), dict(t["columns"]), t.get("watermark"),
                       bool(t.get("full_key_scan", False))) for t in d["table"]]
    for t in tables:
        missing = [k for k in t.key if k not in t.columns]
        if missing:
            raise ValueError(f"{t.source}: key columns {missing} are not mapped")
    return Mapping(d["source"]["name"], str(d["source"]["mapping_version"]), tables)


class EngineStore:
    """Generic canonical record store with sync bookkeeping (PostgreSQL in production)."""

    def __init__(self, path: str | Path):
        self.db = sqlite3.connect(str(path))
        self.db.executescript("""
          CREATE TABLE IF NOT EXISTS records (target TEXT, key TEXT, payload TEXT, row_hash TEXT, deleted INTEGER DEFAULT 0,
                                              synced_at TEXT, PRIMARY KEY (target, key));
          CREATE TABLE IF NOT EXISTS sync_state (source_table TEXT PRIMARY KEY, watermark TEXT, schema_hash TEXT,
                                                 rows_total INTEGER, last_run TEXT, mapping_version TEXT);
          CREATE TABLE IF NOT EXISTS sync_log (run_at TEXT, source_table TEXT, fetched INTEGER, inserted INTEGER, updated INTEGER,
                                               unchanged INTEGER, deleted INTEGER, issues TEXT);""")

    def records(self, target: str) -> list[dict]:
        return [json.loads(p) for (p,) in self.db.execute(
            "SELECT payload FROM records WHERE target = ? AND deleted = 0 ORDER BY key", (target,))]


@dataclass
class SyncReport:
    table: str
    fetched: int = 0
    inserted: int = 0
    updated: int = 0
    unchanged: int = 0
    deleted: int = 0
    issues: list[str] = field(default_factory=list)


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def sync(source_url: str, mapping: Mapping, store: EngineStore) -> list[SyncReport]:
    eng = create_engine(source_url)
    insp = inspect(eng)
    reports = []
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with eng.connect() as conn:
        for t in mapping.tables:
            rep = SyncReport(t.source)
            cols = {c["name"] for c in insp.get_columns(t.source)}
            needed = set(t.columns.values()) | ({t.watermark} if t.watermark else set())
            missing = sorted(needed - cols)
            if missing:
                rep.issues.append(f"schema drift: missing source columns {missing}; table skipped")
                reports.append(rep)
                continue
            schema_hash = _h(sorted(cols))
            row = store.db.execute("SELECT watermark, schema_hash FROM sync_state WHERE source_table = ?", (t.source,)).fetchone()
            last_wm, last_schema = (row or (None, None))
            if last_schema and last_schema != schema_hash:
                rep.issues.append("schema changed since last sync (new or removed columns); mapping still valid")
            src_cols = list(dict.fromkeys(list(t.columns.values()) + ([t.watermark] if t.watermark else [])))
            sql = f'SELECT {", ".join(chr(34) + c + chr(34) for c in src_cols)} FROM "{t.source}"'
            params = {}
            if t.watermark and last_wm is not None:
                # >= (not >): rows sharing the boundary timestamp are re-read and recognised as unchanged by hash,
                # so a row committed later with the same timestamp is never missed.
                sql += f' WHERE "{t.watermark}" >= :wm'
                params["wm"] = last_wm
            if t.watermark:
                sql += f' ORDER BY "{t.watermark}"'
            new_wm = last_wm
            for r in conn.execute(text(sql), params).mappings():
                rep.fetched += 1
                payload = {tgt: r[src] for tgt, src in t.columns.items()}
                key = "|".join(str(payload[k]) for k in t.key)
                rh = _h(payload)
                old = store.db.execute("SELECT row_hash FROM records WHERE target = ? AND key = ?", (t.target, key)).fetchone()
                if old is None:
                    rep.inserted += 1
                elif old[0] != rh:
                    rep.updated += 1
                else:
                    rep.unchanged += 1
                store.db.execute("INSERT INTO records (target, key, payload, row_hash, deleted, synced_at) VALUES (?, ?, ?, ?, 0, ?) "
                                 "ON CONFLICT (target, key) DO UPDATE SET payload = excluded.payload, row_hash = excluded.row_hash, "
                                 "deleted = 0, synced_at = excluded.synced_at", (t.target, key, json.dumps(payload, default=str), rh, now))
                if t.watermark:
                    new_wm = str(r[t.watermark])
            if t.full_key_scan:
                keys_src = {"|".join(str(r[t.columns[k]]) for k in t.key) for r in conn.execute(
                    text(f'SELECT {", ".join(chr(34) + t.columns[k] + chr(34) for k in t.key)} FROM "{t.source}"')).mappings()}
                for (k,) in store.db.execute("SELECT key FROM records WHERE target = ? AND deleted = 0", (t.target,)).fetchall():
                    if k not in keys_src:
                        store.db.execute("UPDATE records SET deleted = 1, synced_at = ? WHERE target = ? AND key = ?", (now, t.target, k))
                        rep.deleted += 1
            total = store.db.execute("SELECT count(*) FROM records WHERE target = ? AND deleted = 0", (t.target,)).fetchone()[0]
            store.db.execute("INSERT INTO sync_state VALUES (?, ?, ?, ?, ?, ?) ON CONFLICT (source_table) DO UPDATE SET "
                             "watermark = excluded.watermark, schema_hash = excluded.schema_hash, rows_total = excluded.rows_total, "
                             "last_run = excluded.last_run, mapping_version = excluded.mapping_version",
                             (t.source, new_wm, schema_hash, total, now, mapping.version))
            store.db.execute("INSERT INTO sync_log VALUES (?, ?, ?, ?, ?, ?, ?, ?)", (now, t.source, rep.fetched, rep.inserted,
                             rep.updated, rep.unchanged, rep.deleted, json.dumps(rep.issues)))
            reports.append(rep)
    store.db.commit()
    eng.dispose()
    return reports
