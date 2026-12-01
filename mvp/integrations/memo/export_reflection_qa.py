"""Export Precision Intelligence memory notes as MeMo reflection-QA training data.

Our memory notes (``var/memory.db``) are question/answer notes distilled from
past project cases, in the same shape as MeMo's "reflections". MeMo's
``sft_training/sft_pipeline.py`` reads a JSON file ``{"qa_pairs_cache": [{"doc_id", "type",
"qa_pairs": [{"question", "answer"}]}]}`` and trains on each pair as one chat turn.
This script writes that file (``--format cache``, the default) or one JSON object per
line (``--format jsonl``) for other trainers. Each record keeps our provenance
(step, kind, action, case ids, decision ids, projects, stats) next to the pair; MeMo
ignores the extra keys.

Only the question and answer text is exported: aggregates and lessons, never raw rows.
The notes table is ``notes`` as written by ``pi_mvp.memory_notes`` (id, step, kind, action,
question, answer, case_ids, decision_ids, projects, stats, model, created_at); any other
table with ``question`` and ``answer`` columns is accepted as a fallback.

    python integrations/memo/export_reflection_qa.py --db var/memory.db --out var/memo_reflection_qa.json
"""
from __future__ import annotations

import argparse
import json
import sqlite3
import sys
from pathlib import Path

MVP = Path(__file__).resolve().parents[2]
DEFAULT_DB = MVP / "var" / "memory.db"
DEFAULT_OUT = MVP / "var" / "memo_reflection_qa.json"
EXTRA_FIELDS = ("kind", "action", "step", "case_ids", "decision_ids", "projects", "stats", "sources", "model",
                "created_at")
FTS_SUFFIXES = ("_fts", "_content", "_data", "_idx", "_docsize", "_config")


def find_notes_table(con: sqlite3.Connection) -> str:
    """``notes`` (the memory builder's table), else the first ordinary table with ``question`` and ``answer``
    columns. FTS5 index tables are skipped."""
    names = [n for (n,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' "
                                       "AND sql NOT LIKE 'CREATE VIRTUAL TABLE%' ORDER BY name")]
    for name in sorted(names, key=lambda n: n != "notes"):
        cols = {r[1] for r in con.execute(f'PRAGMA table_info("{name}")')}
        if {"question", "answer"} <= cols and not name.endswith(FTS_SUFFIXES):
            return name
    raise ValueError("no table with question and answer columns found: build the memory first")


def read_notes(db_path: Path) -> list[dict]:
    """All notes as dicts, in a stable order (by id when present)."""
    con = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        table = find_notes_table(con)
        cols = [r[1] for r in con.execute(f'PRAGMA table_info("{table}")')]
        order = "id" if "id" in cols else "rowid"
        return [dict(r) for r in con.execute(f'SELECT * FROM "{table}" ORDER BY {order}')]
    finally:
        con.close()


def _maybe_json(value):
    """Decode JSON-looking text columns (e.g. sources) so they export as structures."""
    if isinstance(value, str) and value[:1] in "[{":
        try:
            return json.loads(value)
        except ValueError:
            return value
    return value


def to_pairs(notes: list[dict]) -> list[dict]:
    """Clean, de-duplicated QA pairs with provenance; empty or repeated questions are dropped (the first answer is
    kept: one question with two answers would teach a contradiction). The memory builder names the decision in a
    question when two episodes would otherwise share it, so no real note is lost."""
    seen: set[str] = set()
    out: list[dict] = []
    for n in notes:
        q, a = (str(n.get("question") or "").strip(), str(n.get("answer") or "").strip())
        if not q or not a or q in seen:
            continue
        seen.add(q)
        pair = {"question": q, "answer": a}
        pair.update({k: _maybe_json(n[k]) for k in EXTRA_FIELDS if n.get(k) not in (None, "")})
        out.append(pair)
    return out


def to_cache(pairs: list[dict]) -> dict:
    """MeMo's ``qa_pairs_cache`` wrapper: one record per memory step, each step acting as one 'document'.

    Cross-project notes are tagged ``crossdoc`` (MeMo's cross-document type); the rest are ``surface``.
    """
    groups: dict[str, list[dict]] = {}
    for p in pairs:
        groups.setdefault(str(p.get("step") or "general"), []).append(p)
    records = [{"doc_id": f"pi-memory-{step}", "type": "crossdoc" if "cross" in step else "surface",
                "qa_pairs": qa} for step, qa in sorted(groups.items())]
    return {"qa_pairs_cache": records}


def export(db_path: Path, out_path: Path, fmt: str = "cache") -> int:
    """Write the export and return the number of QA pairs."""
    pairs = to_pairs(read_notes(db_path))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if fmt == "jsonl":
        out_path.write_text("".join(json.dumps(p, ensure_ascii=False) + "\n" for p in pairs), encoding="utf-8")
    else:
        out_path.write_text(json.dumps(to_cache(pairs), ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return len(pairs)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--db", type=Path, default=DEFAULT_DB)
    p.add_argument("--out", type=Path, default=DEFAULT_OUT)
    p.add_argument("--format", choices=("cache", "jsonl"), default="cache",
                   help="cache = MeMo sft_pipeline.py input (default); jsonl = one pair per line")
    args = p.parse_args(argv)
    if not args.db.exists():
        print(f"missing {args.db}: build the memory first (POST /api/memory/build)", file=sys.stderr)
        return 2
    n = export(args.db, args.out, args.format)
    print(f"wrote {n} QA pairs to {args.out} ({args.format})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
