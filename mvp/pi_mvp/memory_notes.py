"""Project memory as reflection notes (question-answer pairs), MeMo-style, without fine-tuning.

Idea credit: MeMo (third_party/MeMo, MIT licence) builds a memory model from QA pairs synthesised in steps: direct
facts per document, consolidation of related pairs, a self-containment check-and-fix, and cross-document
combination. We adapt that pipeline to a project-controls decision log, with our own prompts and no model training:

  1. Direct lessons. One QA per logged decision: what was done, in which project and month, the measured outcome
     and the lesson (sources: the decision id and its case id).
  2. Consolidation. One QA per (kind of situation, action): how that action turned out across every past case.
     n, the number of projects, the median and the range are computed here, deterministically.
  3. Self-containment check. A deterministic rule: a note must name the kind and the action, so it can be read with
     no other context. Notes that do not are fixed by naming them; notes that cannot be fixed are dropped.
  4. Cross-project combination. For each kind, QAs comparing the actions across projects: which did best, and the
     difference between every pair of actions (medians and differences computed here).

Offline, every note comes from a template. With an LLM, each step's notes are re-phrased in json_mode batches, but
only from facts computed here: a phrased note is kept only if every number in it appears in its facts; otherwise the
template stays. The owner field of the decision log is never sent.

Storage: SQLite at settings.var_dir / "memory.db" (rebuilt in full by build_memory):
  notes(id, step, kind, action, question, answer, case_ids, decision_ids, projects, stats, model, created_at)
    - step is "direct" | "consolidated" | "cross_project";
    - case_ids, decision_ids, projects and stats are JSON;
    - model is "template" or the LLM's model name.
  notes_fts: an FTS5 index (porter stemming) of question, answer, kind and action, when SQLite has FTS5;
    otherwise search falls back to LIKE.
  meta(key, value): backend, mode, model, built_at.

search_memory is a tool handler (see pi_mvp.services.TOOL_SPECS). It expands the query with a small construction
thesaurus (steel = TMT = rebar; delay = slip = late; sale = booking ...) and returns the matched notes with their
provenance in the common tool-output shape.
"""
from __future__ import annotations

import json
import re
import sqlite3
import statistics
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from itertools import combinations
from pathlib import Path
from typing import Any

from pi_mvp import fmt
from pi_mvp.scenario_parser import llm_json

STEPS = ("direct", "consolidated", "cross_project")
_STEP_WEIGHT = {"consolidated": 1.3, "cross_project": 1.2, "direct": 1.0}   # richer notes rank first on equal match
_BATCH = {"direct": 12, "consolidated": 10, "cross_project": 12}
_HIGHER_IS_BETTER = ("booking", "sales", "revenue", "collection")

THESAURUS: list[set[str]] = [
    {"steel", "tmt", "rebar", "reinforcement"},
    {"delay", "delayed", "slip", "slippage", "late", "behind"},
    {"sale", "sales", "booking", "bookings", "sell", "selling"},
    {"slab", "slab cycle", "floor cycle"},
    {"formwork", "shuttering"},
    {"second shift", "night shift", "extra shift", "overtime"},
    {"forward buy", "stockpile", "advance purchase", "bulk buy"},
    {"rate contract", "rate lock", "price lock", "fixed rate"},
    {"payment plan", "subvention", "flexi payment"},
    {"price revision", "price cut", "discount"},
    {"spike", "surge", "jump", "escalation"},
    {"slowdown", "slow", "sluggish"},
]
_KIND_WORDS = {"steel-spike": {"steel", "tmt", "rebar", "spike", "escalation"},
               "slab-cycle-slip": {"slab", "delay", "slip", "late", "formwork", "shift", "cycle"},
               "sales-slowdown": {"sale", "sales", "booking", "bookings", "slowdown", "sell"}}
_STOP = {"a", "an", "the", "of", "for", "to", "in", "on", "at", "is", "are", "was", "were", "be", "it", "and", "or",
         "with", "about", "what", "when", "which", "who", "how", "why", "did", "do", "does", "we", "our", "us", "you",
         "any", "have", "has", "had", "this", "that", "these", "those", "there", "from", "by", "as", "past", "before",
         "happened", "lesson", "lessons", "learn", "learned", "learnt", "memory", "remember", "notes", "note", "tell",
         "me", "show", "give", "project", "projects", "should", "can", "could", "would", "will", "if", "then", "than"}
_RELATIVE_TIME = re.compile(r"\b(?:recently|currently|nowadays|last (?:year|month|week|quarter)|this (?:year|month)|"
                            r"next (?:year|month)|today|now)\b", re.I)
FTS_DDL = "CREATE VIRTUAL TABLE notes_fts USING fts5(question, answer, kind, action, tokenize='porter unicode61')"
_ID_OR_DATE = re.compile(r"\b(?:CASE|DEC)-\d+\b|\bP\d{2}\b|\bT\d+\b|\b\d{4}-\d{2}(?:-\d{2})?\b")

_SYSTEM = """You write memory notes for a construction company's project-controls team. Each note is a \
question-answer pair that a reader must understand with no other context. Reply with ONE JSON object:
{"notes": [{"id": "<the item id>", "question": "...", "answer": "..."}]}, one entry per input item.
Rules:
- The question must name the kind of situation (for example "steel-spike") and the action (for example \
"forward-buy steel").
- Use only numbers that appear in the item's facts, copied as given. Do not calculate, re-round or invent numbers.
- Name projects by id (for example P03) and months as YYYY-MM. No unresolved pronouns, no relative time words \
("recently", "last year"), no references to "the record" or "the data above".
- Plain business English; at most three sentences per answer."""
_TASKS = {
    "direct": "Each item is one past decision and its measured outcome. Write one direct lesson: the question asks "
              "what happened when this action was taken for this kind of situation in this project and month; the "
              "answer gives the outcome and the lesson.",
    "consolidated": "Each item summarises every past case of one action for one kind of situation; n, the number of "
                    "projects, the median and the range are already computed. Write one consolidated lesson that "
                    "states them and ends with the takeaway.",
    "cross_project": "Each item compares actions taken for one kind of situation across projects; medians, "
                     "differences and whether a lower or higher outcome is better are already computed. Write one "
                     "comparison: which action did better, by how much, and on how many cases.",
}


# ---------------------------------------------------------------------------------------------- helpers
def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("-", " ")).strip()


def _signed(x: float) -> str:
    return f"{x:+.2f}"


def _higher_better(unit: str) -> bool:
    return any(w in unit.lower() for w in _HIGHER_IS_BETTER)


def _note(step: str, kind: str, action: str, question: str, answer: str, cases: list[str], decisions: list[str],
          projects: list[str], stats: dict, facts: dict) -> dict:
    return {"step": step, "kind": kind, "action": action, "question": question, "answer": answer,
            "sources": {"cases": cases, "decisions": decisions}, "projects": projects, "stats": stats,
            "model": "template", "facts": facts}


def db_path(settings) -> Path:
    return Path(settings.var_dir) / "memory.db"


# ---------------------------------------------------------------------------------------------- step 1: direct
def _link_cases(decisions: list[dict], cases: list[dict]) -> dict[str, dict]:
    """Decision id -> its case: same project, month and kind, and the decision text starts with the case action."""
    pool: dict[tuple, list[dict]] = defaultdict(list)
    for c in cases:
        pool[(c["project"], c["month"], c["kind"])].append(c)
    linked = {}
    for d in decisions:
        options = pool.get((d["project_id"], d["month"], d["kind"]), [])
        match = next((c for c in options if d["decision"].lower().startswith(c["action"].lower())), None)
        if match is not None:
            options.remove(match)
            linked[d["id"]] = match
    return linked


def _direct_notes(decisions: list[dict], cases: list[dict]) -> list[dict]:
    linked = _link_cases(decisions, cases)
    actions = {d["id"]: (linked[d["id"]]["action"] if d["id"] in linked else d["decision"].split(" (")[0])
               for d in decisions}
    seen = Counter((d["project_id"], d["kind"], actions[d["id"]], d["month"]) for d in decisions)
    notes = []
    for d in decisions:
        case = linked.get(d["id"])
        action = actions[d["id"]]
        stats = {"outcome": case["outcome"], "unit": case["unit"]} if case else {}
        q = f"What happened when {d['project_id']} chose '{action}' for a {d['kind']} in {d['month']}"
        # Two decisions with the same project, kind, action and month are different episodes: name the decision
        # so every question is unique (a QA set with one question and two answers would contradict itself).
        q += f" (decision {d['id']})?" if seen[(d["project_id"], d["kind"], action, d["month"])] > 1 else "?"
        a = f"In {d['project_id']} ({d['month']}) the response to a {d['kind']} was {action}. {d['outcome_text']}"
        facts = {"project": d["project_id"], "month": d["month"], "kind": d["kind"], "action": action,
                 "decision": d["decision"], "outcome": d["outcome_text"]}
        notes.append(_note("direct", d["kind"], action, q, a, [case["id"]] if case else [], [d["id"]],
                           [d["project_id"]], stats, facts))
    return notes


# ---------------------------------------------------------------------------------------------- step 2: consolidation
def group_stats(cases: list[dict]) -> dict[tuple[str, str], dict]:
    """(kind, action) -> n, projects, median, min, max, unit, takeaway and case ids (all deterministic)."""
    groups: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for c in cases:
        groups[(c["kind"], c["action"])].append(c)
    out = {}
    for key in sorted(groups):
        cs = groups[key]
        outcomes = [c["outcome"] for c in cs]
        takeaways = Counter(c["takeaway"] for c in cs).most_common()
        out[key] = {"n": len(cs), "projects": sorted({c["project"] for c in cs}),
                    "median": round(statistics.median(outcomes), 2), "min": round(min(outcomes), 2),
                    "max": round(max(outcomes), 2), "unit": cs[0]["unit"],
                    "takeaway": sorted(t for t, k in takeaways if k == takeaways[0][1])[0],
                    "case_ids": [c["id"] for c in cs]}
    return out


def _consolidated_notes(stats: dict[tuple[str, str], dict]) -> list[dict]:
    notes = []
    for (kind, action), s in stats.items():
        q = f"What happened across past projects when the team chose '{action}' for a {kind}?"
        a = (f"Across {s['n']} {kind} cases in {len(s['projects'])} projects, {action} gave a median of "
             f"{_signed(s['median'])} {s['unit']} (range {_signed(s['min'])} to {_signed(s['max'])}). "
             f"Takeaway: {s['takeaway']}")
        public = {k: v for k, v in s.items() if k != "case_ids"}
        facts = {"kind": kind, "action": action, "n_cases": s["n"], "n_projects": len(s["projects"]),
                 "median": s["median"], "min": s["min"], "max": s["max"], "unit": s["unit"], "takeaway": s["takeaway"]}
        notes.append(_note("consolidated", kind, action, q, a, s["case_ids"], [], s["projects"],
                           public | {"n_projects": len(s["projects"])}, facts))
    return notes


# ---------------------------------------------------------------------------------------------- step 4: cross-project
def _ranked_actions(stats: dict[tuple[str, str], dict], kind: str) -> list[tuple[str, dict]]:
    rows = [(a, s) for (k, a), s in stats.items() if k == kind]
    higher = _higher_better(rows[0][1]["unit"])
    return sorted(rows, key=lambda r: (-r[1]["median"] if higher else r[1]["median"], r[0]))


def _overview_note(kind: str, ranked: list[tuple[str, dict]]) -> dict:
    unit = ranked[0][1]["unit"]
    better = "higher" if _higher_better(unit) else "lower"
    best, bs = ranked[0]
    others = "; ".join(f"{a} {_signed(s['median'])} over {s['n']} cases" for a, s in ranked[1:])
    q = f"Which action worked best for a {kind} across past projects?"
    a = (f"For {kind} situations ({unit}; {better} is better), {best} had the best median outcome, "
         f"{_signed(bs['median'])} over {bs['n']} cases in {len(bs['projects'])} projects, versus {others}. "
         f"Takeaway for {best}: {bs['takeaway']}")
    table = [{"action": a_, "n_cases": s["n"], "n_projects": len(s["projects"]), "median": s["median"]}
             for a_, s in ranked]
    stats = {"type": "overview", "unit": unit, "better": better, "best_action": best, "actions": table}
    cases = [cid for _, s in ranked for cid in s["case_ids"]]
    projects = sorted({p for _, s in ranked for p in s["projects"]})
    return _note("cross_project", kind, best, q, a, cases, [], projects, stats,
                 {"kind": kind, "unit": unit, "better": better, "best_action": best, "actions": table,
                  "best_takeaway": bs["takeaway"]})


def _pair_note(kind: str, first: tuple[str, dict], second: tuple[str, dict]) -> dict:
    (a, sa), (b, sb) = first, second
    unit = sa["unit"]
    diff = round(sa["median"] - sb["median"], 2)
    better = "higher" if _higher_better(unit) else "lower"
    verdict = f"so {a} did better" if diff else "so both did the same"
    q = f"How did '{a}' compare with '{b}' for a {kind} across projects?"
    ans = (f"For {kind} situations ({unit}; {better} is better), {a} had a median of {_signed(sa['median'])} over "
           f"{sa['n']} cases in {len(sa['projects'])} projects, and {b} {_signed(sb['median'])} over {sb['n']} cases "
           f"in {len(sb['projects'])} projects: a difference of {_signed(diff)} {unit}, {verdict}.")
    stats = {"type": "pair", "unit": unit, "better": better, "action_a": a, "action_b": b,
             "median_a": sa["median"], "median_b": sb["median"], "n_a": sa["n"], "n_b": sb["n"], "difference": diff}
    return _note("cross_project", kind, a, q, ans, sa["case_ids"] + sb["case_ids"], [],
                 sorted(set(sa["projects"]) | set(sb["projects"])), stats, {"kind": kind} | stats)


def _cross_notes(stats: dict[tuple[str, str], dict]) -> list[dict]:
    notes = []
    for kind in sorted({k for k, _ in stats}):
        ranked = _ranked_actions(stats, kind)
        if len(ranked) < 2:
            continue
        notes.append(_overview_note(kind, ranked))
        notes += [_pair_note(kind, x, y) for x, y in combinations(ranked, 2)]    # ranked order: x did better than y
    return notes


# ------------------------------------------------------------------------------------- step 3: self-containment
def self_contain(notes: list[dict]) -> tuple[list[dict], dict]:
    """The deterministic rule: a note must name its kind and its action. Fix by naming them; drop if impossible."""
    kept, fixed, dropped = [], 0, 0
    for n in notes:
        if not (n.get("kind") and n.get("action") and n["question"].strip() and n["answer"].strip()):
            dropped += 1
            continue
        text = _norm(n["question"] + " " + n["answer"])
        changed = False
        if _norm(n["kind"]) not in text:
            n["question"] = f"For a {n['kind']} situation: {n['question']}"
            changed = True
        if _norm(n["action"]) not in text:
            n["answer"] = f"Action: {n['action']}. {n['answer']}"
            changed = True
        fixed += changed
        kept.append(n)
    return kept, {"checked": len(notes), "fixed": fixed, "dropped": dropped}


# ---------------------------------------------------------------------------------------------- LLM phrasing
def _numbers(text: str) -> list[str]:
    return re.findall(r"\d+(?:\.\d+)?", _ID_OR_DATE.sub(" ", text))


def _grounded(text: str, facts: dict) -> bool:
    """Every number in text matches a number in the facts (tolerance: 0.5% or half the last shown digit)."""
    allowed = [float(x) for x in _numbers(json.dumps(facts, ensure_ascii=False))]
    for shown in _numbers(text):
        value = float(shown)
        if value.is_integer() and 0 <= value <= 12:
            continue
        half = 0.5 * 10 ** -(len(shown.split(".")[1]) if "." in shown else 0)
        if not any(abs(value - a) <= max(0.005 * a, half) for a in allowed):
            return False
    return True


def _acceptable(reply: Any, facts: dict) -> bool:
    if not isinstance(reply, dict):
        return False
    q, a = reply.get("question"), reply.get("answer")
    if not (isinstance(q, str) and isinstance(a, str) and len(q.split()) >= 3 and len(a.split()) >= 3):
        return False
    return not _RELATIVE_TIME.search(q + " " + a) and _grounded(q + " " + a, facts)


def _phrase(llm: Any, notes: list[dict], step: str) -> int:
    """Re-phrase notes with the LLM in json_mode batches. A reply is used only if it passes _acceptable."""
    model = str(getattr(llm, "model", "llm"))
    used = 0
    size = _BATCH[step]
    for start in range(0, len(notes), size):
        chunk = notes[start:start + size]
        items = [{"id": f"n{i}", "facts": n["facts"]} for i, n in enumerate(chunk)]
        obj = llm_json(llm, _SYSTEM, json.dumps({"task": _TASKS[step], "items": items}, ensure_ascii=False))
        replies = obj.get("notes") if obj else None
        by_id = {r.get("id"): r for r in replies if isinstance(r, dict)} if isinstance(replies, list) else {}
        for i, n in enumerate(chunk):
            reply = by_id.get(f"n{i}")
            if _acceptable(reply, n["facts"]):
                n["question"], n["answer"], n["model"] = reply["question"].strip(), reply["answer"].strip(), model
                used += 1
    return used


# ---------------------------------------------------------------------------------------------- storage
def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    return conn


def _create(conn: sqlite3.Connection) -> str:
    for t in ("notes_fts", "notes", "meta"):
        conn.execute(f"DROP TABLE IF EXISTS {t}")
    conn.execute("CREATE TABLE notes (id INTEGER PRIMARY KEY, step TEXT NOT NULL, kind TEXT NOT NULL, "
                 "action TEXT NOT NULL, question TEXT NOT NULL, answer TEXT NOT NULL, case_ids TEXT NOT NULL, "
                 "decision_ids TEXT NOT NULL, projects TEXT NOT NULL, stats TEXT NOT NULL, model TEXT NOT NULL, "
                 "created_at TEXT NOT NULL)")
    conn.execute("CREATE TABLE meta (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
    try:
        conn.execute(FTS_DDL)
        return "fts5"
    except sqlite3.OperationalError:
        return "like"


def _store(path: Path, notes: list[dict], meta: dict) -> str:
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    with closing(_connect(path)) as conn, conn:
        backend = _create(conn)
        for i, n in enumerate(notes, start=1):
            conn.execute("INSERT INTO notes VALUES (?,?,?,?,?,?,?,?,?,?,?,?)",
                         (i, n["step"], n["kind"], n["action"], n["question"], n["answer"],
                          json.dumps(n["sources"]["cases"]), json.dumps(n["sources"]["decisions"]),
                          json.dumps(n["projects"]), json.dumps(n["stats"]), n["model"], now))
            if backend == "fts5":
                conn.execute("INSERT INTO notes_fts(rowid, question, answer, kind, action) VALUES (?,?,?,?,?)",
                             (i, n["question"], n["answer"], n["kind"], n["action"]))
        conn.executemany("INSERT INTO meta VALUES (?, ?)",
                         [(k, str(v)) for k, v in (meta | {"backend": backend, "built_at": now}).items()])
    return backend


def _meta(conn: sqlite3.Connection) -> dict[str, str]:
    return {r["key"]: r["value"] for r in conn.execute("SELECT key, value FROM meta")}


def note_count(settings) -> int:
    path = db_path(settings)
    if not path.exists():
        return 0
    with closing(_connect(path)) as conn:
        try:
            return int(conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0])
        except sqlite3.OperationalError:
            return 0


# ---------------------------------------------------------------------------------------------- build
def build_memory(repo, settings, llm: Any = None) -> dict:
    """Rebuild memory.db from repo.cases() and repo.decision_log() following the four steps above."""
    cases, decisions = repo.cases(), repo.decision_log()
    stats = group_stats(cases)
    by_step = {"direct": _direct_notes(decisions, cases), "consolidated": _consolidated_notes(stats),
               "cross_project": _cross_notes(stats)}
    phrased = sum(_phrase(llm, by_step[s], s) for s in STEPS) if llm is not None else 0
    notes, check = self_contain([n for s in STEPS for n in by_step[s]])
    model = str(getattr(llm, "model", "llm")) if llm is not None else "template"
    mode = "llm" if llm is not None else "offline"
    backend = _store(db_path(settings), notes, {"mode": mode, "model": model, "n_cases": len(cases),
                                                "n_decisions": len(decisions)})
    return {"notes": len(notes),
            "by_step": {"direct": len(by_step["direct"]), "consolidated": len(by_step["consolidated"]),
                        "self_containment": check, "cross_project": len(by_step["cross_project"])},
            "mode": mode, "model": model, "llm_phrased": phrased, "backend": backend,
            "sources": {"cases": len(cases), "decisions": len(decisions)}}


# ---------------------------------------------------------------------------------------------- search
def expand_terms(query: str) -> list[str]:
    """Query keywords (stop words removed) plus every thesaurus group that one of them belongs to."""
    q = _norm(query)
    terms = {w for w in re.findall(r"[a-z0-9:]+", q) if w not in _STOP and len(w) > 1}
    for group in THESAURUS:
        if any(re.search(rf"\b{re.escape(_norm(g))}\b", q) for g in group):
            terms |= {_norm(g) for g in group}
    return sorted(terms)


def _infer_kind(terms: list[str]) -> str | None:
    words = {w for t in terms for w in t.split()}
    scores = {k: len(words & v) for k, v in _KIND_WORDS.items()}
    best = max(scores, key=lambda k: (scores[k], k))
    return best if scores[best] > 0 else None


def _fts_hits(conn: sqlite3.Connection, terms: list[str], kind: str | None) -> list[tuple[int, float]]:
    match = " OR ".join('"' + t.replace('"', "") + '"' for t in terms)
    sql = ("SELECT n.id, n.step, n.kind, n.action, bm25(notes_fts) AS r FROM notes_fts "
           "JOIN notes n ON n.id = notes_fts.rowid WHERE notes_fts MATCH ?" + (" AND n.kind = ?" if kind else "")
           + " ORDER BY r, n.id LIMIT 200")
    rows = conn.execute(sql, [match] + ([kind] if kind else [])).fetchall()
    return [(r["id"], -r["r"] * _STEP_WEIGHT[r["step"]], (r["step"], r["kind"], r["action"])) for r in rows]


def _like_hits(conn: sqlite3.Connection, terms: list[str], kind: str | None) -> list[tuple[int, float]]:
    stems = [t[:-1] if t.endswith("s") and len(t) > 3 else t for t in terms]
    doc = "replace(lower(question || ' ' || answer || ' ' || kind || ' ' || action), '-', ' ')"
    score = " + ".join(f"(CASE WHEN {doc} LIKE ? THEN 1 ELSE 0 END)" for _ in stems)
    sql = f"SELECT id, step, kind, action, ({score}) AS s FROM notes" + (" WHERE kind = ?" if kind else "")
    rows = conn.execute(sql, [f"%{s}%" for s in stems] + ([kind] if kind else [])).fetchall()
    return [(r["id"], r["s"] * _STEP_WEIGHT[r["step"]], (r["step"], r["kind"], r["action"]))
            for r in rows if r["s"] > 0]


def _summary_hits(conn: sqlite3.Connection, kind: str | None) -> list[tuple[int, float]]:
    """Cross-project and consolidated notes (optionally for one kind), used when keywords match nothing."""
    sql = ("SELECT id, step, kind, action FROM notes WHERE step IN ('cross_project', 'consolidated')"
           + (" AND kind = ?" if kind else "") + " ORDER BY id")
    rows = conn.execute(sql, [kind] if kind else []).fetchall()
    return [(r["id"], _STEP_WEIGHT[r["step"]] - i * 1e-3, (r["step"], r["kind"], r["action"]))
            for i, r in enumerate(rows)]


def _diverse(hits: list[tuple[int, float, tuple]], k: int) -> list[tuple[int, float]]:
    """Top k by score, taking one note per (step, kind, action) first so near-duplicates do not crowd the list."""
    ranked = sorted(hits, key=lambda h: (-h[1], h[0]))
    seen: set[tuple] = set()
    first = [h for h in ranked if not (h[2] in seen or seen.add(h[2]))]
    rest = [h for h in ranked if h not in first]
    return [(i, s) for i, s, _ in (first + rest)[:k]]


def _row_to_note(r: sqlite3.Row, score: float) -> dict:
    return {"id": r["id"], "step": r["step"], "kind": r["kind"], "action": r["action"], "question": r["question"],
            "answer": r["answer"], "sources": {"cases": json.loads(r["case_ids"]),
                                               "decisions": json.loads(r["decision_ids"])},
            "projects": json.loads(r["projects"]), "stats": json.loads(r["stats"]), "model": r["model"],
            "created_at": r["created_at"], "score": round(score, 4)}


def _short(ids: list[str], keep: int = 3) -> str:
    return ", ".join(ids[:keep]) + (f" +{len(ids) - keep} more" if len(ids) > keep else "")


def _find(conn: sqlite3.Connection, terms: list[str], kind: str | None, backend: str) -> tuple[list, str]:
    """(scored note ids, how they were found)."""
    if terms:
        hits = (_fts_hits if backend == "fts5" else _like_hits)(conn, terms, kind)
        if hits:
            return hits, "keywords"
    fallback_kind = kind or _infer_kind(terms)
    if fallback_kind or not terms:
        return _summary_hits(conn, fallback_kind), "summary"
    return [], "none"


def search_memory(repo, settings, query: str, kind: str | None = None, k: int = 5) -> dict:
    """Tool handler: the memory notes that best match the query (built from templates first if memory is empty)."""
    built_now = note_count(settings) == 0
    if built_now:
        build_memory(repo, settings, llm=None)
    k = max(1, min(int(k), 20))
    terms = expand_terms(query or "")
    with closing(_connect(db_path(settings))) as conn:
        kinds = sorted(r[0] for r in conn.execute("SELECT DISTINCT kind FROM notes"))
        if kind is not None and kind not in kinds:
            raise ValueError(f"unknown kind {kind!r}; known kinds: {kinds}")
        meta = _meta(conn)
        hits, found_by = _find(conn, terms, kind, meta.get("backend", "like"))
        top = _diverse(hits, k)
        rows = {r["id"]: r for r in conn.execute(
            f"SELECT * FROM notes WHERE id IN ({','.join('?' * len(top)) or 'NULL'})", [h[0] for h in top])}
        total = int(conn.execute("SELECT COUNT(*) FROM notes").fetchone()[0])
    notes = [_row_to_note(rows[i], s) for i, s in top]
    return _output(query, kind, terms, notes, found_by, meta, total, built_now)


def _output(query: str, kind: str | None, terms: list[str], notes: list[dict], found_by: str, meta: dict,
            total: int, built_now: bool) -> dict:
    scope = f" ({kind})" if kind else ""
    if notes:
        headline = (f"{len(notes)} memory notes for “{query}”{scope}; the strongest: "
                    f"{notes[0]['answer'].split('. ')[0].rstrip('.')}.")
    else:
        headline = f"No memory notes match “{query}”{scope}."
    summary = [f"{n['answer']} [{_short(n['sources']['cases'] or n['sources']['decisions'])}; "
               f"projects {_short(n['projects'], 5)}]" for n in notes]
    rows = [[n["step"], n["kind"], n["action"], n["answer"], _short(n["sources"]["cases"] or n["sources"]["decisions"]),
             _short(n["projects"], 5)] for n in notes]
    caveats = ["Notes summarise recorded outcomes of past decisions; a new situation can differ. Use "
               "find_similar_cases to match the current situation feature by feature."]
    if found_by == "summary":
        caveats.append("No note matched the keywords; showing summary notes" + (" for that kind." if kind else "."))
    if built_now:
        caveats.append("Memory was empty, so it was built from templates (offline). Rebuild it via "
                       "POST /api/memory/build to phrase notes with the AI when a key is configured.")
    return {"tool": "search_memory", "project_id": None, "headline": headline, "summary": summary,
            "tables": [fmt.table("Memory notes", ["Step", "Kind", "Action", "Lesson", "Sources", "Projects"], rows)],
            "data": {"query": query, "kind": kind, "terms": terms, "found_by": found_by,
                     "backend": meta.get("backend"), "mode": meta.get("mode"), "notes_total": total,
                     "built_now": built_now, "notes": notes},
            "evidence": [f"Memory of {total} notes distilled from {meta.get('n_cases', '?')} cases and "
                         f"{meta.get('n_decisions', '?')} logged decisions; built {meta.get('built_at', '?')} "
                         f"({meta.get('mode', '?')}, {meta.get('model', '?')}).",
                         "Method: MeMo-style reflection notes (direct lessons, consolidation per kind and action, a "
                         "self-containment check, cross-project comparison); every number is computed from the cases.",
                         f"Search: {'SQLite FTS5 with porter stemming' if meta.get('backend') == 'fts5' else 'LIKE'} "
                         f"over the expanded terms {', '.join(terms) or '(none)'}."],
            "caveats": caveats}
