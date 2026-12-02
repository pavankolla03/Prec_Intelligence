"""The factor knowledge base: load and check factor_catalogue.json, search it, and walk its causal graph.

The catalogue is research output (read-only): 10 domains of factors, what each one does to the five targets (cost,
schedule, sales_velocity, price_realisation, cash), and a graph of edges from factors to other factors and to the
targets. Signs follow the catalogue's convention: the effect of an INCREASE in the factor on the target, with
"±" meaning "depends on context".

Public functions (all read the default catalogue next to this file, loaded once per process):
    load_catalogue()                 the parsed, validated catalogue (shared: treat it as read-only)
    validate(data)                   every contract problem of a parsed catalogue, in plain words
    search(query, target, domain, k) factors ranked by keyword-and-synonym match, nudged by priority
    expand_query(query)              how search reads a query (concepts, synonyms, weights)
    factor(id)                       one factor (an alias id from the research swarm also works)
    graph()                          adjacency: factor id -> its outgoing edges
    neighbours(id)                   the edges into and out of one factor
    domains()                        the domains with their factor counts
    stats()                          counts computed from the file
    paths_to_target(id, target)      causal chains from a factor to a target, shortest first
"""
from __future__ import annotations

import copy
import json
import re
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

CATALOGUE_PATH = Path(__file__).with_name("factor_catalogue.json")
SIGNS = ("+", "-", "±")
LEVELS = ("low", "medium", "high")                     # strength and priority, weakest first
_RANK = {level: i + 1 for i, level in enumerate(LEVELS)}
PRIORITY_BONUS = 0.15                                  # added per priority level: a nudge, never above a real match
SYNONYM_WEIGHT = 0.7                                   # a hit on a synonym counts 70% of a hit on the word itself
BREADTH_BONUS = 0.1                                    # per extra field a concept is found in: the factor is about it
MAX_PATHS = 25

# Where a word is found decides how much it counts.
FIELD_WEIGHTS = {"name": 3.0, "ids": 3.0, "domain": 1.5, "mechanism": 1.0, "indicators": 1.0, "notes": 0.5,
                 "hint": 0.5, "columns": 0.5}

# Words and phrases that mean the same thing in a question about Hyderabad residential construction. Each group is
# symmetric: a query word from a group also finds factors that use any other word of the group.
SYNONYM_GROUPS: tuple[tuple[str, ...], ...] = (
    ("home loan", "housing loan", "mortgage", "eblr", "emi"),
    ("interest rate", "repo", "policy rate", "rbi rate", "lending rate"),
    ("oil", "crude", "brent", "petroleum"),
    ("war", "conflict", "west asia", "geopolitical", "iran"),
    ("sand", "m sand", "msand", "river sand", "manufactured sand"),
    ("steel", "tmt", "rebar", "reinforcement"),
    ("cement", "opc", "ppc", "clinker"),
    ("aggregate", "jelly", "crushed stone"),
    ("labour", "labor", "workers", "workforce", "manpower", "migrant"),
    ("wage", "wages", "salary", "pay"),
    ("vastu", "facing", "entrance", "orientation"),
    ("hydraa", "ftl", "full tank level", "lake", "buffer zone"),
    ("festival", "festive", "diwali", "dussehra", "sankranti", "ugadi", "auspicious", "season"),
    ("monsoon", "rain", "rainfall", "flood", "waterlogging"),
    ("heat", "heatwave", "summer"),
    ("approval", "permission", "sanction", "clearance", "noc"),
    ("delay", "slip", "late", "slippage"),
    ("discount", "offer", "freebie", "waiver"),
    ("channel partner", "broker", "brokerage"),
    ("inventory", "overhang", "unsold", "absorption"),
    ("competitor", "competition", "rival", "launches"),
    ("contract", "item rate", "lump sum", "labour only", "free issue"),
    ("rupee", "inr", "exchange rate", "currency", "forex"),
    ("inflation", "cpi", "wpi"),
    ("brand", "reputation", "track record", "developer"),
    ("amenity", "amenities", "clubhouse"),
    ("lift", "elevator"),
    ("tax", "gst"),
    ("stamp duty", "registration charges", "guidance value"),
    ("vendor", "contractor", "subcontractor", "supplier"),
    ("quality", "rework", "defect", "snag"),
    ("pandemic", "covid", "lockdown"),
    ("election", "poll", "model code"),
    ("it hiring", "it sector", "gcc", "tech hiring", "software jobs"),
    ("metro", "transit", "connectivity"),
    ("collection", "receivable", "customer payment"),
    ("funding", "finance", "loan", "credit"),
)

_STOPWORDS = frozenset(
    "a an and any are as at be by can do does for from has have how if in is it its of on or our the their this "
    "to up us we what when where which who why will with would factor factors effect effects impact impacts affect "
    "affects drive drives driver drivers about rise rises fall falls go goes much more less".split())


class CatalogueError(ValueError):
    """The catalogue file breaks the contract (bad JSON, a missing field, an edge to an unknown node ...)."""


class UnknownFactorError(KeyError):
    """No factor (or alias) has this id."""

    def __str__(self) -> str:                           # KeyError would print the message in quotes
        return str(self.args[0]) if self.args else "unknown factor"


@dataclass(frozen=True)
class _Index:
    data: dict
    by_id: dict[str, dict]
    alias: dict[str, str]                               # any id or alias -> canonical id
    out_edges: dict[str, list[dict]]
    in_edges: dict[str, list[dict]]
    texts: dict[str, dict[str, str]]                    # factor id -> field -> normalised text


# ============================================================================================ loading and checks
def load_catalogue(path: str | Path | None = None) -> dict:
    """The parsed catalogue, validated and cached per file. Shared by every caller: treat it as read-only.
    Raises CatalogueError when the file is missing, is not JSON or breaks the contract."""
    return _index(str(Path(path or CATALOGUE_PATH).resolve())).data


@lru_cache(maxsize=4)
def _index(path: str) -> _Index:
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise CatalogueError(f"cannot read the factor catalogue: {type(e).__name__}: {e}") from None
    problems = validate(data)
    if problems:
        shown = "; ".join(problems[:10]) + (f"; and {len(problems) - 10} more" if len(problems) > 10 else "")
        raise CatalogueError(f"the factor catalogue has {len(problems)} problem(s): {shown}")
    return _build_index(data)


def validate(data: object) -> list[str]:
    """Every way the catalogue breaks the contract, in plain words (an empty list means it is valid)."""
    if not isinstance(data, dict):
        return ["the catalogue is not a JSON object"]
    missing = [k for k in ("targets", "domains", "factors", "edges") if not isinstance(data.get(k), list)]
    if missing:
        return [f"missing or not a list: {', '.join(missing)}"]
    targets = [t for t in data["targets"] if isinstance(t, str)]
    problems = [] if targets and len(targets) == len(data["targets"]) else ["targets must be a non-empty list of names"]
    domain_keys = [d.get("key") for d in data["domains"] if isinstance(d, dict)]
    if len(domain_keys) != len(data["domains"]) or not all(isinstance(k, str) and k for k in domain_keys):
        problems.append("every domain needs a key")
    problems += _duplicates("domain key", domain_keys)
    problems += _factor_problems(data["factors"], set(targets), set(domain_keys))
    if problems:
        return problems                                 # edges are checked against a sound factor list only
    ids = {f["id"] for f in data["factors"]}
    problems += _edge_problems(data["edges"], ids, set(targets))
    return problems + _consistency_problems(data["factors"], data["edges"], set(targets))


def _duplicates(what: str, values: list) -> list[str]:
    return [f"duplicate {what}: {v}" for v, n in sorted(Counter(values).items(), key=lambda kv: str(kv[0])) if n > 1]


def _factor_problems(factors: list, targets: set[str], domain_keys: set[str]) -> list[str]:
    problems: list[str] = []
    names: list[str] = []
    for i, f in enumerate(factors):
        if not isinstance(f, dict) or not isinstance(f.get("id"), str) or not f["id"]:
            problems.append(f"factor #{i} has no id")
            continue
        fid = f["id"]
        names += [fid, *[a for a in f.get("aliases") or [] if a != fid]]
        if not isinstance(f.get("name"), str) or not f["name"]:
            problems.append(f"{fid}: no name")
        if f.get("domain") not in domain_keys:
            problems.append(f"{fid}: unknown domain {f.get('domain')!r}")
        if f.get("priority") not in _RANK:
            problems.append(f"{fid}: priority must be one of {LEVELS}")
        affects = f.get("affects")
        if not isinstance(affects, dict) or not affects:
            problems.append(f"{fid}: affects must name at least one target")
            continue
        for target, effect in affects.items():
            if target not in targets:
                problems.append(f"{fid}: unknown target {target!r}")
            elif not isinstance(effect, dict) or effect.get("direction") not in SIGNS \
                    or effect.get("strength") not in _RANK:
                problems.append(f"{fid}: effect on {target} needs a direction in {SIGNS} and a strength in {LEVELS}")
    return problems + _duplicates("factor id or alias", names)


def _edge_problems(edges: list, ids: set[str], targets: set[str]) -> list[str]:
    problems: list[str] = []
    for i, e in enumerate(edges):
        if not isinstance(e, dict):
            problems.append(f"edge #{i} is not an object")
            continue
        src, dst = e.get("from"), e.get("to")
        if src not in ids:
            problems.append(f"edge #{i}: unknown source {src!r}")
        if dst not in ids and dst not in targets:
            problems.append(f"edge #{i}: unknown end {dst!r}")
        if src == dst:
            problems.append(f"edge #{i}: {src} points to itself")
        if e.get("sign") not in SIGNS or e.get("strength") not in _RANK:
            problems.append(f"edge #{i}: needs a sign in {SIGNS} and a strength in {LEVELS}")
    return problems + _duplicates("edge", [(e.get("from"), e.get("to")) for e in edges if isinstance(e, dict)])


def _consistency_problems(factors: list[dict], edges: list[dict], targets: set[str]) -> list[str]:
    """Each factor's `affects` and its factor-to-target edges must say the same thing, both ways."""
    to_target = {(e["from"], e["to"]): e["sign"] for e in edges if e["to"] in targets}
    affects = {(f["id"], t): effect["direction"] for f in factors for t, effect in f["affects"].items()}
    return [f"{fid}: affects {t} {affects.get((fid, t))} but the edge says {to_target.get((fid, t))}"
            for fid, t in sorted(set(to_target) | set(affects)) if to_target.get((fid, t)) != affects.get((fid, t))]


def _build_index(data: dict) -> _Index:
    by_id = {f["id"]: f for f in data["factors"]}
    alias = {a: f["id"] for f in data["factors"] for a in f.get("aliases") or []}
    alias.update({fid: fid for fid in by_id})
    out_edges: dict[str, list[dict]] = {fid: [] for fid in by_id}
    in_edges: dict[str, list[dict]] = {node: [] for node in [*by_id, *data["targets"]]}
    for e in data["edges"]:
        out_edges[e["from"]].append(e)
        in_edges[e["to"]].append(e)
    domain_names = {d["key"]: d.get("name") or d["key"] for d in data["domains"]}
    texts = {fid: _factor_texts(f, domain_names) for fid, f in by_id.items()}
    return _Index(data, by_id, alias, out_edges, in_edges, texts)


def _factor_texts(f: dict, domain_names: dict[str, str]) -> dict[str, str]:
    def join(values: object) -> str:
        return " ".join(str(v) for v in values) if isinstance(values, list) else str(values or "")

    return {"name": _norm(f["name"]), "ids": _norm(join([f["id"], *(f.get("aliases") or [])])),
            "domain": _norm(f"{f['domain']} {domain_names.get(f['domain'], '')}"),
            "mechanism": _norm(f.get("mechanism")), "indicators": _norm(join(f.get("leading_indicators"))),
            "notes": _norm(f.get("hyderabad_notes")), "hint": _norm(f.get("model_hint")),
            "columns": _norm(join(f.get("internal_columns")))}


# ======================================================================================================= lookups
def factor(factor_id: str) -> dict:
    """One factor, as a copy the caller may change. An alias id from the research swarm resolves to its canonical
    factor. Raises UnknownFactorError (a KeyError) for an unknown id."""
    idx = _default()
    return copy.deepcopy(idx.by_id[_canonical(idx, factor_id)])


def graph() -> dict[str, list[dict]]:
    """Adjacency of the causal graph: every factor id -> its outgoing edges ({to, sign, strength, kind, note}).
    Targets are sinks and have no entry. A fresh copy on every call."""
    return {fid: [_edge_view(e, "to") for e in edges] for fid, edges in _default().out_edges.items()}


def neighbours(factor_id: str) -> dict:
    """The edges out of a factor (to factors and targets) and into it (from factors), with the other end's name."""
    idx = _default()
    fid = _canonical(idx, factor_id)
    return {"id": fid, "name": idx.by_id[fid]["name"],
            "out": [{**_edge_view(e, "to"), "name": _node_name(idx, e["to"])} for e in idx.out_edges[fid]],
            "in": [{**_edge_view(e, "from"), "name": _node_name(idx, e["from"])} for e in idx.in_edges[fid]]}


def domains() -> list[dict]:
    """The domains in catalogue order: key, name, description and n_factors."""
    data = load_catalogue()
    counts = _count(f["domain"] for f in data["factors"])
    return [{"key": d["key"], "name": d.get("name") or d["key"], "description": d.get("description") or "",
             "n_factors": counts.get(d["key"], 0)} for d in data["domains"]]


def stats() -> dict:
    """Counts computed from the catalogue itself (not copied from its own stats block)."""
    data = load_catalogue()
    factors, edges = data["factors"], data["edges"]
    effects = [(t, e) for f in factors for t, e in f["affects"].items()]
    return {"version": data.get("version"), "generated": data.get("generated"), "targets": list(data["targets"]),
            "n_domains": len(data["domains"]), "n_factors": len(factors), "n_edges": len(edges),
            "n_factor_target_edges": sum(e["to"] in data["targets"] for e in edges),
            "n_factor_factor_edges": sum(e["to"] not in data["targets"] for e in edges),
            "n_effects": len(effects), "n_effects_quantified": sum(bool(e.get("quantified")) for _, e in effects),
            "n_testable": sum(bool(f.get("testable_on_15_towers")) for f in factors),
            "n_evidence_items": sum(len(f.get("evidence") or []) for f in factors),
            "by_domain": _count(f["domain"] for f in factors), "by_priority": _count(f["priority"] for f in factors),
            "by_target": _count(t for t, _ in effects)}


# ======================================================================================================== search
def search(query: str = "", target: str | None = None, domain: str | None = None, k: int = 12,
           priority: str | None = None) -> list[dict]:
    """Factors that match a free-text query, best first, at most k.

    The query is split into concepts (a known phrase such as "home loan", or a single word); each concept also
    matches its synonyms (SYNONYM_GROUPS) at SYNONYM_WEIGHT. A concept scores the weight of the best field it is
    found in (FIELD_WEIGHTS: name and ids 3, domain 1.5, mechanism and indicators 1, notes 0.5) plus BREADTH_BONUS
    per other field it is also found in, and a factor's score is the sum over concepts plus PRIORITY_BONUS per
    priority level. An id or alias as the query finds that factor first. An empty query lists the factors that pass
    the filters, by priority and then by the strength of their effect on `target`. Filters: target (one of the
    five), domain (key or name), priority (low/medium/high). Raises ValueError for an unknown filter value."""
    idx = _default()
    candidates = _filtered(idx, target, domain, priority)
    k = max(1, min(int(k), len(idx.by_id)))
    if not (query or "").strip():
        return [_hit(idx.by_id[fid], 0.0, [], target) for fid in _by_priority(idx, candidates, target)[:k]]
    concepts = _concepts(query)
    exact = idx.alias.get((query or "").strip().upper())
    scored = []
    for fid in candidates:
        score, matched = _score(idx.texts[fid], concepts)
        if fid == exact:
            score += 10 * FIELD_WEIGHTS["ids"]
        if score > 0:
            scored.append((score + PRIORITY_BONUS * _RANK[idx.by_id[fid]["priority"]], fid, matched))
    scored.sort(key=lambda s: (-s[0], s[1]))
    return [_hit(idx.by_id[fid], score, matched, target) for score, fid, matched in scored[:k]]


def expand_query(query: str) -> list[dict]:
    """How search reads a query: the concepts and the terms each one matches, with their weights."""
    return [{"concept": label, "terms": [{"term": t, "weight": w} for t, w in terms]}
            for label, terms in _concepts(query)]


def _filtered(idx: _Index, target: str | None, domain: str | None, priority: str | None) -> list[str]:
    targets = idx.data["targets"]
    if target is not None and target not in targets:
        raise ValueError(f"unknown target {target!r}; use one of {targets}")
    domain_key = _domain_key(idx, domain) if domain is not None else None
    if priority is not None and priority not in _RANK:
        raise ValueError(f"unknown priority {priority!r}; use one of {list(LEVELS)}")
    return [fid for fid, f in idx.by_id.items()
            if (target is None or target in f["affects"]) and (domain_key is None or f["domain"] == domain_key)
            and (priority is None or f["priority"] == priority)]


def _domain_key(idx: _Index, domain: str) -> str:
    wanted = _norm(domain)
    for d in idx.data["domains"]:
        if wanted in (_norm(d["key"]), _norm(d.get("name"))):
            return d["key"]
    raise ValueError(f"unknown domain {domain!r}; use one of {[d['key'] for d in idx.data['domains']]}")


def _by_priority(idx: _Index, fids: list[str], target: str | None) -> list[str]:
    def key(fid: str) -> tuple:
        f = idx.by_id[fid]
        strength = _RANK[f["affects"][target]["strength"]] if target else 0
        return -_RANK[f["priority"]], -strength, fid

    return sorted(fids, key=key)


def _concepts(query: str) -> list[tuple[str, list[tuple[str, float]]]]:
    """(label, [(term, weight)]) per concept: known phrases first, then the remaining words (stop words dropped)."""
    text = f" {_norm(query)} "
    concepts = []
    for group in SYNONYM_GROUPS:
        for phrase in (p for p in group if " " in p):
            if f" {phrase} " in text:
                concepts.append((phrase, _with_synonyms(phrase, group)))
                text = text.replace(f" {phrase} ", " ")
    for word in dict.fromkeys(text.split()):
        if word in _STOPWORDS or len(word) < 2:
            continue
        stem = _stem(word)
        group = next((g for g in SYNONYM_GROUPS if word in g or stem in g), ())
        concepts.append((word, _with_synonyms(stem, group)))
    return concepts


def _with_synonyms(term: str, group: tuple[str, ...]) -> list[tuple[str, float]]:
    return [(term, 1.0), *[(s, SYNONYM_WEIGHT) for s in group if s != term]]


def _score(texts: dict[str, str], concepts: list[tuple[str, list[tuple[str, float]]]]) -> tuple[float, list[str]]:
    """(score, matched concept labels): per concept, the best field hit plus BREADTH_BONUS per other field hit."""
    total, matched = 0.0, []
    for label, terms in concepts:
        hits = [FIELD_WEIGHTS[field] * best for field, text in texts.items()
                if (best := max((w for term, w in terms if _has(text, term)), default=0.0))]
        if hits:
            total += max(hits) + BREADTH_BONUS * (len(hits) - 1)
            matched.append(label)
    return total, matched


def _has(text: str, term: str) -> bool:
    """The term starts a word of the text ("loan" finds "loans"); a short term (3 letters or less) must be a whole
    word, so "cp" does not find "cpi"."""
    padded = f" {text} "
    return f" {term} " in padded if len(term) <= 3 else f" {term}" in padded


def _hit(f: dict, score: float, matched: list[str], target: str | None) -> dict:
    hit = {"id": f["id"], "name": f["name"], "domain": f["domain"], "priority": f["priority"],
           "score": round(score, 3), "matched": matched,
           "targets": {t: e["direction"] for t, e in f["affects"].items()},
           "testable": bool(f.get("testable_on_15_towers"))}
    if target:
        hit["effect"] = {key: f["affects"][target].get(key) for key in ("direction", "strength", "lag",
                                                                         "typical_magnitude")}
    return hit


# ================================================================================================== causal paths
def paths_to_target(factor_id: str, target: str, max_depth: int = 4, limit: int = MAX_PATHS) -> list[dict]:
    """Causal chains from a factor to a target through the graph (no node twice), shortest first, then strongest.
    Each path: nodes (ids, ending with the target), names, signs per edge, sign (the net sign: "-" when an odd
    number of links are negative, "±" when any link is), strength (the weakest link) and length. Raises
    UnknownFactorError for an unknown factor and ValueError for an unknown target."""
    idx = _default()
    start = _canonical(idx, factor_id)
    max_depth = max(1, int(max_depth))
    if target not in idx.data["targets"]:
        raise ValueError(f"unknown target {target!r}; use one of {idx.data['targets']}")
    found: list[list[dict]] = []

    def walk(node: str, trail: list[dict], seen: set[str]) -> None:
        for e in idx.out_edges.get(node, []):
            if e["to"] == target:
                found.append([*trail, e])
            elif e["to"] in idx.out_edges and e["to"] not in seen and len(trail) + 2 <= max_depth:
                walk(e["to"], [*trail, e], seen | {e["to"]})

    walk(start, [], {start})
    paths = [_path_view(idx, start, chain) for chain in found]
    paths.sort(key=lambda p: (p["length"], -_RANK[p["strength"]], p["nodes"]))
    return paths[:max(0, limit)]


def _path_view(idx: _Index, start: str, chain: list[dict]) -> dict:
    nodes = [start, *[e["to"] for e in chain]]
    signs = [e["sign"] for e in chain]
    if "±" in signs:
        net = "±"
    else:
        net = "-" if signs.count("-") % 2 else "+"
    weakest = min((e["strength"] for e in chain), key=lambda s: _RANK[s])
    return {"nodes": nodes, "names": [_node_name(idx, n) for n in nodes], "signs": signs, "sign": net,
            "strength": weakest, "length": len(chain), "notes": [e.get("note") or "" for e in chain]}


# ======================================================================================================= helpers
def _default() -> _Index:
    return _index(str(CATALOGUE_PATH.resolve()))


def _canonical(idx: _Index, factor_id: str) -> str:
    fid = idx.alias.get(str(factor_id or "").strip().upper())
    if fid is None:
        raise UnknownFactorError(f"unknown factor {factor_id!r}; search the catalogue for the id")
    return fid


def _node_name(idx: _Index, node: str) -> str:
    return idx.by_id[node]["name"] if node in idx.by_id else node


def _edge_view(e: dict, end: str) -> dict:
    return {end: e[end], "sign": e["sign"], "strength": e["strength"], "kind": e.get("kind"), "note": e.get("note")}


def _count(values: Iterable[str]) -> dict[str, int]:
    return dict(Counter(values))


def _norm(text: object) -> str:
    """Lower case, with every run of punctuation turned into one space ("Home-loan EMI/income" -> "home loan emi
    income")."""
    return " ".join(re.sub(r"[^a-z0-9]+", " ", str(text or "").lower()).split())


def _stem(word: str) -> str:
    """A light plural strip, so "delays", "facilities" and "launches" search as "delay", "facility", "launch"."""
    if len(word) <= 4:
        return word
    if word.endswith("ies"):
        return word[:-3] + "y"
    if word.endswith(("ches", "shes", "sses", "xes")):
        return word[:-2]
    return word[:-1] if word.endswith("s") and not word.endswith(("ss", "us", "is")) else word
