"""Pattern memory: has this happened before, what did we do, and what worked? (pi_engine.cases, no AI.)

Method in plain words:
  1. The situation. Without one, the project's current situation is read from its own data:
       - stage: duration-weighted % complete of the schedule;
       - steel_3m and brent_3m: the 3-month change of the steel purchase rate (GRNs) and of Brent, to the data date;
       - cpi: earned value (budget × physical %) ÷ billed to date, on the (head, tower) pairs with progress;
       - sales_vs_plan: flats booked in the last 6 months ÷ a plan of 9 per month;
       - monsoon: 1 if the data-date month is June–September;
       - spi, collection_delay and labour_gap: documented defaults, because the demo data holds no baseline
         schedule, collection ledger or labour roster.
     Any feature can be overridden through `situation`.
  2. Search. Past cases (episodes from completed projects: situation at onset, action, outcome six months later,
     takeaway) are compared on standardised features, weighted by the consultant's situation profile for the kind of
     pattern. The result: how often the pattern recurred (similarity ≥ 0.55), the nearest cases with what matched and
     what differed, and outcomes grouped by action, best first.
     Every count is labelled with its scope: episodes of the requested kind vs the whole case base (all kinds).
     When no situation is given and nothing is close to the current one, the search is repeated for the kind's
     typical onset (the median situation of its recorded episodes), and the answer says so.
  3. Validation. Leave-one-project-out: each case's outcome is predicted from its most similar same-action cases in
     other projects and compared with the plain same-action average, with profile weights and with equal weights.
     Computed once per process. Where the gain is small, the cases are evidence, not a sharper prediction.
"""
from __future__ import annotations

import math
from collections import Counter
from statistics import median

from pi_engine import cases as C
from pi_engine.intel_synth import CASE_FEATURES, SITUATION_PROFILES

from pi_mvp import fmt
from pi_mvp.config import Settings
from pi_mvp.data.repository import Repository

DEFAULTS = {"cpi": 0.97, "spi": 0.93, "collection_delay": 42.0, "labour_gap": 0.05, "sales_vs_plan": 1.0}
DEFAULT_REASON = {"cpi": "default: nothing billed yet", "spi": "default: the schedule holds no baseline version",
                  "collection_delay": "default: no collection ledger in the data",
                  "labour_gap": "default: no labour roster in the data", "sales_vs_plan": "default: no flats on sale"}
SALES_PLAN_PER_MONTH = 9
SALES_WINDOW_MONTHS = 6
MONSOON_MONTHS = range(6, 10)
LOWER_IS_BETTER = {"steel-spike": True, "slab-cycle-slip": True, "sales-slowdown": False}
REPEAT_THRESHOLD = 0.55
MAX_K = 50
LITTLE_GAIN = 0.05

_VALIDATION: dict[str, dict] = {}


# ------------------------------------------------------------------ the current situation, from data
def _three_month_change(months: list[str], values: list[float | None], month: str) -> float | None:
    pairs = [(m, v) for m, v in zip(months, values) if v is not None and m <= month]
    if len(pairs) < 4:
        return None
    return pairs[-1][1] / pairs[-4][1] - 1


def _stage(repo: Repository, project_id: str, status: str) -> tuple[float, str]:
    tasks = repo.schedule(project_id)
    total = sum(t["duration"] for t in tasks)
    if total > 0:
        done = sum(t["actual_pct"] * t["duration"] for t in tasks) / total
        return done, "derived: duration-weighted schedule progress"
    return (1.0, "completed project") if status == "completed" else (0.0, "default: no schedule loaded")


def _cpi(repo: Repository, project_id: str) -> float | None:
    progress = repo.progress_by_head(project_id)
    location = {w["wo_id"]: w["location"] for w in repo.work_orders(project_id)}
    earned = sum(b["budget"] * progress[(b["head"], b["location"])] for b in repo.budget_lines(project_id)
                 if (b["head"], b["location"]) in progress)
    billed = sum(b["gross"] for b in repo.bills(project_id) if (b["head"], location.get(b["wo_id"])) in progress)
    return earned / billed if billed > 0 else None


def _sales_vs_plan(repo: Repository, project_id: str) -> float | None:
    units = repo.units(project_id)
    if not units:
        return None
    recent = sum(1 for u in units if u["sold_month"] is not None
                 and u["sold_month"] >= u["months_observed"] - SALES_WINDOW_MONTHS)
    return recent / (SALES_PLAN_PER_MONTH * SALES_WINDOW_MONTHS)


def current_situation(repo: Repository, project_id: str) -> tuple[dict[str, float], dict[str, str]]:
    """The project's situation at its data date, in the case-base features, with the source of each value."""
    proj = repo.project(project_id)
    month = (proj["data_date"] or proj["end_date"] or "9999-12")[:7]
    rates, drv = repo.purchase_rates(), repo.driver_index()
    derived = {
        "steel_3m": (_three_month_change(rates["months"], rates.get("steel", []), month),
                     "derived: steel purchase rate (GRNs), 3-month change"),
        "brent_3m": (_three_month_change(drv["months"], drv["brent"], month), "derived: Brent, 3-month change"),
        "cpi": (_cpi(repo, project_id), "derived: earned value ÷ billed to date"),
        "sales_vs_plan": (_sales_vs_plan(repo, project_id),
                          f"derived: bookings in the last {SALES_WINDOW_MONTHS} months ÷ "
                          f"{SALES_PLAN_PER_MONTH} per month plan"),
        "monsoon": (float(int(month[5:7]) in MONSOON_MONTHS), f"derived: data-date month {month}"),
    }
    sit, src = {}, {}
    sit["stage"], src["stage"] = _stage(repo, project_id, proj["status"])
    for f, (value, source) in derived.items():
        if value is None:
            value, source = DEFAULTS.get(f, 0.0), DEFAULT_REASON.get(f, "default")
        sit[f], src[f] = value, source
    for f in ("spi", "collection_delay", "labour_gap"):
        sit[f], src[f] = DEFAULTS[f], DEFAULT_REASON[f]
    return {f: float(sit[f]) for f in CASE_FEATURES}, {f: src[f] for f in CASE_FEATURES}


def _apply_overrides(sit: dict, src: dict, overrides: dict | None) -> None:
    if overrides is None:
        return
    if not isinstance(overrides, dict):
        raise ValueError("situation must be an object of feature: value")
    unknown = sorted(set(overrides) - set(CASE_FEATURES))
    if unknown:
        raise ValueError(f"unknown situation features {unknown}; allowed: {CASE_FEATURES}")
    for f, v in overrides.items():
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v):
            raise ValueError(f"situation[{f!r}] must be a number, got {v!r}")
        sit[f], src[f] = float(v), "given"


# ------------------------------------------------------------------ validation (cached per process)
def validation(repo: Repository) -> dict:
    """Leave-one-project-out check of the case search, with equal weights and with the situation profiles."""
    key = str(repo.engine.url)
    if key not in _VALIDATION:
        cb = C.CaseBase(repo.cases(), CASE_FEATURES)
        _VALIDATION[key] = {"equal": C.lopo_validation(cb),
                            "profiles": C.lopo_validation(cb, profiles=SITUATION_PROFILES)}
    return _VALIDATION[key]


def _validation_for(repo: Repository, kind: str) -> dict | None:
    v = validation(repo)
    eq, pr = v["equal"]["by_kind"].get(kind), v["profiles"]["by_kind"].get(kind)
    if not eq or not pr:
        return None
    return {"kind": kind, "n": pr["n"], "improvement_profile": pr["improvement"],
            "improvement_equal": eq["improvement"], "share_better_profile": pr["share_better"],
            "mae_similar": pr["mae_similar"], "mae_average": pr["mae_average"]}


# ------------------------------------------------------------------ outputs
def _plural(n: int, word: str) -> str:
    return f"{n} {word}{'' if n == 1 else 's'}"


def _neighbour_row(n: dict) -> dict:
    keep = ("id", "project", "month", "action", "outcome", "unit", "similarity", "matches_on", "differs_on", "takeaway")
    return {k: n.get(k) for k in keep}


def _tables(neighbours: list[dict], actions: list[dict], sit: dict, src: dict, val: dict | None) -> list[dict]:
    tables = [
        fmt.table("What we did and what happened (nearest cases, best first)",
                  ["Action", "Cases", "Median outcome", "Range", "Projects", "Takeaway (closest case)"],
                  [[a["action"], a["n"], f"{a['median']:+.2f} {a['unit']}", f"{a['min']:+.2f} to {a['max']:+.2f}",
                    ", ".join(a["projects"]), f"{a['takeaway']} ({a['closest']})"] for a in actions]),
        fmt.table("Nearest past cases", ["Case", "Action", "Outcome", "Similarity", "Matches on", "Differs on"],
                  [[f"{n['project']} {n['month']}", n["action"], f"{n['outcome']:+.2f}", f"{n['similarity']:.2f}",
                    ", ".join(n["matches_on"]) or "—", ", ".join(n["differs_on"]) or "—"] for n in neighbours]),
        fmt.table("Situation used", ["Feature", "Value", "Source"],
                  [[f, f"{sit[f]:.3f}", src[f]] for f in CASE_FEATURES]),
    ]
    if val:
        tables.append(fmt.table("Is the search trustworthy? Leave-one-project-out check",
                                ["Weights", "Error reduction vs same-action average", "Cases"],
                                [["Situation profile", fmt.pct(val["improvement_profile"]), val["n"]],
                                 ["Equal weights", fmt.pct(val["improvement_equal"]), val["n"]]]))
    return tables


def _headline(kind: str, rep: dict, actions: list[dict], scope: dict, pid: str, given: bool) -> str:
    recorded = (f"{scope['n_kind']} {kind} episodes recorded in {_plural(scope['projects_kind'], 'past project')}"
                if scope["n_kind"] else f"no {kind} episodes recorded in past projects")
    if rep["cases"]:
        found = (f"Yes: {rep['cases']} similar {kind} episodes in {len(rep['projects'])} past projects (of "
                 f"{recorded})")
    else:
        which = "the given" if given else "the current"
        found = (f"{recorded[0].upper()}{recorded[1:]}, but none is close to {pid}'s {which.split()[1]} situation "
                 f"(similarity ≥ {REPEAT_THRESHOLD}); the nearest cases are shown")
    if not actions:
        return found + "."
    best, worst = actions[0], actions[-1]
    text = (f"{found}. Best outcome: {best['action']} (median {best['median']:+.2f} {best['unit']}, "
            f"{_plural(best['n'], 'case')})")
    return text + (f"; worst: {worst['action']} (median {worst['median']:+.2f})." if worst is not best else ".")


def _situation_line(project_id: str, sit: dict) -> str:
    return (f"Situation used ({project_id}): stage {fmt.pct(sit['stage'])}, steel 3-month {sit['steel_3m']:+.1%}, "
            f"Brent 3-month {sit['brent_3m']:+.1%}, sales at {fmt.pct(sit['sales_vs_plan'])} of plan, "
            f"CPI {sit['cpi']:.2f}, SPI {sit['spi']:.2f}.")


def _validation_line(val: dict) -> str:
    line = (f"Leave-one-project-out check ({val['n']} {val['kind']} cases): similar cases cut the prediction error by "
            f"{fmt.pct(val['improvement_profile'])} with the situation profile vs {fmt.pct(val['improvement_equal'])} "
            "with equal weights.")
    if val["improvement_profile"] < LITTLE_GAIN:
        line += " The gain is small: read the cases as evidence, not as a sharper prediction."
    return line


def _scope(cb: C.CaseBase, kind: str) -> dict:
    """How many episodes the search ran over: of the requested kind, and of all kinds (labelled, never bare)."""
    counts = Counter(c["kind"] for c in cb.cases)
    return {"n_kind": counts.get(kind, 0), "n_all_kinds": len(cb.cases),
            "projects_kind": len({c["project"] for c in cb.cases if c["kind"] == kind}),
            "by_kind": dict(sorted(counts.items()))}


def _scope_line(scope: dict, kind: str, pid: str) -> str:
    parts = ", ".join(f"{n} {k}" for k, n in scope["by_kind"].items())
    return (f"Case base: {scope['n_all_kinds']} recorded episodes of all kinds ({parts}) from past projects other "
            f"than {pid}; this search used the {scope['n_kind']} {kind} episodes.")


def _median_onset(cases: list[dict], kind: str) -> dict[str, float]:
    """The median onset value of each key feature (profile weight ≥ 1) over the recorded episodes of a kind."""
    own = [c for c in cases if c["kind"] == kind]
    return {f: float(median(c["features"][f] for c in own)) for f, w in SITUATION_PROFILES[kind].items()
            if w >= 1.0} if own else {}


def typical_situation(repo: Repository, kind: str, project_id: str | None = None) -> dict[str, float]:
    """The typical onset of a kind (median of its recorded episodes in projects other than project_id), as
    situation overrides for find_similar_cases: "has a steel spike happened before?" with no size given."""
    if kind not in SITUATION_PROFILES:
        raise ValueError(f"kind must be one of {sorted(SITUATION_PROFILES)}, got {kind!r}")
    return {f: round(v, 4) for f, v in _median_onset([c for c in repo.cases() if c["project"] != project_id],
                                                     kind).items()}


def _typical_onset(cb: C.CaseBase, kind: str, sit: dict, profile: dict, k: int) -> dict | None:
    """The kind's median onset situation (its key features; the rest as given) and what matches it."""
    own = [c for c in cb.cases if c["kind"] == kind]
    if not own:
        return None
    typical = {**sit, **_median_onset(cb.cases, kind)}
    neighbours = [_neighbour_row(n) for n in cb.search(typical, k=k, kind=kind, profile=profile)]
    rep = cb.repeated(typical, threshold=REPEAT_THRESHOLD, kind=kind, profile=profile)
    actions = sorted(C.CaseBase.by_action(neighbours), key=lambda a: a["median"], reverse=not LOWER_IS_BETTER[kind])
    return {"situation": typical, "features": [f for f, w in profile.items() if w >= 1.0], "repeated": rep,
            "by_action": actions, "n_kind": len(own)}


def _typical_line(kind: str, t: dict) -> str:
    shown = ", ".join(f"{f} {t['situation'][f]:+.1%}" if f.endswith("_3m") else f"{f} {t['situation'][f]:.2f}"
                      for f in t["features"])
    line = (f"At a typical {kind} onset (median of the {t['n_kind']} recorded {kind} episodes: {shown}), "
            f"{t['repeated']['cases']} {kind} episodes in {len(t['repeated']['projects'])} past projects are similar")
    if t["by_action"]:
        best = t["by_action"][0]
        line += (f"; best outcome there: {best['action']} (median {best['median']:+.2f} {best['unit']}, "
                 f"{_plural(best['n'], 'case')})")
    return line + ". Shown because nothing is close to the current situation; give a situation to search for it."


# ------------------------------------------------------------------ tool handler
def find_similar_cases(repo: Repository, settings: Settings, kind: str, project_id: str | None = None,
                       situation: dict | None = None, k: int = 8) -> dict:
    """Past cases like the project's situation: how often it recurred, what was done and what worked."""
    if kind not in SITUATION_PROFILES:
        raise ValueError(f"kind must be one of {sorted(SITUATION_PROFILES)}, got {kind!r}")
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= MAX_K:
        raise ValueError(f"k must be a whole number from 1 to {MAX_K}, got {k!r}")
    live = repo.live_project_ids()
    pid = project_id or (live[0] if live else None)
    if pid is None:
        raise ValueError("no project given and no live project in the data")
    try:
        sit, src = current_situation(repo, pid)
    except KeyError as e:
        raise ValueError(f"unknown project {pid!r}") from e
    _apply_overrides(sit, src, situation)

    profile = SITUATION_PROFILES[kind]
    cb = C.CaseBase([c for c in repo.cases() if c["project"] != pid], CASE_FEATURES)   # never match a project to itself
    neighbours = [_neighbour_row(n) for n in cb.search(sit, k=k, kind=kind, profile=profile)]
    rep = cb.repeated(sit, threshold=REPEAT_THRESHOLD, kind=kind, profile=profile)
    actions = sorted(C.CaseBase.by_action(neighbours), key=lambda a: a["median"], reverse=not LOWER_IS_BETTER[kind])
    val = _validation_for(repo, kind)
    scope = _scope(cb, kind)
    typical = _typical_onset(cb, kind, sit, profile, k) if situation is None and not rep["cases"] else None

    summary = [_situation_line(pid, sit)]
    if typical:
        summary.append(_typical_line(kind, typical))
    summary += [f"{a['action']}: median {a['median']:+.2f} {a['unit']} over {_plural(a['n'], 'case')} (range "
                f"{a['min']:+.2f} to {a['max']:+.2f}). Takeaway: {a['takeaway']}" for a in actions]
    if val:
        summary.append(_validation_line(val))
    return {
        "tool": "find_similar_cases", "project_id": pid,
        "headline": _headline(kind, rep, actions, scope, pid, situation is not None), "summary": summary,
        "tables": _tables(neighbours, actions, sit, src, val),
        "data": {"kind": kind, "situation": sit, "situation_sources": src, "profile": profile, "repeated": rep,
                 "neighbours": neighbours, "by_action": actions, "validation": val,
                 "better": "lower" if LOWER_IS_BETTER[kind] else "higher",
                 "n_episodes_of_kind": scope["n_kind"], "n_episodes_all_kinds": scope["n_all_kinds"],
                 "case_counts_by_kind": scope["by_kind"], "typical_onset": typical},
        "evidence": [
            _scope_line(scope, kind, pid),
            f"Similarity = 1 / (1 + weighted distance on z-scores), weights from the {kind} situation profile "
            f"({', '.join(f'{f} {w:g}' for f, w in profile.items())}; other features 0.1).",
            f"Repeated = cases with similarity ≥ {REPEAT_THRESHOLD}; outcomes are recorded six months after onset, in "
            "the unit shown with each case.",
            "Each answer is the past cases themselves, traceable to project and month.",
        ],
        "caveats": [
            "Outcomes are associations from past episodes; the situation and the action both shaped them.",
            "spi, collection_delay and labour_gap are documented defaults unless given; override them when known.",
        ],
    }
