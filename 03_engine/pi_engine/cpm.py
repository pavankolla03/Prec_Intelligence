"""Critical Path Method, status-date updating and time-cost crashing (deterministic).

Forward pass:  ES(a) = max(floor(a), max over preds p of EF(p) + lag)      EF = ES + duration
Backward pass: LF(a) = min over succs s of LS(s) - lag (project finish if none)   LS = LF - duration
Total float TF = LS - ES; critical activities have TF ~ 0.
Status update at data date D: completed work keeps its actual dates, in-progress work finishes at
D + remaining, unstarted work cannot start before D. Supports finish-to-start links with lags/leads.
Crashing here is greedy (cheapest critical day first), which is optimal for a single critical path;
parallel critical paths need an LP/CP-SAT time-cost trade-off model (see D03 blueprint).
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

EPS = 1e-6


@dataclass
class Activity:
    id: str
    name: str
    duration: float                                   # baseline (original) duration, days
    preds: list[tuple[str, float]] = field(default_factory=list)   # (predecessor id, FS lag days)
    pct_complete: float = 0.0
    remaining: float | None = None                    # remaining duration at the data date
    actual_start: float | None = None                 # day offset from project start
    actual_finish: float | None = None
    crash_max: float = 0.0                            # days that can still be bought back
    crash_cost_per_day: float | None = None
    cost_code: str | None = None


@dataclass
class CPMResult:
    es: dict[str, float]
    ef: dict[str, float]
    ls: dict[str, float]
    lf: dict[str, float]
    tf: dict[str, float]
    finish: float
    critical: list[str]


def topological_order(acts: dict[str, Activity]) -> list[str]:
    indeg = {a: 0 for a in acts}
    succs: dict[str, list[str]] = {a: [] for a in acts}
    for a in acts.values():
        for p, _ in a.preds:
            if p not in acts:
                raise KeyError(f"{a.id} depends on unknown activity {p}")
            indeg[a.id] += 1
            succs[p].append(a.id)
    q = deque(sorted(a for a, d in indeg.items() if d == 0))
    order = []
    while q:
        n = q.popleft()
        order.append(n)
        for s in succs[n]:
            indeg[s] -= 1
            if indeg[s] == 0:
                q.append(s)
    if len(order) != len(acts):
        raise ValueError("schedule network contains a cycle")
    return order


def successors(acts: dict[str, Activity]) -> dict[str, list[tuple[str, float]]]:
    out: dict[str, list[tuple[str, float]]] = {a: [] for a in acts}
    for a in acts.values():
        for p, lag in a.preds:
            out[p].append((a.id, lag))
    return out


def cpm(acts: dict[str, Activity], durations: dict[str, float] | None = None,
        start_floor: dict[str, float] | None = None, fixed_start: dict[str, float] | None = None) -> CPMResult:
    """fixed_start: actual starts, which override network logic (actuals beat the plan)."""
    dur = {a: (durations or {}).get(a, acts[a].duration) for a in acts}
    floor = start_floor or {}
    fixed = fixed_start or {}
    order = topological_order(acts)
    es, ef = {}, {}
    for a in order:
        if a in fixed:
            start = fixed[a]
        else:
            start = floor.get(a, 0.0)
            for p, lag in acts[a].preds:
                start = max(start, ef[p] + lag)
        es[a], ef[a] = start, start + dur[a]
    finish = max(ef.values()) if ef else 0.0
    succ = successors(acts)
    ls, lf = {}, {}
    for a in reversed(order):
        late_finish = finish
        for s, lag in succ[a]:
            late_finish = min(late_finish, ls[s] - lag)
        lf[a], ls[a] = late_finish, late_finish - dur[a]
    tf = {a: ls[a] - es[a] for a in acts}
    critical = [a for a in order if tf[a] <= EPS]
    return CPMResult(es, ef, ls, lf, tf, finish, critical)


def status_update(acts: dict[str, Activity], data_date: float) -> tuple[dict[str, float], dict[str, float], dict[str, float]]:
    """Durations, start floors (unstarted work) and fixed starts (started work) at the data date."""
    durations, floors, fixed = {}, {}, {}
    for a in acts.values():
        if a.actual_finish is not None:
            fixed[a.id] = a.actual_start if a.actual_start is not None else 0.0
            durations[a.id] = a.actual_finish - fixed[a.id]
        elif a.actual_start is not None:
            remaining = a.remaining if a.remaining is not None else a.duration * (1 - a.pct_complete)
            fixed[a.id] = a.actual_start
            durations[a.id] = (data_date - a.actual_start) + remaining
        else:
            floors[a.id] = data_date
            durations[a.id] = a.remaining if a.remaining is not None else a.duration
    return durations, floors, fixed


def downstream(acts: dict[str, Activity], start_ids: list[str]) -> list[str]:
    succ = successors(acts)
    seen, q = set(), deque(start_ids)
    while q:
        n = q.popleft()
        for s, _ in succ[n]:
            if s not in seen:
                seen.add(s)
                q.append(s)
    return [a for a in topological_order(acts) if a in seen]


def crash_plan(acts: dict[str, Activity], durations: dict[str, float], floors: dict[str, float],
               target_finish: float, data_date: float, fixed: dict[str, float] | None = None, step: float = 1.0) -> dict:
    """Greedy time-cost trade-off: buy back days on the cheapest crashable critical activity."""
    dur = dict(durations)
    capacity = {a.id: a.crash_max for a in acts.values()
                if a.crash_max > 0 and a.crash_cost_per_day is not None and a.actual_finish is None}
    plan: dict[str, float] = {}
    cost = 0.0
    res = cpm(acts, dur, floors, fixed)
    while res.finish > target_finish + EPS:
        options = sorted((a for a in res.critical if capacity.get(a, 0) > EPS and dur[a] > step),
                         key=lambda a: acts[a].crash_cost_per_day)
        accepted = False
        for best in options:                     # accept the cheapest day that actually shortens the project
            cut = min(step, capacity[best])
            trial = dict(dur)
            trial[best] -= cut
            r2 = cpm(acts, trial, floors, fixed)
            if r2.finish < res.finish - EPS:
                dur, res = trial, r2
                capacity[best] -= cut
                plan[best] = plan.get(best, 0.0) + cut
                cost += cut * acts[best].crash_cost_per_day
                accepted = True
                break
        if not accepted:                         # parallel critical paths need simultaneous crashing (LP/CP-SAT)
            break
    return {"plan": plan, "cost": cost, "achieved_finish": res.finish, "target_finish": target_finish,
            "fully_recovered": res.finish <= target_finish + EPS}
