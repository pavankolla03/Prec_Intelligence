"""Delivery outlook: the chance of handing over by the target date, what drives the delay, and what would recover it.

Method in plain words
---------------------
1. Learn how long work really takes. Completed projects give actual / planned duration per activity type (FND,
   S1–S3, MAS, MEP, LIFT, FIN). The median is the learned slip ratio, also split into monsoon and dry-season work.
2. Sample the remaining work. A finished task keeps its recorded dates. For an unfinished task, the full duration is
   drawn from a triangular distribution (optimistic, planned × learned slip, pessimistic), and only the remaining
   share (1 − % complete) is still to run. A started task keeps its actual start; an unstarted one cannot start
   before the data date.
3. Run the network. For each run, the critical path method (`pi_engine.cpm`) gives the finish date and the critical
   tasks. Across runs this gives the P50 and P80 finish, P(finish ≤ target handover), and the criticality index (the
   share of runs in which a task is critical). Delay drivers are ranked by expected critical delay: the days a task
   runs beyond plan, counted only in runs where it is critical.
4. Test recovery levers on the same random draws (common random numbers, fixed seed), so a difference comes from the
   lever and not from noise. The levers are: a second shift on the most critical structure task (−15% duration),
   aluminium formwork for slabs (−20% on the S-tasks), and resequencing finishes (FIN may start 30 days earlier).
Results are cached in-process by (database, project, runs).
"""
from __future__ import annotations

import copy
import math
from collections import defaultdict
from dataclasses import dataclass, replace
from datetime import date, timedelta
from statistics import median
from typing import TYPE_CHECKING

import numpy as np

from pi_engine.cpm import Activity, cpm, status_update
from pi_mvp import fmt

if TYPE_CHECKING:
    from pi_mvp.config import Settings
    from pi_mvp.data.repository import Repository

SEED = 2027
MIN_RUNS, MAX_RUNS = 50, 20_000
SECOND_SHIFT = 0.85           # duration factor for a second shift on one structure task
ALU_FORMWORK = 0.80           # duration factor for aluminium formwork on slab (S) tasks
FIN_EARLIER_DAYS = 30.0       # finishes may start this many days earlier when resequenced
TOP_DRIVERS = 5
_CACHE: dict[tuple, dict] = {}


def clear_cache() -> None:
    """Forget cached outlooks (e.g. after the database changes)."""
    _CACHE.clear()


# --------------------------------------------------------------------------- learned slip
def slip_ratios(repo: Repository) -> dict[str, dict]:
    """Median actual / planned duration per activity type, overall and split by monsoon overlap."""
    split: dict[str, tuple[list[float], list[float]]] = defaultdict(lambda: ([], []))
    for r in repo.activity_history():
        if r["planned_days"] and r["planned_days"] > 0:
            split[r["activity_type"]][1 if r["monsoon_overlap"] else 0].append(r["actual_days"] / r["planned_days"])
    out = {}
    for kind, (dry, wet) in sorted(split.items()):
        out[kind] = {"median": round(median(dry + wet), 4), "n": len(dry) + len(wet),
                     "monsoon": round(median(wet), 4) if wet else None, "dry": round(median(dry), 4) if dry else None}
    return out


def _activity_type(task: dict, known: dict) -> str | None:
    """'T3-S2' → 'S2'; otherwise the task's head if that is a known type."""
    suffix = task["task_id"].split("-", 1)[-1]
    if suffix in known:
        return suffix
    return task["head"] if task["head"] in known else None


# --------------------------------------------------------------------------- network at the data date
@dataclass
class _Network:
    start: date
    data_day: float
    target_day: float
    acts: dict[str, Activity]
    tasks: dict[str, dict]
    durations: dict[str, float]            # status-updated durations (finished tasks keep their actual span)
    floors: dict[str, float]
    fixed: dict[str, float]
    unfinished: list[str]
    elapsed: dict[str, float]              # days already spent on an unfinished task (0 if not started)
    planned_remaining: dict[str, float]


def _network(repo: Repository, project: dict) -> _Network:
    if project["status"] == "completed":
        raise ValueError(f"{project['id']} is completed (handed over {project['end_date']}); nothing left to simulate")
    sched = repo.schedule(project["id"])
    if not sched:
        raise ValueError(f"{project['id']} has no schedule to simulate")
    target = project["target_handover"] or project["end_date"]
    if not target:
        raise ValueError(f"{project['id']} has no target handover date")
    start = date.fromisoformat(project["start_date"] or min(t["start_date"] for t in sched))

    def day(iso: str) -> float:
        return float((date.fromisoformat(iso) - start).days)

    data_day = day(project["data_date"])
    acts, tasks = {}, {}
    for t in sched:
        pct = float(t["actual_pct"] or 0.0)
        a = Activity(t["task_id"], t["name"], float(t["duration"]),
                     [(p["task"], float(p["lag"])) for p in t["predecessors"]], pct_complete=pct)
        if pct >= 1.0:
            a.actual_start, a.actual_finish = day(t["start_date"]), day(t["end_date"])
        elif pct > 0.0:
            a.actual_start = min(day(t["start_date"]), data_day)
        acts[a.id], tasks[a.id] = a, t
    durations, floors, fixed = status_update(acts, data_day)
    unfinished = [k for k, a in acts.items() if a.actual_finish is None]
    elapsed = {k: (data_day - acts[k].actual_start) if acts[k].actual_start is not None else 0.0 for k in unfinished}
    planned = {k: acts[k].duration * (1.0 - acts[k].pct_complete) for k in unfinished}
    return _Network(start, data_day, day(target), acts, tasks, durations, floors, fixed, unfinished, elapsed, planned)


def _sample_remaining(net: _Network, slips: dict, runs: int, seed: int) -> dict[str, np.ndarray]:
    """Remaining days per unfinished task and run: triangular(opt, planned × slip, pes) × (1 − % complete)."""
    rng = np.random.default_rng(seed)
    out = {}
    for k in net.unfinished:
        t, a = net.tasks[k], net.acts[k]
        kind = _activity_type(t, slips)
        slip = slips[kind]["median"] if kind else 1.0
        lo = min(float(t["opt_duration"] or a.duration), a.duration)
        hi = max(float(t["pes_duration"] or a.duration), a.duration)
        mode = min(max(a.duration * slip, lo), hi)
        full = rng.triangular(lo, mode, hi, runs) if hi > lo else np.full(runs, mode)
        out[k] = full * (1.0 - a.pct_complete)
    return out


# --------------------------------------------------------------------------- simulation
@dataclass
class _Sim:
    finish: np.ndarray                     # project finish, days from project start, per run
    criticality: dict[str, float]          # share of runs in which each unfinished task is critical
    critical_delay: dict[str, float]       # mean days beyond plan, counted in runs where the task is critical


def _simulate(net: _Network, acts: dict[str, Activity], remaining: dict[str, np.ndarray], runs: int) -> _Sim:
    rem = {k: remaining[k].tolist() for k in net.unfinished}
    extra = {k: (remaining[k] - net.planned_remaining[k]).tolist() for k in net.unfinished}
    crit = dict.fromkeys(net.unfinished, 0)
    delay = dict.fromkeys(net.unfinished, 0.0)
    durations = dict(net.durations)
    finish = np.empty(runs)
    for r in range(runs):
        for k in net.unfinished:
            durations[k] = net.elapsed[k] + rem[k][r]
        res = cpm(acts, durations, net.floors, net.fixed)
        finish[r] = res.finish
        for k in res.critical:
            if k in crit:
                crit[k] += 1
                delay[k] += extra[k][r]
    return _Sim(finish, {k: crit[k] / runs for k in crit}, {k: delay[k] / runs for k in delay})


def _to_date(net: _Network, day: float) -> str:
    return (net.start + timedelta(days=math.ceil(day - 1e-9))).isoformat()


def _summary(net: _Network, sim: _Sim) -> dict:
    p50, p80 = (float(x) for x in np.quantile(sim.finish, [0.5, 0.8]))
    return {"p50_day": p50, "p80_day": p80, "p50_finish": _to_date(net, p50), "p80_finish": _to_date(net, p80),
            "p_on_time": round(float((sim.finish <= net.target_day + 1e-9).mean()), 4)}


# --------------------------------------------------------------------------- levers
def _lever_specs(net: _Network, base: _Sim) -> list[tuple[str, list[str], dict[str, float], dict[str, Activity]]]:
    """(name, tasks, duration factors, network) for each lever that applies to the remaining work."""
    structure = [k for k in net.unfinished if net.tasks[k]["head"] == "STR"]
    finishes = [k for k in net.unfinished if net.tasks[k]["head"] == "FIN" and k not in net.fixed]
    specs = []
    if structure:
        top = max(structure, key=lambda k: (base.criticality[k], net.planned_remaining[k]))
        specs.append((f"Second shift on {net.tasks[top]['name']} (−15% duration)", [top], {top: SECOND_SHIFT},
                      net.acts))
        specs.append(("Aluminium formwork for slabs (−20% on S-tasks)", structure,
                      dict.fromkeys(structure, ALU_FORMWORK), net.acts))
    if finishes:
        early = {k: (replace(a, preds=[(p, lag - FIN_EARLIER_DAYS) for p, lag in a.preds]) if k in finishes else a)
                 for k, a in net.acts.items()}
        specs.append((f"Resequence finishes (FIN starts {FIN_EARLIER_DAYS:.0f} days earlier)", finishes, {}, early))
    return specs


def _levers(net: _Network, base: _Sim, base_out: dict, remaining: dict[str, np.ndarray], runs: int) -> list[dict]:
    out = []
    for name, tasks, factors, acts in _lever_specs(net, base):
        scaled = {k: v * factors.get(k, 1.0) for k, v in remaining.items()}
        s = _summary(net, _simulate(net, acts, scaled, runs))
        out.append({"lever": name, "tasks": tasks, "p50_finish": s["p50_finish"], "p80_finish": s["p80_finish"],
                    "p_on_time": s["p_on_time"],
                    "days_saved_p50": round(base_out["p50_day"] - s["p50_day"], 1),
                    "days_saved_p80": round(base_out["p80_day"] - s["p80_day"], 1),
                    "delta_p_on_time": round(s["p_on_time"] - base_out["p_on_time"], 4)})
    return sorted(out, key=lambda x: (-x["days_saved_p50"], -x["delta_p_on_time"]))


# --------------------------------------------------------------------------- output
def _task_rows(net: _Network, sim: _Sim, remaining: dict[str, np.ndarray], slips: dict) -> list[dict]:
    rows = []
    for k in net.unfinished:
        kind = _activity_type(net.tasks[k], slips)
        rows.append({"task_id": k, "name": net.tasks[k]["name"], "activity_type": kind,
                     "pct_complete": round(net.acts[k].pct_complete, 4),
                     "slip_ratio": slips[kind]["median"] if kind else 1.0,
                     "criticality": round(sim.criticality[k], 4),
                     "planned_remaining_days": round(net.planned_remaining[k], 1),
                     "mean_remaining_days": round(float(remaining[k].mean()), 1),
                     "expected_critical_delay_days": round(sim.critical_delay[k], 1)})
    return sorted(rows, key=lambda r: (-r["expected_critical_delay_days"], -r["criticality"], r["task_id"]))


def _tables(project: dict, out: dict, drivers: list[dict], slips: dict, levers: list[dict], runs: int) -> list[dict]:
    finish = fmt.table("Finish date outlook", ["Measure", "Value"], [
        ["P50 finish", out["p50_finish"]], ["P80 finish", out["p80_finish"]],
        ["Target handover", project["target_handover"] or project["end_date"]],
        ["P(finish ≤ target)", fmt.pct(out["p_on_time"])], ["Simulation runs", f"{runs:,}"]])
    drv = fmt.table(f"Top {TOP_DRIVERS} delay drivers", ["Task", "Criticality", "Planned remaining (days)",
                                                         "Simulated remaining (mean days)",
                                                         "Expected critical delay (days)"],
                    [[d["name"], fmt.pct(d["criticality"]), d["planned_remaining_days"], d["mean_remaining_days"],
                      d["expected_critical_delay_days"]] for d in drivers])
    slip = fmt.table("Learned slip ratios (actual / planned, completed projects)",
                     ["Activity", "Median", "Monsoon", "Dry season", "Observations"],
                     [[k, f"×{v['median']:.2f}", "n/a" if v["monsoon"] is None else f"×{v['monsoon']:.2f}",
                       "n/a" if v["dry"] is None else f"×{v['dry']:.2f}", v["n"]] for k, v in slips.items()])
    lev = fmt.table("Recovery levers (same random draws)", ["Lever", "P50 finish", "Days saved (P50)",
                                                            "Days saved (P80)", "P(on time)"],
                    [[x["lever"], x["p50_finish"], x["days_saved_p50"], x["days_saved_p80"],
                      f"{fmt.pct(out['p_on_time'])} → {fmt.pct(x['p_on_time'])}"] for x in levers])
    return [finish, drv, lev, slip]


def _days(n: int) -> str:
    return f"{abs(n)} day" + ("" if abs(n) == 1 else "s")


def _headline(pid: str, target: str, out: dict, late: int, drivers: list[dict], levers: list[dict]) -> str:
    timing = "on the target date" if late == 0 else f"{_days(late)} {'late' if late > 0 else 'early'} vs target"
    text = (f"{pid}: P50 handover {out['p50_finish']} ({timing} {target}), P80 {out['p80_finish']}; "
            f"P(on time) {fmt.pct(out['p_on_time'])}.")
    if drivers:
        text += f" Top delay driver: {drivers[0]['name']} (critical in {fmt.pct(drivers[0]['criticality'])} of runs)."
    if levers:
        text += f" Best lever: {levers[0]['lever']}, saving {levers[0]['days_saved_p50']} days at P50."
    return text


def _compute(repo: Repository, project: dict, runs: int) -> dict:
    slips = slip_ratios(repo)
    net = _network(repo, project)
    remaining = _sample_remaining(net, slips, runs, SEED)
    base = _simulate(net, net.acts, remaining, runs)
    out = _summary(net, base)
    tasks = _task_rows(net, base, remaining, slips)
    drivers = tasks[:TOP_DRIVERS]
    levers = _levers(net, base, out, remaining, runs)
    target = project["target_handover"] or project["end_date"]
    late = math.ceil(out["p50_day"] - 1e-9) - int(net.target_day)
    done = len(net.acts) - len(net.unfinished)
    started = sum(1 for k in net.unfinished if k in net.fixed)
    summary = [f"P50 finish {out['p50_finish']} ({'+' if late > 0 else '-' if late < 0 else ''}{_days(late)} vs target "
               f"{target}); P80 finish {out['p80_finish']}.",
               f"P(finish on or before {target}) = {fmt.pct(out['p_on_time'])} over {runs:,} simulated schedules."]
    summary += [f"Delay driver: {d['name']} — critical in {fmt.pct(d['criticality'])} of runs, "
                f"{d['expected_critical_delay_days']} days expected critical delay "
                f"(learned slip ×{d['slip_ratio']:.2f})."
                for d in drivers[:3]]
    summary += [f"Lever: {x['lever']} → P50 {x['p50_finish']} ({x['days_saved_p50']} days saved), P(on time) "
                f"{fmt.pct(out['p_on_time'])} → {fmt.pct(x['p_on_time'])}." for x in levers]
    caveats = ["Task durations are sampled independently; site-wide shocks (labour, approvals, funding) would widen "
               "the spread.",
               "Resources are not modelled: a second shift assumes crews, supervision and material are available.",
               "Recorded % complete is taken as accurate; finished tasks keep their recorded dates."]
    if len(levers) < 3:
        caveats.append("Some levers do not apply: no unfinished structure tasks or unstarted finishes remain.")
    return {
        "tool": "delivery_outlook", "project_id": project["id"],
        "headline": _headline(project["id"], target, out, late, drivers, levers),
        "summary": summary, "tables": _tables(project, out, drivers, slips, levers, runs),
        "data": {"data_date": project["data_date"], "target_handover": target, "runs": runs, "seed": SEED,
                 "p50_finish": out["p50_finish"], "p80_finish": out["p80_finish"], "p_on_time": out["p_on_time"],
                 "days_late_p50": late, "criticality": {t["task_id"]: t["criticality"] for t in tasks},
                 "tasks": tasks, "drivers": drivers, "slip_ratios": slips, "levers": levers},
        "evidence": [f"Schedule status at {project['data_date']}: {len(net.acts)} tasks ({done} finished, {started} "
                     f"in progress, {len(net.unfinished) - started} not started).",
                     f"Slip ratios: median actual / planned over {sum(v['n'] for v in slips.values())} completed "
                     "activities (pi_activity_history), split by monsoon overlap.",
                     f"Monte Carlo: {runs:,} runs, seed {SEED}; triangular(optimistic, planned × slip, "
                     "pessimistic) on the remaining share; critical path forward and backward pass per run "
                     "(pi_engine.cpm).",
                     "Levers re-simulated on the same random draws (common random numbers)."],
        "caveats": caveats,
    }


def _schedule_fingerprint(repo: Repository, project_id: str) -> tuple:
    tasks = repo.schedule(project_id)
    return (len(tasks), round(sum(float(t.get("actual_pct") or 0) * float(t.get("duration") or 0) for t in tasks), 6),
            round(sum(float(t.get("duration") or 0) for t in tasks), 6))


def _repo_key(repo: Repository) -> str:
    engine = getattr(repo, "engine", None)
    return str(engine.url) if engine is not None else f"repo-{id(repo)}"


def delivery_outlook(repo: Repository, settings: Settings, project_id: str, runs: int = 2000) -> dict:
    """Tool handler: P50/P80 finish, P(on time), criticality, delay drivers, learned slip and recovery levers."""
    if isinstance(runs, bool) or not isinstance(runs, int) or not MIN_RUNS <= runs <= MAX_RUNS:
        raise ValueError(f"runs must be an integer between {MIN_RUNS} and {MAX_RUNS}")
    project = repo.project(project_id)                     # KeyError for an unknown project
    # the data date and a fingerprint of the schedule progress are in the key, so a refreshed database is never
    # answered from a stale cache (loss_outlook recomputes every call; the two must agree in list_projects)
    key = (_repo_key(repo), project_id, runs, str(project.get("data_date")), _schedule_fingerprint(repo, project_id))
    if key not in _CACHE:
        _CACHE[key] = _compute(repo, project, runs)
    return copy.deepcopy(_CACHE[key])
