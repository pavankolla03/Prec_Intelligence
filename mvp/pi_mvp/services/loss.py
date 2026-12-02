"""Loss outlook: forecast the final cost (EAC) of a project by budget head, and the loss against budget.

Method in plain words
---------------------
1. Position per head and location. Budget is the sum of the budget lines. Committed is the value of the work orders
   (WOs). Billed is the gross of the running-account bills. Physical % is schedule progress, weighted by task
   duration across the head's tasks.
2. What is still to come. Remaining committed work = committed − billed (never below 0). Unawarded budget =
   budget − committed (never below 0), except on a line whose work is physically complete: there the gap is a
   buyout saving, not cost still to come. A WO billed ahead of its physical progress (billed − physical % × WO value)
   is flagged, and the over-billed amount is not counted as progress: the work is still to be done, so it stays
   exposed to overrun.
3. How much each head usually overruns. For completed projects, final cost / budget − 1 per head is kept as
   statistical memory: `pi_engine.memory.Moments` (mean and Student-t predictive P10/P90), and
   `pi_engine.memory.Counts` for the share of projects that overran by more than 5% (Beta posterior with a 90%
   interval).
4. EAC = billed + remaining committed + unawarded + (remaining committed + over-billed + unawarded) × overrun.
   With no over-billing this is billed + remaining committed × (1 + overrun) + unawarded × (1 + overrun).
5. Uncertainty. A Monte Carlo draws each head's overrun from its predictive distribution. All heads share one
   project shock (correlation 0.35, as in `pi_engine.montecarlo`), because heads on one site share management and
   market conditions. EAC never falls below what is already billed. The totals give P10/P50/P90, the forecast loss
   (EAC − budget) and P(loss > 0).
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import TYPE_CHECKING

import numpy as np
from scipy.special import ndtr, stdtrit

from pi_engine.memory import Counts, Moments
from pi_mvp import fmt

if TYPE_CHECKING:
    from pi_mvp.config import Settings
    from pi_mvp.data.repository import Repository

HEAD_ORDER = ("FND", "STR", "MAS", "MEP", "FIN", "LIFT", "EXT", "PRE")
OVERRUN_EVENT = 0.05          # a head "overran" when its final cost exceeded budget by more than 5%
OVERBILL_TOL = 0.02           # over-billing: billed − physical % × WO value above 2% of WO value
COMMIT_TOL = 0.01             # commitments more than 1% above their budget line are flagged
HIGH_RATE = 0.60              # posterior share of overrunning projects at or above this is a "high" history
RHO = 0.35                    # shared project shock between heads
DRAWS = 20_000
SEED = 11
POOLED = "ALL"                # memory key for all heads pooled (used when a head has too little history)
UNASSIGNED = "UNASSIGNED"     # location for bills whose work order is missing


# --------------------------------------------------------------------------- overrun memory
def _overrun_stats(ratios: list[float]) -> dict:
    m = Moments.of(ratios)
    c = Counts(sum(x > OVERRUN_EVENT for x in ratios), len(ratios))
    sd = math.sqrt(m.var) if m.n > 1 else float("nan")
    return {"n": m.n, "mean": m.mean, "sd": sd, "p10": m.predictive(0.10), "p90": m.predictive(0.90),
            "events": c.events, "rate": c.rate(), "rate_lo": c.rate(0.05), "rate_hi": c.rate(0.95)}


def overrun_memory(repo: Repository) -> dict:
    """Overrun statistics per head (and pooled) from completed projects' final cost vs budget."""
    ratios: dict[str, list[float]] = defaultdict(list)
    projects: set[str] = set()
    for r in repo.head_outcomes():
        if r["budget"]:
            ratios[r["head"]].append(r["final_cost"] / r["budget"] - 1.0)
            projects.add(r["project_id"])
    pooled = [x for xs in ratios.values() for x in xs]
    heads = {h: _overrun_stats(xs) for h, xs in ratios.items()}
    heads[POOLED] = _overrun_stats(pooled)
    return {"heads": heads, "projects": sorted(projects)}


def _stats_for(memory: dict, head: str) -> tuple[dict, bool]:
    """The head's own statistics, or the pooled ones (second value True) when it has fewer than 3 projects."""
    own = memory["heads"].get(head)
    if own is not None and own["n"] >= 3:
        return own, False
    if memory["heads"][POOLED]["n"] < 3:
        raise ValueError("too few completed projects to learn overruns from (need at least 3 head outcomes)")
    return memory["heads"][POOLED], True


# --------------------------------------------------------------------------- position
def _empty_line() -> dict:
    return dict.fromkeys(("budget", "committed", "billed", "remaining", "overbilled"), 0.0) | {"wo_ids": []}


def _billed_by_wo(repo: Repository, project_id: str) -> dict[str, tuple[str, float]]:
    out: dict[str, tuple[str, float]] = {}
    for b in repo.bills(project_id):
        head, amount = out.get(b["wo_id"], (b["head"], 0.0))
        out[b["wo_id"]] = (head, amount + float(b["gross"] or 0.0))
    return out


def _wo_check(wo: dict, billed: float, physical: float | None) -> dict:
    earned = None if physical is None else physical * wo["value"]
    over = 0.0 if earned is None else max(0.0, billed - earned)
    return {"wo_id": wo["wo_id"], "head": wo["head"], "location": wo["location"], "vendor": wo["vendor"],
            "value": float(wo["value"]), "billed": billed, "physical_pct": physical, "earned": earned,
            "overbilled": over, "overbilled_pct": over / wo["value"] if wo["value"] else 0.0}


def positions(repo: Repository, project_id: str) -> tuple[dict[tuple[str, str], dict], list[dict]]:
    """Per (head, location): budget, committed, billed, remaining committed, over-billed, unawarded.
    Also returns one progress check per work order (billed vs physical % × value)."""
    progress = repo.progress_by_head(project_id)
    billed = _billed_by_wo(repo, project_id)
    lines: dict[tuple[str, str], dict] = defaultdict(_empty_line)
    for b in repo.budget_lines(project_id):
        lines[(b["head"], b["location"])]["budget"] += float(b["budget"])
    checks = []
    for w in repo.work_orders(project_id):
        key = (w["head"], w["location"])
        _, amount = billed.pop(w["wo_id"], (w["head"], 0.0))
        check = _wo_check(w, amount, progress.get(key))
        line = lines[key]
        line["committed"] += check["value"]
        line["billed"] += amount
        line["remaining"] += max(0.0, check["value"] - amount)
        line["overbilled"] += check["overbilled"]
        line["wo_ids"].append(w["wo_id"])
        checks.append(check)
    for head, amount in billed.values():                     # bills with no matching work order still cost money
        lines[(head, UNASSIGNED)]["billed"] += amount
    for key, line in lines.items():                          # finished scope leaves no unawarded cost behind
        done = progress.get(key, 0.0) >= 1.0
        line["unawarded"] = 0.0 if done else max(0.0, line["budget"] - line["committed"])
    return dict(lines), checks


def _head_physical(repo: Repository, project_id: str) -> dict[str, float]:
    num: dict[str, float] = defaultdict(float)
    den: dict[str, float] = defaultdict(float)
    for t in repo.schedule(project_id):
        num[t["head"]] += (t["actual_pct"] or 0.0) * t["duration"]
        den[t["head"]] += t["duration"]
    return {h: num[h] / den[h] for h in den if den[h] > 0}


def _ordered_heads(names: set[str]) -> list[str]:
    return [h for h in HEAD_ORDER if h in names] + sorted(names - set(HEAD_ORDER))


def _heads(lines: dict, physical: dict[str, float], memory: dict) -> list[dict]:
    out = []
    for h in _ordered_heads({k[0] for k in lines}):
        mine = [v for k, v in lines.items() if k[0] == h]
        tot = {f: sum(v[f] for v in mine) for f in ("budget", "committed", "billed", "remaining", "overbilled",
                                                    "unawarded")}
        stats, pooled = _stats_for(memory, h)
        out.append(tot | {"head": h, "physical_pct": physical.get(h), "stats": stats, "pooled_history": pooled,
                          "base": tot["billed"] + tot["remaining"] + tot["unawarded"],
                          "exposure": tot["remaining"] + tot["overbilled"] + tot["unawarded"]})
    return out


# --------------------------------------------------------------------------- simulation
def simulate_eac(heads: list[dict], draws: int = DRAWS, seed: int = SEED, rho: float = RHO) -> np.ndarray:
    """EAC draws, shape (draws, heads). Overrun per head = mean + Student-t predictive quantile × scale, driven by
    correlated normal scores (one shared project shock)."""
    rng = np.random.default_rng(seed)
    z = math.sqrt(rho) * rng.standard_normal((draws, 1)) + math.sqrt(1 - rho) * rng.standard_normal((draws, len(heads)))
    cols = []
    for j, h in enumerate(heads):
        s = h["stats"]
        overrun = s["mean"] + stdtrit(s["n"] - 1, ndtr(z[:, j])) * s["sd"] * math.sqrt(1 + 1 / s["n"])
        cols.append(np.maximum(h["billed"], h["base"] + h["exposure"] * overrun))
    return np.column_stack(cols)


def _quantiles(x: np.ndarray) -> dict[str, float]:
    q10, q50, q90 = np.quantile(x, [0.1, 0.5, 0.9])
    return {"p10": round(float(q10)), "p50": round(float(q50)), "p90": round(float(q90)),
            "mean": round(float(x.mean()))}


# --------------------------------------------------------------------------- flags
def _commitment_flags(lines: dict) -> list[dict]:
    out = []
    for (head, loc), v in sorted(lines.items()):
        if v["committed"] > v["budget"] * (1 + COMMIT_TOL):
            excess = v["committed"] - v["budget"]
            ratio = excess / v["budget"] if v["budget"] else None
            detail = (f"committed {fmt.inr(v['committed'])} vs budget {fmt.inr(v['budget'])} "
                      + (f"(+{fmt.pct(ratio)})" if ratio is not None else "(no budget line)"))
            out.append({"type": "commitment_over_budget", "head": head, "location": loc, "wo_ids": v["wo_ids"],
                        "budget": round(v["budget"]), "committed": round(v["committed"]), "excess": round(excess),
                        "excess_pct": None if ratio is None else round(ratio, 4),
                        "item": ", ".join(v["wo_ids"]) or f"{head} {loc}", "detail": detail})
    return out


def _overbilling_flags(checks: list[dict]) -> list[dict]:
    out = []
    for c in checks:
        if c["earned"] is not None and c["billed"] - c["earned"] > OVERBILL_TOL * c["value"]:
            detail = (f"billed {fmt.inr(c['billed'])} vs physical {fmt.pct(c['physical_pct'])} × WO "
                      f"{fmt.inr(c['value'])} = {fmt.inr(c['earned'])}; ahead by {fmt.inr(c['overbilled'])} "
                      f"({fmt.pct(c['overbilled_pct'])} of WO)")
            out.append({"type": "over_billing", "wo_id": c["wo_id"], "head": c["head"], "location": c["location"],
                        "vendor": c["vendor"], "billed": round(c["billed"]), "earned": round(c["earned"]),
                        "physical_pct": round(c["physical_pct"], 4), "excess": round(c["overbilled"]),
                        "excess_pct": round(c["overbilled_pct"], 4), "item": c["wo_id"], "detail": detail})
    return out


def _history_flags(heads: list[dict]) -> list[dict]:
    out = []
    for h in sorted(heads, key=lambda h: -h["stats"]["rate"]):
        s = h["stats"]
        if not h["pooled_history"] and s["rate"] >= HIGH_RATE:
            detail = (f"{s['events']} of {s['n']} past projects overran by more than {fmt.pct(OVERRUN_EVENT, 0)} "
                      f"(posterior share {fmt.pct(s['rate'])}, "
                      f"90% interval {fmt.pct(s['rate_lo'])}–{fmt.pct(s['rate_hi'])}); "
                      f"mean overrun {fmt.pct(s['mean'])}")
            out.append({"type": "high_overrun_history", "head": h["head"], "rate": round(s["rate"], 4),
                        "rate_lo": round(s["rate_lo"], 4), "rate_hi": round(s["rate_hi"], 4),
                        "mean_overrun": round(s["mean"], 4), "item": h["head"], "detail": detail})
    return out


# --------------------------------------------------------------------------- output
def _head_record(h: dict, sims: np.ndarray) -> dict:
    s = h["stats"]
    q = _quantiles(sims)
    physical = None if h["physical_pct"] is None else round(h["physical_pct"], 4)
    return {"head": h["head"], "budget": round(h["budget"]), "committed": round(h["committed"]),
            "billed": round(h["billed"]), "physical_pct": physical,
            "remaining_committed": round(h["remaining"]), "overbilled": round(h["overbilled"]),
            "unawarded": round(h["unawarded"]), "exposure": round(h["exposure"]),
            "expected_overrun": round(s["mean"], 4), "overrun_p10": round(s["p10"], 4),
            "overrun_p90": round(s["p90"], 4),
            "overrun_rate": round(s["rate"], 4), "overrun_rate_lo": round(s["rate_lo"], 4),
            "overrun_rate_hi": round(s["rate_hi"], 4), "history_n": s["n"], "pooled_history": h["pooled_history"],
            "eac": q, "forecast_loss": q["p50"] - round(h["budget"]),
            "p_loss": round(float((sims > h["budget"]).mean()), 4)}


def _loss_word(x: float) -> str:
    return "loss" if x > 0 else "saving"


def _head_table(heads: list[dict], totals: dict) -> dict:
    rows = [[h["head"], fmt.inr(h["budget"]), fmt.inr(h["committed"]), fmt.inr(h["billed"]),
             "n/a" if h["physical_pct"] is None else fmt.pct(h["physical_pct"]), fmt.inr(h["eac"]["p50"]),
             f"{fmt.inr(h['eac']['p10'])} – {fmt.inr(h['eac']['p90'])}", fmt.inr(h["forecast_loss"]),
             fmt.pct(h["expected_overrun"]), fmt.pct(h["overrun_rate"])] for h in heads]
    rows.append(["Total", fmt.inr(totals["budget"]), fmt.inr(totals["committed"]), fmt.inr(totals["billed"]), "",
                 fmt.inr(totals["eac"]["p50"]), f"{fmt.inr(totals['eac']['p10'])} – {fmt.inr(totals['eac']['p90'])}",
                 fmt.inr(totals["forecast_loss"]), "", ""])
    return fmt.table("Cost outlook by head", ["Head", "Budget", "Committed", "Billed", "Physical %", "EAC P50",
                                              "EAC P10 – P90", "Forecast loss", "Mean past overrun",
                                              "Share of projects > 5% over"], rows)


def _memory_table(heads: list[dict]) -> dict:
    rows = [[h["head"], h["history_n"], fmt.pct(h["expected_overrun"]), fmt.pct(h["overrun_p10"]),
             fmt.pct(h["overrun_p90"]), fmt.pct(h["overrun_rate"]),
             f"{fmt.pct(h['overrun_rate_lo'])} – {fmt.pct(h['overrun_rate_hi'])}"] for h in heads]
    return fmt.table("Overrun memory (completed projects)", ["Head", "Projects", "Mean overrun", "P10", "P90",
                                                             "Share > 5% over", "90% interval"], rows)


def _flag_table(flags: list[dict]) -> dict:
    names = {"commitment_over_budget": "Commitment above budget", "over_billing": "Billed ahead of progress",
             "high_overrun_history": "High overrun history"}
    return fmt.table("Early-warning flags", ["Flag", "Item", "Detail"],
                     [[names[f["type"]], f["item"], f["detail"]] for f in flags])


def _head_line(h: dict) -> str:
    return (f"{h['head']}: EAC {fmt.inr(h['eac']['p50'])} vs budget {fmt.inr(h['budget'])}, "
            f"{_loss_word(h['forecast_loss'])} {fmt.inr(abs(h['forecast_loss']))}; {fmt.inr(h['exposure'])} still "
            f"exposed to overrun; past mean overrun {fmt.pct(h['expected_overrun'])}, "
            f"posterior share of past projects > 5% over {fmt.pct(h['overrun_rate'])}.")


def _flag_line(flags: list[dict]) -> str:
    by = defaultdict(list)
    for f in flags:
        by[f["type"]].append(f["item"])
    parts = []
    if by["commitment_over_budget"]:
        parts.append("commitment above budget: " + ", ".join(by["commitment_over_budget"]))
    if by["over_billing"]:
        parts.append("billed ahead of physical progress: " + ", ".join(by["over_billing"]))
    if by["high_overrun_history"]:
        parts.append("high overrun history: " + ", ".join(by["high_overrun_history"]))
    return "Flags — " + "; ".join(parts) + "." if parts else "No early-warning flags."


def _completed_outlook(repo: Repository, project: dict) -> dict:
    """A completed project: report the recorded final cost against budget by head (no forecast needed)."""
    rows = [r for r in repo.head_outcomes() if r["project_id"] == project["id"]]
    if not rows:
        raise ValueError(f"{project['id']} is completed but has no recorded final cost by head")
    heads = [{"head": r["head"], "budget": round(r["budget"]), "final_cost": round(r["final_cost"]),
              "loss": round(r["final_cost"] - r["budget"]), "overrun": round(r["final_cost"] / r["budget"] - 1, 4)}
             for r in rows]
    budget, final = sum(h["budget"] for h in heads), sum(h["final_cost"] for h in heads)
    loss, top = final - budget, sorted(heads, key=lambda h: -h["loss"])[:3]
    headline = (f"{project['id']} is completed: final cost {fmt.inr(final)} vs budget {fmt.inr(budget)}, "
                f"{_loss_word(loss)} {fmt.inr(abs(loss))} ({fmt.pct(loss / budget)}). Largest overruns: "
                + ", ".join(f"{h['head']} {fmt.inr(h['loss'])}" for h in top) + ".")
    table = fmt.table("Final cost by head", ["Head", "Budget", "Final cost", "Loss", "Overrun"],
                      [[h["head"], fmt.inr(h["budget"]), fmt.inr(h["final_cost"]), fmt.inr(h["loss"]),
                        fmt.pct(h["overrun"])] for h in heads])
    return {"tool": "loss_outlook", "project_id": project["id"], "headline": headline,
            "summary": [f"{h['head']}: final {fmt.inr(h['final_cost'])} vs budget {fmt.inr(h['budget'])} "
                        f"({fmt.pct(h['overrun'])})." for h in top],
            "tables": [table],
            "data": {"status": "completed", "budget": budget, "final_cost": final, "loss": loss,
                     "overrun": round(loss / budget, 4), "heads": heads},
            "evidence": [f"Recorded final cost vs budget by head for {project['id']} (pi_head_outcomes)."],
            "caveats": ["Recorded outcomes only; no forecast is made for a completed project."]}


def forecast_loss_draws(repo: Repository, project_id: str) -> tuple[np.ndarray, float] | None:
    """The forecast loss draws (EAC − budget; DRAWS draws, seed SEED: the same simulation as loss_outlook) and the
    budget, for a live project. None for a completed project or one with nothing to forecast from. Used to combine
    the loss with a scenario's cost impact draw by draw (run_scenario), never by adding percentiles."""
    project = repo.project(project_id)
    if project["status"] == "completed":
        return None
    lines, _ = positions(repo, project_id)
    if not lines:
        return None
    raw = _heads(lines, _head_physical(repo, project_id), overrun_memory(repo))
    budget = round(sum(h["budget"] for h in raw))
    return simulate_eac(raw).sum(axis=1) - budget, float(budget)


def loss_outlook(repo: Repository, settings: Settings, project_id: str) -> dict:
    """Tool handler: EAC P10/P50/P90 and forecast loss by head, the heads driving the loss, and early-warning flags."""
    project = repo.project(project_id)                     # KeyError for an unknown project
    if project["status"] == "completed":
        return _completed_outlook(repo, project)
    memory = overrun_memory(repo)
    lines, checks = positions(repo, project_id)
    if not lines:
        raise ValueError(f"{project_id} has no budget lines, work orders or bills to forecast from")
    raw = _heads(lines, _head_physical(repo, project_id), memory)
    sims = simulate_eac(raw)
    heads = [_head_record(h, sims[:, j]) for j, h in enumerate(raw)]
    total = sims.sum(axis=1)
    budget = round(sum(h["budget"] for h in raw))
    totals = {"budget": budget, "committed": round(sum(h["committed"] for h in raw)),
              "billed": round(sum(h["billed"] for h in raw)), "eac": _quantiles(total)}
    totals["forecast_loss"] = totals["eac"]["p50"] - budget
    totals["p_loss"] = round(float((total > budget).mean()), 4)
    flags = _commitment_flags(lines) + _overbilling_flags(checks) + _history_flags(raw)
    top = sorted(heads, key=lambda h: -h["forecast_loss"])[:3]
    loss = totals["forecast_loss"]

    headline = (f"{project_id}: forecast final cost {fmt.inr(totals['eac']['p50'])} vs budget {fmt.inr(budget)}, a "
                f"{_loss_word(loss)} of {fmt.inr(abs(loss))} at P50 (EAC P10–P90 {fmt.inr(totals['eac']['p10'])} – "
                f"{fmt.inr(totals['eac']['p90'])}); P(loss) {fmt.pct(totals['p_loss'])}. Top heads by forecast loss: "
                + ", ".join(f"{h['head']} {fmt.inr(h['forecast_loss'])}" for h in top) + ".")
    summary = [f"Committed {fmt.inr(totals['committed'])} ({fmt.pct(totals['committed'] / budget)} of budget); "
               f"billed {fmt.inr(totals['billed'])} ({fmt.pct(totals['billed'] / budget)} of budget)."]
    summary += [_head_line(h) for h in top]
    summary.append(_flag_line(flags))
    unchecked = [h["head"] for h in heads if h["physical_pct"] is None]
    caveats = ["Past overrun is applied to all remaining and unawarded value. It does not know about price moves "
               "after the data date; use run_scenario for material shocks.",
               "Over-billing is treated as a cash advance, not progress: the excess stays exposed to overrun until "
               "the work is done.",
               f"Commitments within {fmt.pct(COMMIT_TOL, 0)} of their budget line are not flagged.",
               "On physically complete lines, budget left unawarded is treated as a saving, not as cost to come."]
    if unchecked:
        caveats.append(f"{', '.join(unchecked)} have no schedule tasks, so their billing is not checked against "
                       "physical progress.")
    return {
        "tool": "loss_outlook", "project_id": project_id, "headline": headline, "summary": summary,
        "tables": [_head_table(heads, totals), _flag_table(flags), _memory_table(heads)],
        "data": {"status": project["status"], "data_date": project["data_date"], **totals, "heads": heads,
                 "top_heads": [h["head"] for h in top], "flags": flags,
                 "method": {"draws": DRAWS, "seed": SEED, "rho": RHO, "overrun_event": OVERRUN_EVENT,
                            "overbill_tol": OVERBILL_TOL, "commit_tol": COMMIT_TOL, "high_rate": HIGH_RATE}},
        "evidence": [f"Position for {project_id} at {project['data_date']}: {len(lines)} budget/commitment lines, "
                     f"{len(checks)} work orders, RA bills; physical % from the schedule, weighted by duration.",
                     f"Overrun memory: final cost / budget − 1 by head over {len(memory['projects'])} completed "
                     "projects (pi_engine.memory Moments: mean, Student-t predictive P10/P90; Counts: Beta(1,1) "
                     "share of projects more than 5% over).",
                     "EAC = billed + remaining committed + unawarded + (remaining committed + over-billed + "
                     "unawarded) × overrun.",
                     f"Monte Carlo: {DRAWS:,} draws, seed {SEED}, shared project shock between heads (ρ = {RHO})."],
        "caveats": caveats,
    }
