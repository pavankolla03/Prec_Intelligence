"""Portfolio: every project with its status, budget and dates, plus a one-line health summary.

Method in plain words: completed projects show their recorded final cost against budget (from the head outcomes).
Live projects show the forecast loss at P50 with P(loss > 0) from `loss_outlook`, and the probability of handing over
on time from `delivery_outlook`, run with its default number of simulations so the list and the delivery outlook show
the same figures; the delivery result is cached per process, so the list stays cheap to call.
"""
from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING

from pi_mvp import fmt
from pi_mvp.services.delivery import delivery_outlook
from pi_mvp.services.loss import loss_outlook

if TYPE_CHECKING:
    from pi_mvp.config import Settings
    from pi_mvp.data.repository import Repository

HEALTH_RUNS = 2000            # = delivery_outlook's default: same numbers as the delivery tab, and a shared cache


def _final_costs(repo: Repository) -> dict[str, tuple[float, float]]:
    """Recorded (budget, final cost) per completed project, summed over heads."""
    out: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0])
    for r in repo.head_outcomes():
        out[r["project_id"]][0] += r["budget"]
        out[r["project_id"]][1] += r["final_cost"]
    return {k: (v[0], v[1]) for k, v in out.items()}


def _completed_health(project: dict, outcome: tuple[float, float] | None) -> dict:
    if not outcome or not outcome[0]:
        return {"text": f"Completed {project['end_date']}; no final cost recorded."}
    budget, final = outcome
    overrun = final / budget - 1
    return {"final_cost": round(final), "overrun": round(overrun, 4),
            "text": f"Completed {project['end_date']}; final cost {fmt.inr(final)}, {fmt.pct(abs(overrun))} "
                    f"{'over' if overrun > 0 else 'under'} budget."}


def _live_health(repo: Repository, settings: Settings, project: dict) -> dict:
    pid = project["id"]
    health: dict = {}
    parts = []
    try:
        loss = loss_outlook(repo, settings, pid)["data"]
        word = "loss" if loss["forecast_loss"] > 0 else "saving"
        health |= {"forecast_loss": loss["forecast_loss"], "p_loss": loss["p_loss"]}
        parts.append(f"forecast {word} {fmt.inr(abs(loss['forecast_loss']))} at P50 "
                     f"(P(loss) {fmt.pct(loss['p_loss'])})")
    except ValueError as e:
        parts.append(f"cost outlook unavailable ({e})")
    try:
        dl = delivery_outlook(repo, settings, pid, runs=HEALTH_RUNS)["data"]
        health |= {"p_on_time": dl["p_on_time"], "p50_finish": dl["p50_finish"]}
        parts.append(f"P(on time by {dl['target_handover']}) {fmt.pct(dl['p_on_time'])}, P50 finish {dl['p50_finish']}")
    except ValueError as e:
        parts.append(f"delivery outlook unavailable ({e})")
    health["text"] = "; ".join(parts) + "."
    return health


def list_projects(repo: Repository, settings: Settings) -> dict:
    """Tool handler: all projects with status, budget, dates and a one-line health summary for live projects."""
    finals = _final_costs(repo)
    items = []
    for p in repo.projects():
        live = p["status"] == "live"
        health = _live_health(repo, settings, p) if live else _completed_health(p, finals.get(p["id"]))
        items.append({"id": p["id"], "name": p["name"], "status": p["status"], "budget": round(p["budget"] or 0),
                      "start_date": p["start_date"], "end_date": p["end_date"], "data_date": p["data_date"],
                      "target_handover": p["target_handover"], "health": health})
    live = [i for i in items if i["status"] == "live"]
    done = len(items) - len(live)
    headline = (f"{len(items)} projects: {done} completed, {len(live)} live"
                + (f" ({', '.join(i['id'] for i in live)})." if live else "."))
    headline += "".join(f" {i['id']}: {i['health']['text']}" for i in live)
    rows = [[i["id"], i["name"], i["status"], fmt.inr(i["budget"]), i["start_date"] or "—",
             i["end_date"] or f"target {i['target_handover'] or '—'}", i["health"]["text"]] for i in items]
    return {
        "tool": "list_projects", "project_id": None, "headline": headline,
        "summary": [f"{i['id']} ({i['status']}, budget {fmt.inr(i['budget'])}): {i['health']['text']}" for i in live]
                   + [f"{done} completed projects form the history the engines learn from."],
        "tables": [fmt.table("Projects", ["ID", "Name", "Status", "Budget", "Start", "End / target", "Health"], rows)],
        "data": {"projects": items, "counts": {"total": len(items), "live": len(live), "completed": done},
                 "health_runs": HEALTH_RUNS},
        "evidence": ["Projects, budgets and dates from the projects table; completed projects' final cost from the "
                     "recorded head outcomes.",
                     f"Live health from loss_outlook and delivery_outlook ({HEALTH_RUNS} schedule simulations)."],
        "caveats": ["Health is a one-line summary; ask loss_outlook and delivery_outlook for the drivers, ranges "
                    "and levers behind it."],
    }
