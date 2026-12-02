"""The swarm orchestrator: plan -> round 1 (domain agents in parallel) -> round 2 (agents read the board and build on
each other) -> cross-check against the data -> one synthesised answer. Every step is an event on the blackboard,
so a UI can watch the run live.

run_swarm(question, repo, settings, llm=None, ...) runs offline (deterministic agents) when llm is None, and with
the model otherwise; any agent whose model calls fail or hit the run budget continues offline and says so.
"""
from __future__ import annotations

import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor

from pi_mvp.factors import effects as E
from pi_mvp.factors import towers as TW
from pi_mvp.knowledge import catalogue
from pi_mvp.swarm import critic, synthesizer
from pi_mvp.swarm.agents import Budget, DomainAgent
from pi_mvp.swarm.blackboard import Blackboard

DOMAIN_KEYS = ("macro_finance", "materials_cost", "labour_execution", "approvals_regulatory", "location_market",
               "product_design", "pricing_sales", "finance_contracts", "vendor_quality", "shocks_esg")
TARGET_WORDS = {
    "sales_velocity": r"sell|sales|sold|booking|absorption|bhk|buyer|demand|velocity|slow",
    "price_realisation": r"realis|discount|achieved price|price realization",
    "cost": r"cost|budget|overrun|steel|cement|sand|oil|brent|crude|material|war|escalat|loss",
    "schedule": r"delay|handover|on time|schedule|slip|late|possession|complet|deliver",
    "cash": r"cash|fund|receipt|collection|liquidity",
}
TARGET_DOMAINS = {
    "sales_velocity": ["pricing_sales", "location_market", "product_design", "macro_finance"],
    "price_realisation": ["pricing_sales", "location_market"],
    "cost": ["materials_cost", "finance_contracts", "vendor_quality", "labour_execution"],
    "schedule": ["labour_execution", "approvals_regulatory", "vendor_quality"],
    "cash": ["finance_contracts", "pricing_sales"],
}
KEYWORD_DOMAINS = [
    (r"oil|brent|crude|war|iran|conflict", ["macro_finance", "shocks_esg", "materials_cost"]),
    (r"rate|repo|home[- ]?loan|emi|interest", ["macro_finance"]),
    (r"vastu|facing|layout|2bhk|3bhk|balcon|design", ["product_design"]),
    (r"hydraa|rera|approval|permission|regulat", ["approvals_regulatory"]),
    (r"monsoon|flood|rain|heat", ["shocks_esg", "labour_execution"]),
    (r"vendor|contractor|quality|rework", ["vendor_quality"]),
    (r"steel|cement|sand|material", ["materials_cost"]),
]
_CHANGE = re.compile(r"(home[- ]?loan|interest|repo|emi|steel|tmt|rebar|cement|sand|oil|brent|crude|wage|labour|"
                     r"discount|marketing)[^.\d%]{0,40}?([+-]?\d+(?:\.\d+)?)\s*(%|pp|bps|basis|percentage)", re.I)
_CHANGE_KEY = {"home-loan": "home_loan_rate", "homeloan": "home_loan_rate", "home loan": "home_loan_rate",
               "interest": "home_loan_rate", "repo": "home_loan_rate", "emi": "home_loan_rate",
               "steel": "steel_pct", "tmt": "steel_pct", "rebar": "steel_pct", "cement": "cement_pct",
               "sand": "sand_price_pct", "oil": "brent_pct", "brent": "brent_pct", "crude": "brent_pct",
               "wage": "labour_wage_pct", "labour": "labour_wage_pct", "discount": "avg_discount_pct",
               "marketing": "marketing_spend_pct"}
_DOWN = re.compile(r"\b(fall|falls|cut|cuts|drop|drops|decrease|lower|down|ease|eases)\b", re.I)
WAR_DEFAULTS = {"brent_pct": 30.0, "steel_pct": 15.0}


def _setting(settings, name: str, env: str, default: int) -> int:
    value = getattr(settings, name, None) or os.environ.get(env)
    try:
        return int(value) if value else default
    except ValueError:
        return default


def parse_changes(question: str) -> dict[str, float]:
    """What-if changes named in the question, in natural units (rates in percentage points)."""
    out: dict[str, float] = {}
    for m in _CHANGE.finditer(question):
        key = _CHANGE_KEY[m.group(1).lower().replace("-", " ") if m.group(1).lower().startswith("home") else
                          m.group(1).lower()]
        value = float(m.group(2))
        if m.group(3).lower() in ("bps", "basis"):
            value /= 100
        window = question[max(0, m.start() - 15):m.end() + 15]
        if _DOWN.search(window) and value > 0:
            value = -value
        out.setdefault(key, value)
    if re.search(r"\b(war|conflict)\b", question, re.I):
        for k, v in WAR_DEFAULTS.items():
            out.setdefault(k, v)
    return out


def offline_plan(question: str, repo, max_agents: int = 6) -> dict:
    q = question.lower()
    targets = [t for t, rx in TARGET_WORDS.items() if re.search(rx, q)] or ["sales_velocity", "cost"]
    changes = parse_changes(question)
    if changes and "cash" not in targets:
        targets.append("cash")
    domains: list[str] = []
    for rx, ds in KEYWORD_DOMAINS:
        if re.search(rx, q):
            domains += ds
    for t in targets:
        domains += TARGET_DOMAINS[t]
    pm = re.search(r"\bP(\d{1,2})\b", question, re.I)
    live = (repo.live_project_ids() or ["P15"])[0]
    project_id = f"P{int(pm.group(1)):02d}" if pm else live
    tm = re.search(r"\bT(\d)\b", question, re.I)
    tower = f"T{tm.group(1)}" if tm else None
    if tower:
        domains = ["location_market", "pricing_sales"] + domains
    domains = list(dict.fromkeys(domains))
    for d in DOMAIN_KEYS:                                         # at least three domains
        if len(domains) >= 3:
            break
        if d not in domains:
            domains.append(d)
    if changes and not {"macro_finance", "materials_cost"} & set(domains[:max_agents]):
        domains.insert(0, "macro_finance")
    domains = domains[:max(1, max_agents)]
    owner = next((d for d in ("macro_finance", "materials_cost") if d in domains), domains[0])
    tower_owner = next((d for d in ("location_market", "pricing_sales", "product_design") if d in domains), domains[0])
    shock = None
    if re.search(r"oil|brent|crude|war|iran", q):
        shock = {"brent_change_pct": changes.get("brent_pct", 0.0), "steel_inputs_change_pct": changes.get("steel_pct", 0.0)}
    words = " ".join(w for w in re.findall(r"[a-z0-9]+", q) if len(w) > 3)
    return {"question": question, "project_id": project_id, "tower": tower, "targets": targets[:3],
            "domains": domains, "changes": changes, "whatif_owner": owner, "tower_owner": tower_owner,
            "shock": shock, "keywords": words, "planner": "rules",
            "reason": f"keywords point to {', '.join(targets[:3])}; domains chosen for those targets"}


def llm_plan(question: str, repo, llm, budget: Budget, max_agents: int) -> dict:
    """The offline plan, with domains and targets chosen by the model when it answers valid JSON."""
    import json
    plan = offline_plan(question, repo, max_agents)
    prompt = ("Pick the specialist domains and the targets for this question about a residential construction "
              f"portfolio. Domains: {', '.join(DOMAIN_KEYS)}. Targets: {', '.join(E.TARGETS)}. Answer JSON only: "
              '{"domains": [...], "targets": [...], "reason": "..."} with at most ' + str(max_agents) + " domains.")
    try:
        budget.take()
        resp = llm.chat([{"role": "system", "content": prompt}, {"role": "user", "content": question}], json_mode=True)
        data = json.loads(re.sub(r"^```(?:json)?|```$", "", (resp.content or "").strip()).strip())
        domains = [d for d in data.get("domains", []) if d in DOMAIN_KEYS][:max_agents]
        targets = [t for t in data.get("targets", []) if t in E.TARGETS][:3]
        if len(domains) >= 2 and targets:
            keep = [d for d in (plan["whatif_owner"] if plan["changes"] else None,
                                plan["tower_owner"] if plan["tower"] else None) if d and d not in domains]
            plan.update(domains=(keep + domains)[:max_agents], targets=targets, planner="model",
                        reason=str(data.get("reason") or "")[:300])
            if plan["changes"] and "cash" not in plan["targets"]:
                plan["targets"].append("cash")
    except Exception as e:  # noqa: BLE001 - any planner failure falls back to the rules plan
        plan["reason"] += f" (model planner unavailable: {type(e).__name__})"
    return plan


def run_swarm(question: str, repo, settings, llm=None, max_agents: int = 6, rounds: int = 2, on_event=None,
              board: Blackboard | None = None) -> dict:
    t0 = time.time()
    question = " ".join(str(question or "").split())[:1000]
    if not question:
        raise ValueError("ask a question")
    max_agents = max(1, min(int(max_agents), len(DOMAIN_KEYS)))
    rounds = max(1, min(int(rounds), 2))
    board = board or Blackboard(question)
    listener = None
    if on_event:
        listener = threading.Thread(target=lambda: [on_event(e) for e in board.stream()], daemon=True)
        listener.start()
    budget = Budget(_setting(settings, "swarm_max_llm_calls", "PI_SWARM_MAX_LLM_CALLS", 40),
                    _setting(settings, "swarm_max_tokens", "PI_SWARM_MAX_TOKENS", 200_000))
    try:
        E.fits(repo)                                   # warm the shared caches before the agents run in parallel
        TW.tower_table(repo)
        plan = llm_plan(question, repo, llm, budget, max_agents) if llm is not None else offline_plan(
            question, repo, max_agents)
        board.post_event("orchestrator", "plan", {k: plan[k] for k in ("domains", "targets", "project_id", "tower",
                                                                         "changes", "reason", "planner")})
        agents = [DomainAgent(d, board, repo, settings, plan, llm, budget) for d in plan["domains"]]
        for r in range(1, rounds + 1):
            with ThreadPoolExecutor(max_workers=len(agents)) as pool:
                list(pool.map(lambda a, r=r: _safe_run(a, r), agents))
        checks = critic.cross_check(board, repo)
        synth = synthesizer.synthesize(question, board, repo, llm, budget)
        findings = board.findings()
        result = {"run_id": board.run_id, "question": question, "plan": {k: v for k, v in plan.items()
                                                                          if k != "keywords"},
                  "findings": findings, "checks": checks, "answer_md": synth["answer_md"],
                  "factor_table": synth["factor_table"], "actions": synth["actions"], "grounded": synth["grounded"],
                  "ungrounded": synth["ungrounded"], "mode": "llm" if llm is not None else "offline",
                  "model": getattr(llm, "model", None), "degraded": {a.domain: a.degraded for a in agents if a.degraded},
                  "synthesis_note": synth["mode_note"], "usage": {"llm_calls": budget.calls, "tokens": budget.tokens},
                  "domains": [{"key": a.domain, "name": a.name} for a in agents],
                  "events_count": len(board.events()), "elapsed_s": round(time.time() - t0, 2)}
        board.result = result
        board.post_event("synthesizer", "answer", {"answer_md": result["answer_md"], "grounded": result["grounded"],
                                                   "factor_table": result["factor_table"]})
        return result
    except Exception as e:
        board.post_event("orchestrator", "error", {"error": f"{type(e).__name__}"})
        raise
    finally:
        board.post_event("orchestrator", "done", {"run_id": board.run_id})
        if listener:
            listener.join(timeout=5)


def _safe_run(agent: DomainAgent, round_no: int) -> None:
    try:
        agent.run(round_no)
    except Exception as e:  # noqa: BLE001 - one agent's failure must not stop the swarm
        agent.board.post_event(agent.domain, "error", {"error": f"{type(e).__name__}: {str(e)[:200]}"})
    agent.board.post_event(agent.domain, "thinking", {"round": round_no, "status": "done"})


__all__ = ["run_swarm", "offline_plan", "parse_changes", "catalogue"]
