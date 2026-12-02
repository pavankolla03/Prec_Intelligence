"""The cross-checker: deterministic checks of every finding against the 45-tower data and the tool outputs.

  - A finding that names a measurable variable is tested with the factor engine (factor_effect on its target): the
    claimed direction (or, without one, the research direction) against the data's 95% interval gives
    supported / contradicted / inconclusive. A finding with nothing measurable stays "untested".
  - Numbers: a finding whose numbers no tool output supports is marked grounded=False (pi_mvp.grounding).
  - Conflicts: two findings on the same target and variable or factor with opposite directions are flagged.
"""
from __future__ import annotations

from pi_mvp import grounding
from pi_mvp.factors import effects as E
from pi_mvp.factors.datamap import DATA_MAP
from pi_mvp.swarm.blackboard import Blackboard


def _check_one(repo, f: dict) -> tuple[str, dict | None]:
    target = f.get("target")
    for v in f.get("variables") or []:
        if v not in DATA_MAP or not target or not E.models_for(target, v):
            continue
        e = E.factor_effect(repo, target, v)
        lo, hi = e["ci95"]
        claimed = {"+": 1, "-": -1}.get(f.get("direction") or "", e["research"]["sign"])
        if lo <= 0 <= hi or not claimed:
            verdict = "inconclusive"
        else:
            verdict = "supported" if (lo > 0) == (claimed > 0) else "contradicted"
        return verdict, {"variable": v, "target": target, "coef": e["coef"], "ci95": e["ci95"], "n": e["n"],
                         "effect_text": e["effect_text"], "verdict": verdict}
    return "untested", None


def cross_check(board: Blackboard, repo) -> list[dict]:
    """Check every finding on the board; update it in place and post one check event each. Returns the checks."""
    outputs = board.outputs()
    findings = board.findings()
    checks = []
    for f in findings:
        verdict, detail = _check_one(repo, f)
        text = f["claim"] + " " + " ".join(f.get("numbers") or [])
        g = grounding.check(text, outputs)
        board.update_finding(f["id"], check=verdict, grounded=g["grounded"], ungrounded=g["ungrounded"])
        check = {"finding": f["id"], "agent": f["agent"], "check": verdict, "detail": detail,
                 "grounded": g["grounded"], "ungrounded": g["ungrounded"]}
        checks.append(check)
        board.post_event("cross-checker", "check", check)
    for i, a in enumerate(findings):
        for b in findings[i + 1:]:
            same = a["kind"] == b["kind"] == "effect" and a["target"] and a["target"] == b["target"] and (
                set(a["variables"]) & set(b["variables"]) or set(a["factor_ids"]) & set(b["factor_ids"]))
            if same and a["direction"] and b["direction"] and a["direction"] != b["direction"]:
                board.update_finding(a["id"], conflicts_with=[*a["conflicts_with"], b["id"]])
                board.update_finding(b["id"], conflicts_with=[*b["conflicts_with"], a["id"]])
                checks.append({"finding": a["id"], "conflict": b["id"], "check": "conflict"})
                board.post_event("cross-checker", "check", {"finding": a["id"], "conflict": b["id"]})
    return checks
