"""The synthesiser: ONE answer from the whole blackboard, in the house structure (What will happen / Why / What the
research adds / Has it happened before / What to do now / How sure we are), plus a factor table and top actions.

Offline the answer is composed from the findings, which quote tool text, so it is grounded by construction. In LLM
mode the main model writes it from the board; pi_mvp.grounding checks it against every tool output of the run, with
one repair round; an answer that still fails is replaced by the offline composition (and the result says so).
"""
from __future__ import annotations

import json

from pi_mvp import agent as single
from pi_mvp import grounding
from pi_mvp.factors import effects as E
from pi_mvp.factors.datamap import DATA_MAP
from pi_mvp.knowledge import catalogue
from pi_mvp.llm import LLMError

CONTROLLABLE = {"avg_discount_pct", "marketing_spend_lakh", "design_changes", "wastage_pct", "vendor_rating",
                "procurement_delay_days", "labour_shortfall_pct", "formwork_aluminium", "approval_wait_days",
                "escalation_clause", "launch_price_vs_market_pct", "contract_type_labour_only_free_issue",
                "amenities_score"}
BADGE = {"supported": "✓ supported by our data", "contradicted": "✗ contradicted by our data",
         "inconclusive": "? inconclusive in our data", "untested": "research only (not in our data)"}
SYNTH_PROMPT = """You are the lead analyst. Write ONE answer to the question from the swarm's blackboard below. \
Use the headings: What will happen / Why / What the research adds / Has it happened before / What to do now / How \
sure we are (omit a heading that does not apply). Use only numbers that appear in the findings or tool headlines, \
exactly as printed; never compute new figures. Name where research and our data disagree. Plain words, short.
Question: {question}
Findings (with cross-check results): {findings}
Tool headlines: {headlines}"""


def factor_table(repo, findings: list[dict]) -> list[dict]:
    rows, seen = [], set()
    for f in findings:
        keys = [("v", v) for v in f["variables"] if v in DATA_MAP] or [("f", fid) for fid in f["factor_ids"]]
        for kind, key in keys[:2]:
            if (key, f["target"]) in seen or not f["target"]:
                continue
            seen.add((key, f["target"]))
            row = {"key": key, "target": f["target"], "finding": f["id"], "agent": f["agent"], "check": f["check"]}
            if kind == "v" and E.models_for(f["target"], key):
                e = E.factor_effect(repo, f["target"], key)
                row.update(factor=f"{e['label']} ({e['factor_id']})", research=(
                    f"{e['research']['direction'] or '±'} {e['research']['strength'] or ''}").strip(),
                    data=e["effect_text"], agreement=e["agreement"], contribution=e["std_effect"],
                    ci95=e["ci95"], domain=_domain(e["factor_id"]))
            else:
                try:
                    c = catalogue.factor(key)
                except KeyError:
                    continue
                a = c["affects"].get(f["target"]) or {}
                sign = {"+": 1, "-": -1}.get(a.get("direction"), 0)
                row.update(factor=f"{c['name']} ({c['id']})", research=f"{a.get('direction', '±')} "
                           f"{a.get('strength', '')}".strip(), data="not measured", agreement="research only",
                           contribution=sign * E.PRIOR_MEAN.get(a.get("strength") or "low", 0.05), ci95=None,
                           domain=c["domain"])
            rows.append(row)
    return sorted(rows, key=lambda r: -abs(r.get("contribution") or 0))


def _domain(fid: str) -> str | None:
    try:
        return catalogue.factor(fid)["domain"]
    except KeyError:
        return None


def actions(repo, findings: list[dict]) -> list[str]:
    out, done = [], set()
    for f in findings:
        for v in f["variables"]:
            if v in CONTROLLABLE and v not in done and f["check"] == "supported" and f["target"] \
                    and E.models_for(f["target"], v):
                done.add(v)
                e = E.factor_effect(repo, f["target"], v)
                out.append(f"Manage {e['label'].lower()}: {e['effect_text']} ({f['id']}).")
    for f in findings:
        if f["kind"] == "research" and f["target"] and len(out) < 5 and f["factor_ids"]:
            out.append(f"Start recording {catalogue.factor(f['factor_ids'][0])['name'].lower()} so our data can test "
                       f"it ({f['id']}).")
    return list(dict.fromkeys(out))[:5]


def compose(question: str, findings: list[dict], repo) -> str:
    similar = [f for f in findings if f["claim"].startswith("Similar tower")]
    role = [f for f in findings if f["kind"] == "outlook" and f not in similar]
    data = [f for f in findings if f["kind"] == "effect"]
    research = [f for f in findings if f["kind"] in ("research", "link")]
    parts = [f"**Question:** {question}", ""]
    lead = role[:4] or data[:1]
    if lead:
        parts += ["### What will happen"] + [f"- {f['claim']} ({f['agent']}, {f['id']})" for f in lead] + [""]
    if data:
        order = sorted(data, key=lambda f: ["supported", "inconclusive", "untested", "contradicted"].index(f["check"]))
        parts += ["### Why (our 45-tower data)"] + [f"- {f['claim']} [{BADGE[f['check']]}] ({f['agent']}, {f['id']})"
                                                    for f in order[:8]] + [""]
    if research:
        parts += ["### What the research adds"] + [f"- {f['claim']} ({f['agent']}, {f['id']})" for f in research[:6]]
        parts += [""]
    if similar:
        parts += ["### Has it happened before"] + [f"- {f['claim']}" for f in similar[:3]] + [""]
    acts = actions(repo, findings)
    if acts:
        parts += ["### What to do now"] + [f"- {a}" for a in acts] + [""]
    counts = {k: sum(f["check"] == k for f in findings) for k in BADGE}
    contra = [f["id"] for f in findings if f["check"] == "contradicted"]
    conflicts = [f["id"] for f in findings if f.get("conflicts_with")]
    sure = (f"{counts['supported']} findings supported by our data, {counts['contradicted']} contradicted, "
            f"{counts['inconclusive']} inconclusive, {counts['untested']} research only. The data are the synthetic "
            "demo portfolio; project-level effects rest on few projects.")
    if contra:
        sure += f" Where data and research disagree ({', '.join(contra)}), trust neither blindly: check on site."
    if conflicts:
        sure += f" Agents disagree on {', '.join(conflicts)}."
    parts += ["### How sure we are", sure]
    return "\n".join(parts)


def synthesize(question: str, board, repo, llm=None, budget=None) -> dict:
    findings = board.findings()
    outputs = board.outputs()
    offline = compose(question, findings, repo)
    result = {"answer_md": offline, "mode_note": None, "repaired": False}
    if llm is not None:
        try:
            view = [{k: f[k] for k in ("id", "agent", "claim", "target", "direction", "evidence", "check")}
                    for f in findings]
            heads = [o.get("headline") for o in outputs if o.get("headline")][:20]
            messages = [{"role": "system", "content": SYNTH_PROMPT.format(question=question, findings=json.dumps(view),
                                                                          headlines=json.dumps(heads))},
                        {"role": "user", "content": question}]
            if budget:
                budget.take()
            text = (llm.chat(messages).content or "").strip()
            verdict = grounding.check(text, outputs)
            if text and not verdict["grounded"]:
                messages += [{"role": "assistant", "content": text},
                             {"role": "user", "content": single.repair_prompt(verdict)}]
                if budget:
                    budget.take()
                text = (llm.chat(messages).content or "").strip()
                verdict = grounding.check(text, outputs)
                result["repaired"] = True
            if text and verdict["grounded"]:
                result["answer_md"] = text
            else:
                result["mode_note"] = ("the model's synthesis was not fully grounded after one repair; the answer "
                                       "was composed from the findings instead")
        except (LLMError, OSError, ValueError, RuntimeError) as e:
            result["mode_note"] = f"synthesis by the model failed ({type(e).__name__}); composed from the findings"
    verdict = grounding.check(result["answer_md"], outputs)
    return {**result, "grounded": verdict["grounded"], "ungrounded": verdict["ungrounded"],
            "factor_table": factor_table(repo, findings), "actions": actions(repo, findings)}
