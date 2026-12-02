"""Tool handlers for the factor engine, in the standard tool output shape (mvp/SPEC.md):
{"tool", "project_id", "headline", "summary", "tables", "data", "evidence", "caveats"}.
Money is raw rupees in `data` and formatted (fmt.inr) in text; fractions are formatted with fmt.pct."""
from __future__ import annotations

from pi_mvp import fmt
from pi_mvp.factors import effects as E
from pi_mvp.factors import towers as TW
from pi_mvp.factors import whatif as W
from pi_mvp.factors.datamap import CATALOGUE_LINKS, DATA_MAP, PRICE_INPUTS
from pi_mvp.knowledge import catalogue

SYNTHETIC = "Our data = the synthetic 15-project, 45-tower demo database (planted effects; not client data)."
SMALL_N = ("15 projects and 45 towers is a small sample: project and tower effects have wide intervals; monthly "
           "and flat-level effects are better identified.")


def _out(tool: str, headline: str, summary: list[str], tables: list[dict], data: dict, evidence: list[str],
         caveats: list[str], project_id: str | None = None) -> dict:
    return {"tool": tool, "project_id": project_id, "headline": headline, "summary": summary, "tables": tables,
            "data": data, "evidence": evidence, "caveats": caveats}


def _num(x: float) -> str:
    return f"{x:+.4f}" if abs(x) < 0.01 else f"{x:+.3f}"


def _effect_line(e: dict) -> str:
    lo, hi = e["ci95"]
    return (f"{e['label']}: {e['effect_text']} (coef {_num(e['coef'])}, 95% CI {_num(lo)} to {_num(hi)}, "
            f"n {e['n']}); research {e['research']['direction'] or 'no claim'} -> {e['agreement']}")


def _effects_table(rows: list[dict], title: str) -> dict:
    return fmt.table(title, ["Variable", "Factor", "Effect", "Coef", "95% CI", "Research", "Agreement"],
                     [[e["label"], e["factor_id"], e["effect_text"], _num(e["coef"]),
                       f"{_num(e['ci95'][0])} to {_num(e['ci95'][1])}",
                       f"{e['research']['direction'] or '-'} {e['research']['strength'] or ''}".strip(),
                       e["agreement"]] for e in rows])


# ------------------------------------------------------------------------------------------------ catalogue
def factor_search(repo, settings, query: str = "", target: str | None = None, domain: str | None = None,
                  k: int = 12) -> dict:
    hits = catalogue.search(query or "", target=target, domain=domain, k=k)
    for h in hits:
        h["measurable"] = h["id"] in CATALOGUE_LINKS
        h["variables"] = CATALOGUE_LINKS.get(h["id"], [])
    rows = [[h["id"], h["name"], h.get("domain", ""), h.get("priority", ""),
             "yes: " + ", ".join(h["variables"]) if h["measurable"] else "research only"] for h in hits]
    head = (f"{len(hits)} factors match '{query}'" if query else f"{len(hits)} top-priority factors") + \
           (f" for {target}" if target else "") + "; " + \
           f"{sum(h['measurable'] for h in hits)} of them measurable in our tower data."
    return _out("factor_search", head, [f"{h['id']} {h['name']}" for h in hits[:6]],
                [fmt.table("Factors", ["Id", "Name", "Domain", "Priority", "In our data"], rows)],
                {"hits": hits}, ["Factor catalogue (research swarm, cited sources per factor)."],
                ["Search is keyword and synonym based."])


def factor_detail(repo, settings, factor_id: str) -> dict:
    f = catalogue.factor(factor_id)
    estimates = []
    for v in CATALOGUE_LINKS.get(f["id"], []):
        for m, link in DATA_MAP[v]["models"].items():
            if link["factor"] == f["id"]:
                estimates.append(E.effect_in_model(repo, m, v))
    nb = catalogue.neighbours(f["id"])
    affects = [f"{t}: {a.get('direction')} ({a.get('strength')}); {a.get('typical_magnitude') or 'size not given'}"
               for t, a in f.get("affects", {}).items()]
    summary = affects + [_effect_line(e) for e in estimates]
    head = f"{f['id']} {f['name']}: " + ("measured in our data (" + ", ".join(
        f"{e['label']} {e['agreement']}" for e in estimates) + ")" if estimates else "research only (no data variable)")
    tables = [fmt.table("Research effect by target", ["Target", "Direction", "Strength", "Typical magnitude", "Lag"],
                        [[t, a.get("direction"), a.get("strength"), a.get("typical_magnitude"), a.get("lag")]
                         for t, a in f.get("affects", {}).items()])]
    if estimates:
        tables.append(_effects_table(estimates, "Our data"))
    ev = [f"{x.get('label', '')} {x.get('claim', '')} ({x.get('url', '')})".strip() for x in (f.get("evidence") or [])[:6]]
    return _out("factor_detail", head, summary, tables,
                {"factor": f, "estimates": estimates, "neighbours": nb, "measurable": bool(estimates)},
                ev or ["Factor catalogue."], (f.get("caveats") or [])[:3] + ([SYNTHETIC] if estimates else []))


# ------------------------------------------------------------------------------------------------ effects
def factor_effect(repo, settings, target: str, variable: str) -> dict:
    e = E.factor_effect(repo, target, variable)
    return _out("factor_effect", _effect_line(e), [e["method"], f"Research view: {e['research'].get('magnitude') or 'no size given'}",
                f"Blended standardised effect {e['blended']['mean']:+.3f} (SD {e['blended']['sd']:.3f})"],
                [_effects_table([e], f"Effect on {target}")], {"effect": e}, [SYNTHETIC, e["method"]], [SMALL_N])


def all_effects(repo, settings, target: str) -> dict:
    rows = E.all_effects(repo, target)
    if not rows:
        return _out("all_effects", f"No measurable variables for {target} in our data yet; the factor catalogue holds "
                    f"the research view (use factor_search with target={target}).", [], [], {"effects": []},
                    ["Factor catalogue."], ["Cash is derived from sales and cost in what_if, not modelled directly."])
    sig = [e for e in rows if e["significant"]]
    counts = {a: sum(e["agreement"] == a for e in rows) for a in ("supported", "contradicted", "inconclusive")}
    head = (f"{len(rows)} measurable variables for {target}; {len(sig)} clearly non-zero in our data. Strongest: "
            + "; ".join(f"{e['label']} ({e['effect_text']})" for e in rows[:3])
            + f". Research supported {counts['supported']}, contradicted {counts['contradicted']}, "
              f"inconclusive {counts['inconclusive']}.")
    return _out("all_effects", head, [_effect_line(e) for e in rows[:8]],
                [_effects_table(rows, f"All effects on {target} (strongest first, per 1-SD change)")],
                {"target": target, "effects": rows, "agreement_counts": counts}, [SYNTHETIC] +
                sorted({e["method"] for e in rows}), [SMALL_N, "Effects come from one joint model per data grain, so "
                                                      "each is adjusted for the others in that model."])


# ------------------------------------------------------------------------------------------------ towers
def tower_compare(repo, settings, target: str = "sales_velocity", project_id: str | None = None, k: int = 10) -> dict:
    c = TW.tower_compare(repo, target, project_id, k)
    val = (lambda x: f"{x:.2f}/month") if c["target"] == "sales_velocity" else fmt.pct
    rows = [[t["rank"], f"{t['project_id']}-{t['tower']}", val(t["value"]), fmt.pct(t["percentile"], 0)]
            for t in c["towers"]]
    top = c["towers"][0]
    head = (f"{c['definition'].capitalize()}: best {top['project_id']}-{top['tower']} {val(top['value'])}; portfolio "
            f"median {val(c['portfolio']['p50'])} (P10 {val(c['portfolio']['p10'])}, P90 {val(c['portfolio']['p90'])}) "
            f"over {c['n_towers']} towers.")
    return _out("tower_compare", head, [f"#{r[0]} {r[1]} {r[2]} (percentile {r[3]})" for r in rows],
                [fmt.table(f"Towers by {c['target']}", ["Rank", "Tower", "Value", "Percentile"], rows)], c,
                [SYNTHETIC], ["Percentile = share of towers at or below this value."], project_id)


def tower_profile(repo, settings, project_id: str, tower: str) -> dict:
    p = TW.tower_profile(repo, project_id, tower)
    a = p["attribution"]
    sv = p["outcomes"].get("sales_velocity", {})
    head = (f"{project_id}-{p['tower']} sells {sv.get('value', 0):.2f} bookings/month vs portfolio mean "
            f"{sv.get('portfolio_mean', 0):.2f} ({fmt.pct(a['gap_pct'])} vs the average tower in log terms). Factors "
            f"explain {a['explained_log']:+.2f} of the {a['gap_log']:+.2f} log gap; unexplained {a['unexplained_log']:+.2f}.")
    parts = [x for x in a["parts"] if abs(x["contribution"]) >= 0.01]
    summary = [f"{x['label']}: {x['contribution']:+.2f} (tower {x['tower_value']:.2f} vs portfolio "
               f"{x['portfolio_mean']:.2f})" for x in parts[:6]]
    if abs(a["unexplained_log"]) > 0.2:
        summary.append(f"Unexplained {a['unexplained_log']:+.2f}: a cause none of our variables captures "
                       "(site access, approach road, a local issue) - check on site.")
    summary += [f"Similar tower {s['project_id']}-{s['tower']}: {s['sales_velocity']:.2f}/month" for s in p["similar"]]
    tables = [fmt.table("Attribution of the sales-velocity gap (log-rate)", ["Factor", "Tower", "Portfolio", "Contribution"],
                        [[x["label"], f"{x['tower_value']:.2f}", f"{x['portfolio_mean']:.2f}", f"{x['contribution']:+.3f}"]
                         for x in parts] + [["Unexplained", "", "", f"{a['unexplained_log']:+.3f}"]]),
              fmt.table("Outcomes vs portfolio", ["Outcome", "Tower", "Portfolio mean", "Percentile"],
                        [[k, f"{v['value']:.3f}", f"{v['portfolio_mean']:.3f}", fmt.pct(v["percentile"], 0)]
                         for k, v in p["outcomes"].items()])]
    return _out("tower_profile", head, summary, tables, p, [SYNTHETIC, "Joint Poisson sales-panel model."],
                [SMALL_N, a["note"]], project_id)


# ------------------------------------------------------------------------------------------------ what-if
def what_if(repo, settings, changes: dict, project_id: str = "P15", horizon_months: int = 12) -> dict:
    w = W.what_if(repo, changes, project_id, horizon_months, settings=settings)
    i = w["impacts"]
    sv, b = i["sales_velocity"], i["sales_velocity"]["bookings_over_horizon"]
    head = (f"{project_id}, next {w['horizon_months']} months: bookings {fmt.pct(sv['p50'])} "
            f"({b['p50']:+.1f} flats, P10 {b['p10']:+.1f} to P90 {b['p90']:+.1f}); cost {fmt.inr(i['cost']['p50'])} "
            f"(P10 {fmt.inr(i['cost']['p10'])}, P90 {fmt.inr(i['cost']['p90'])}); schedule {i['schedule']['p50']:+.0f} days; "
            f"cash {fmt.inr(i['cash']['p50'])}.")
    rows = [["Sales velocity", fmt.pct(sv["p10"]), fmt.pct(sv["p50"]), fmt.pct(sv["p90"])],
            ["Price realisation", fmt.pct(i["price_realisation"]["p10"], 2), fmt.pct(i["price_realisation"]["p50"], 2),
             fmt.pct(i["price_realisation"]["p90"], 2)],
            ["Cost", fmt.inr(i["cost"]["p10"]), fmt.inr(i["cost"]["p50"]), fmt.inr(i["cost"]["p90"])],
            ["Schedule (days)", f"{i['schedule']['p10']:+.0f}", f"{i['schedule']['p50']:+.0f}", f"{i['schedule']['p90']:+.0f}"],
            ["Cash", fmt.inr(i["cash"]["p10"]), fmt.inr(i["cash"]["p50"]), fmt.inr(i["cash"]["p90"])]]
    contrib = [[c["change"], c["input"], c["basis"], "; ".join(
        f"{k} {fmt.inr(v) if k == 'cost_rupees' else _num(v)}" for k, v in c["impacts"].items())] for c in w["changes"]]
    return _out("what_if", head, [f"{c['change']} {c['input']:+g}: {c['basis']}" for c in w["changes"]] + w["notes"],
                [fmt.table("Impact (P10 / P50 / P90)", ["Target", "P10", "P50", "P90"], rows),
                 fmt.table("Contributions (median effect of each change)", ["Change", "Input", "Basis", "Effect"], contrib)],
                w, [SYNTHETIC, "Monte Carlo over effect uncertainty (2,000 draws).",
                    "Brent and steel through the material driver engine."],
                [f"Assumptions: cost shares {W.COST_SHARE}, {fmt.pct(W.COLLECTED_IN_HORIZON, 0)} of a new booking "
                 "collected inside the horizon.", "Research-prior changes are read as shocks in standard deviations: "
                 "direction from research, size an assumption.", SMALL_N], project_id)


INPUTS = {"variables": sorted(DATA_MAP), "price_inputs": sorted(PRICE_INPUTS)}
