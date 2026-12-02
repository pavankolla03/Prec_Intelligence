"""Sales diagnosis: why flats in a tower or typology sell fast or slow, and what would fix it.

Method in plain words:
  1. One time-to-sale model (pi_engine.sales_drivers) is fitted per process on every flat of every project. Each
     flat is "at risk" of being booked in each month it is on sale. A logistic regression on the flat's attributes
     (facing, corner, bedroom width, cross-ventilation, view, floor, typology) and its price relative to similar
     flats, with a project effect for market and timing, gives each attribute's booking-speed multiplier (×) with a
     95% interval, and its price equivalent (the price change with the same effect on speed).
  2. For a group of one project (a tower and/or a typology), the observed booking pace is compared with the rest of
     the project (same typology when one is given). The gap is split into the part the attributes explain and an
     unexplained remainder: something outside the flats (approach road, view, show flat, brokers).
  3. Recommendations come from the same model: the price cut that would restore the pace, the unsold stacks with
     the lowest model score (where a targeted revision helps first), and a design brief from the attributes whose
     effects are clear.
  4. Validation: leave-one-project-out concordance (C-index) of the attribute score on each held-out project.
Without a tower or typology, the project's tower × typology groups are ranked by booking pace and the slowest one
is diagnosed. Effects are associations from observational data, not proof of cause.
"""
from __future__ import annotations

import math
from collections import Counter, defaultdict

from pi_engine import sales_drivers as SD

from pi_mvp import fmt
from pi_mvp.config import Settings
from pi_mvp.data.repository import Repository

TYPOLOGIES = ("2BHK", "3BHK")
PRICE_STEP = 0.10                 # show the price effect per +10% relative price
BEDROOM_REF_FT = 11.0             # the repository codes bedroom width as feet above 11 ft
DESIGN_FEATURES = ("facing_E", "facing_N", "facing_W", "corner", "bedroom_width", "cross_vent", "view_park",
                   "view_road")
TOP_CONTRIBUTORS = 4
TOP_STACKS = 3
TOP_UNITS = 6

_UNITS: dict[str, list[dict]] = {}
_MODEL: dict[str, SD.HazardModel] = {}
_LOPO: dict[str, dict] = {}


def _key(repo: Repository) -> str:
    return str(repo.engine.url)


def all_units(repo: Repository) -> list[dict]:
    """Every flat of every project (read once per process; the database is read-only)."""
    key = _key(repo)
    if key not in _UNITS:
        _UNITS[key] = repo.units()
    return _UNITS[key]


def fitted_model(repo: Repository) -> SD.HazardModel:
    """The time-to-sale model on all flats, fitted once per process."""
    key = _key(repo)
    if key not in _MODEL:
        _MODEL[key] = SD.fit(all_units(repo))
    return _MODEL[key]


def price_coefficient(repo: Repository) -> float:
    """Log-hazard per unit of log relative price (negative: dearer flats sell slower)."""
    return fitted_model(repo).coef("rel_price")[0]


def _lopo(repo: Repository) -> dict:
    key = _key(repo)
    if key not in _LOPO:
        _LOPO[key] = SD.lopo(all_units(repo))
    return _LOPO[key]


def booking_pace(units: list[dict]) -> float:
    """Bookings per flat-month on sale (a booked flat counts its months up to and including the booking month)."""
    exposure = sum((u["sold_month"] + 1) if u["sold_month"] is not None else u["months_observed"] for u in units)
    return sum(1 for u in units if u["sold_month"] is not None) / exposure if exposure else 0.0


def _price_change_for_speed(multiplier: float, price_coef: float) -> float | None:
    """Relative price change that multiplies booking speed by `multiplier` (None if price has no negative effect)."""
    if price_coef >= 0 or multiplier <= 0:
        return None
    return math.exp(math.log(multiplier) / price_coef) - 1


def _signed(x: float) -> str:
    return ("+" if x >= 0 else "") + fmt.pct(x)


def _attr_value(feature: str, value: float) -> str:
    if feature == "bedroom_width":
        return f"{BEDROOM_REF_FT + value:.1f} ft"
    if feature == "floor_low":
        return f"{value:.1f}"
    if feature == "rel_price":
        return _signed(value)
    return fmt.pct(value)                                     # share of flats with the attribute


# ------------------------------------------------------------------ model effects
def _effects(model: SD.HazardModel) -> list[dict]:
    out = []
    for f in model.features:
        e = model.effect(f)
        if f == "rel_price":
            step = math.log1p(PRICE_STEP)
            e["per_step"] = {"price_change": PRICE_STEP, "speed": math.exp(e["coef"] * step),
                             "lo": math.exp((e["coef"] - 1.96 * e["se"]) * step),
                             "hi": math.exp((e["coef"] + 1.96 * e["se"]) * step)}
        out.append(e)
    return out


def _effects_table(effects: list[dict]) -> dict:
    rows = []
    for e in effects:
        if e["feature"] == "rel_price":
            s = e["per_step"]
            rows.append([f"Price {_signed(s['price_change'])} (vs similar flats)", f"{s['speed']:.2f}",
                         f"{s['lo']:.2f}–{s['hi']:.2f}", "—"])
        else:
            rows.append([e["label"], f"{e['speed']:.2f}", f"{e['lo']:.2f}–{e['hi']:.2f}",
                         _signed(e["price_equivalent"])])
    return fmt.table("What makes flats sell (all projects)",
                     ["Attribute", "Booking speed ×", "95% interval", "Price equivalent"], rows)


# ------------------------------------------------------------------ groups and pace
def _pace_groups(units: list[dict]) -> list[dict]:
    """Tower × typology groups of one project, slowest booking pace first."""
    groups = defaultdict(list)
    for u in units:
        groups[(u["tower"], u["typology"])].append(u)
    rows = [{"tower": tw, "typology": ty, "units": len(us), "booked": sum(1 for u in us if u["sold_month"] is not None),
             "pace": booking_pace(us)} for (tw, ty), us in groups.items()]
    for r in rows:
        r["booked_share"] = r["booked"] / r["units"]
    return sorted(rows, key=lambda r: (r["pace"], r["tower"], r["typology"]))


def _pace_table(rows: list[dict]) -> dict:
    return fmt.table("Booking pace by tower and typology (slowest first)",
                     ["Tower", "Typology", "Flats", "Booked", "Booked share", "Bookings per flat-month"],
                     [[r["tower"], r["typology"], r["units"], r["booked"], fmt.pct(r["booked_share"]),
                       fmt.pct(r["pace"])] for r in rows])


def _select(units: list[dict], tower: str | None, typology: str | None) -> tuple[list[dict], list[dict], str, str]:
    """The group and its reference: other towers (same typology if given), or the other typology of the project."""
    def in_group(u: dict) -> bool:
        return (tower is None or u["tower"] == tower) and (typology is None or u["typology"] == typology)

    group = [u for u in units if in_group(u)]
    if tower is not None:
        reference = [u for u in units if u["tower"] != tower and (typology is None or u["typology"] == typology)]
        others = ", ".join(sorted({u["tower"] for u in reference}))
        ref_label = f"{typology} in {others}" if typology else f"towers {others}"
        label = f"{tower} {typology}" if typology else tower
    else:
        reference = [u for u in units if u["typology"] != typology]
        label, ref_label = typology, " and ".join(sorted({u["typology"] for u in reference}))
    if not group or not reference:
        raise ValueError(f"no comparison possible for {label}: the group or its reference has no flats")
    if booking_pace(group) == 0 or booking_pace(reference) == 0:
        raise ValueError(f"no comparison possible for {label}: the group or its reference has no bookings yet")
    return group, reference, label, ref_label


# ------------------------------------------------------------------ recommendations
def _target_stacks(model: SD.HazardModel, group: list[dict], price_coef: float) -> tuple[list[dict], list[dict]]:
    """Unsold stacks (same flat position on every floor) and flats of the group with the lowest model score."""
    score = {u["id"]: model.score(u) for u in group}
    mean_score = sum(score.values()) / len(score)
    unsold = [u for u in group if u["sold_month"] is None]
    stacks = defaultdict(list)
    for u in unsold:
        stacks[f"{u['tower']} stack {u['unit'][-2:]}"].append(u)
    rows = []
    for name, us in stacks.items():
        s = sum(score[u["id"]] for u in us) / len(us)
        rows.append({"stack": name, "unsold": len(us), "score": s, "relative_speed": math.exp(s - mean_score),
                     "facing": Counter(u["facing"] for u in us).most_common(1)[0][0],
                     "bedroom_width_ft": BEDROOM_REF_FT + sum(u["x"]["bedroom_width"] for u in us) / len(us),
                     "price_change_to_average": _price_change_for_speed(math.exp(mean_score - s), price_coef)})
    rows = [r for r in rows if r["relative_speed"] < 1.0]          # only stacks slower than the group's average
    rows.sort(key=lambda r: (r["score"], r["stack"]))
    flats = sorted(unsold, key=lambda u: (score[u["id"]], u["id"]))[:TOP_UNITS]
    units = [{"unit": u["id"], "facing": u["facing"], "floor": u["floor"],
              "relative_speed": math.exp(score[u["id"]] - mean_score)} for u in flats]
    return rows[:TOP_STACKS], units


def _design_brief(effects: list[dict]) -> list[str]:
    """One line per design attribute whose 95% interval excludes 1, largest effect first."""
    clear = [e for e in effects if e["feature"] in DESIGN_FEATURES and (e["lo"] > 1 or e["hi"] < 1)]
    lines = []
    for e in sorted(clear, key=lambda e: -abs(e["coef"])):
        if e["coef"] > 0:
            lines.append(f"{e['label']}: ×{e['speed']:.2f} booking speed, worth {_signed(e['price_equivalent'])} of "
                         "price; design more of it.")
        else:
            lines.append(f"{e['label']}: ×{e['speed']:.2f} booking speed, like a {_signed(e['price_equivalent'])} "
                         "price change; avoid it, re-plan those stacks, or price it in from launch.")
    return lines


def _gap_table(gap: dict, label: str, ref_label: str) -> dict:
    top = sorted(gap["contributions"], key=lambda c: -abs(c["log_effect"]))[:TOP_CONTRIBUTORS]
    return fmt.table(f"What the attributes explain: {label} vs {ref_label}",
                     ["Attribute", label, ref_label, "Effect on speed ×"],
                     [[c["label"], _attr_value(c["feature"], c["group"]), _attr_value(c["feature"], c["reference"]),
                       f"{math.exp(c['log_effect']):.2f}"] for c in top])


def _stacks_table(stacks: list[dict]) -> dict:
    return fmt.table("Target stacks: unsold flats with the lowest model score",
                     ["Stack", "Unsold", "Speed vs group average ×", "Main facing", "Bedroom width",
                      "Price change to reach group average"],
                     [[s["stack"], s["unsold"], f"{s['relative_speed']:.2f}", s["facing"],
                       f"{s['bedroom_width_ft']:.1f} ft",
                       _signed(s["price_change_to_average"]) if s["price_change_to_average"] is not None else "—"]
                      for s in stacks])


def _price_line(ratio: float, cut: float | None, label: str, ref_label: str) -> str:
    if ratio >= 1:
        return f"{label} already sells at least as fast as {ref_label}; no price cut is needed."
    if cut is None:
        return "The model finds no price effect on booking speed, so it cannot size a price cut."
    return (f"Price alone would need a cut of about {fmt.pct(-cut)} on all {label} flats to match {ref_label}; "
            "target the lowest-scoring stacks first.")


# ------------------------------------------------------------------ tool handler
def _validate(repo: Repository, project_id: str, tower: str | None, typology: str | None
              ) -> tuple[list[dict], str | None, str | None]:
    try:
        repo.project(project_id)
    except KeyError as e:
        raise ValueError(f"unknown project {project_id!r}") from e
    units = [u for u in all_units(repo) if u["project"] == project_id]
    if not units:
        raise ValueError(f"project {project_id} has no flats on sale")
    if typology is not None:
        typology = typology.strip().upper()
        if typology not in TYPOLOGIES:
            raise ValueError(f"typology must be one of {list(TYPOLOGIES)}, got {typology!r}")
    if tower is not None:
        tower = tower.strip().upper()
        towers = sorted({u["tower"] for u in units})
        if tower not in towers:
            raise ValueError(f"tower {tower!r} not in {project_id}; towers: {towers}")
    return units, tower, typology


def sales_diagnosis(repo: Repository, settings: Settings, project_id: str, tower: str | None = None,
                    typology: str | None = None) -> dict:
    """Effects of flat attributes on booking speed, and the diagnosis of one slow group with recommendations."""
    units, tower, typology = _validate(repo, project_id, tower, typology)
    model = fitted_model(repo)
    bp = price_coefficient(repo)
    effects = _effects(model)
    pace = _pace_groups(units)
    chosen_by = "your selection"
    if tower is None and typology is None:
        tower, typology, chosen_by = pace[0]["tower"], pace[0]["typology"], "slowest booking pace"
    group, reference, label, ref_label = _select(units, tower, typology)
    gap = SD.explain_gap(model, group, reference)
    ratio = gap["observed_ratio"]
    cut = _price_change_for_speed(1 / ratio, bp) if ratio < 1 else 0.0
    stacks, flats = _target_stacks(model, group, bp)
    completed = (repo.project(project_id).get("status") == "completed")
    if completed:                    # nothing left to sell: no price cut or target stacks, only lessons for design
        cut, stacks, flats = 0.0, [], []
    brief = _design_brief(effects)
    lopo = _lopo(repo)
    drags = [c for c in sorted(gap["contributions"], key=lambda c: c["log_effect"]) if c["log_effect"] < 0][:2]
    price10 = next(e["per_step"] for e in effects if e["feature"] == "rel_price")

    headline = (f"{project_id} {label} books at {fmt.pct(ratio)} of the pace of {ref_label}: the flats' attributes "
                f"explain ×{gap['explained_factor']:.2f}, the unexplained part is ×{gap['unexplained_factor']:.2f}.")
    summary = [
        f"Group: {label} ({gap['group_n']} flats, chosen by {chosen_by}); reference: {ref_label} "
        f"({gap['reference_n']} flats).",
        f"Unexplained factor ×{gap['unexplained_factor']:.2f}: check lost-lead reasons, site-visit conversion, "
        "approach and view, the show flat and broker coverage for this group.",
        *([] if completed else [_price_line(ratio, cut, label, ref_label)]),
        f"Price {_signed(PRICE_STEP)} vs similar flats changes booking speed ×{price10['speed']:.2f} "
        f"(95% interval {price10['lo']:.2f}–{price10['hi']:.2f}).",
    ]
    if drags:
        summary.insert(1, "Biggest attribute drags: "
                       + "; ".join(f"{c['label']} ×{math.exp(c['log_effect']):.2f}" for c in drags) + ".")
    if stacks:
        summary.append("Target stacks: " + "; ".join(f"{s['stack']} ({s['unsold']} unsold, ×{s['relative_speed']:.2f} "
                                                     "of the group's average speed)" for s in stacks) + ".")
    tables = [_pace_table(pace), _gap_table(gap, label, ref_label), _effects_table(effects)]
    if stacks:
        tables.append(_stacks_table(stacks))
    return {
        "tool": "sales_diagnosis", "project_id": project_id, "headline": headline, "summary": summary,
        "tables": tables,
        "data": {"group": {"tower": tower, "typology": typology, "label": label, "chosen_by": chosen_by,
                           "reference": ref_label},
                 "gap": {"observed_ratio": ratio, "explained_factor": gap["explained_factor"],
                         "unexplained_factor": gap["unexplained_factor"], "group_n": gap["group_n"],
                         "reference_n": gap["reference_n"], "contributions": gap["contributions"]},
                 "pace": pace, "effects": effects, "price_coef": bp,
                 "recommendations": {"price_change_to_restore": cut, "target_stacks": stacks, "target_units": flats,
                                     "design_brief": brief},
                 "validation": {"c_index_mean": lopo["mean"], "c_index_min": lopo["min"],
                                "by_project": lopo["by_project"]},
                 "model": {"units": model.n_units, "flat_months": model.n_rows, "bookings": model.n_events,
                           "projects": len(model.projects)}},
        "evidence": [
            f"Time-to-sale model on {model.n_units:,} flats of {len(model.projects)} projects ({model.n_rows:,} "
            f"flat-months on sale, {model.n_events:,} bookings), with a project effect for market and timing.",
            "Explained factor = exp(Σ effect × difference in mean attribute); unexplained factor = (observed ÷ "
            "model-expected bookings for the group) ÷ (the same for the reference).",
            f"Leave-one-project-out C-index of the attribute score: mean {lopo['mean']:.2f}, lowest {lopo['min']:.2f} "
            "(0.5 = chance, 1 = perfect ordering).",
            *[f"Design brief: {line}" for line in brief],
        ],
        "caveats": [
            "Effects are associations from past bookings, not proof of cause; price is partly set from the attributes, "
            "which is why it is in the model.",
            "The unexplained part needs CRM fields (lost-lead reasons, site-visit conversion) to diagnose further.",
            "A live project's unsold flats are censored at the data date; its pace can still change.",
            *(["This project is completed: the diagnosis is retrospective, an input to the design brief of the next "
               "project; no price or target-stack advice is given."] if completed else []),
        ],
    }
