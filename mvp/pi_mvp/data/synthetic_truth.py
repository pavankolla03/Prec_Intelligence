"""The effects planted in the v4 synthetic demo data (TRUTH), and the small samplers that plant them.
EVERYTHING HERE IS SYNTHETIC: no client data, no cited figures.

Five models, each tied to a catalogue target:
  - sales_panel (sales_velocity): bookings per tower-month ~ Poisson(exp(α + Σ β·(x − centre) + residual)).
  - unit_hazard (sales_velocity): the monthly booking hazard of each flat, on the logit scale. The v3 effects
    (pi_engine.intel_synth.TRUE_HAZARD) plus the v4 layout effects (vastu entrance, kitchen, master bedroom,
    balconies, loading).
  - price_realisation (price_realisation): achieved / list price − 1, per tower.
  - cost_overrun (cost): final cost / budget − 1, per completed project and head.
  - schedule_slip (schedule): actual / planned duration − 1, per completed project, tower and activity.

How the v4 effects sit on top of the fixed v3 draws. The v3 tables must not change, so the v3 outcomes (booking
months of units, final cost per head, actual activity durations) are kept. Each new explanatory column is drawn from
its distribution GIVEN the outcome already stored: candidates come from the column's prior, and one is picked with
probability proportional to the likelihood of the stored outcome under the extended model (sampling-importance-
resampling). The data then follow the extended model, so a regression on the new columns recovers the planted
effects, while the v3 values, means and medians stay exactly as they were. The v3 noise leaves room for the new
effects: the noise left over is the v3 noise variance minus the variance the new effects explain.

Every new variable is centred on its prior mean, so the old averages hold. Units: a column ending in _pct is in
percentage points (3.5 means 3.5%), a column ending in _share is a fraction, flags are 0/1.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.special import log_expit

from pi_engine import intel_synth as S

TARGETS = ("sales_velocity", "price_realisation", "cost", "schedule", "cash")
MODELS = {
    "sales_panel": "Poisson log-rate of bookings per tower-month (pi_sales_monthly)",
    "unit_hazard": "logit of the monthly booking hazard of a flat, with project effects and a step after 12 months",
    "price_realisation": "achieved_price_sft / list_price_sft − 1 per tower (pi_tower_profile)",
    "cost_overrun": "final_cost / budget − 1 per completed project and head (pi_head_outcomes)",
    "schedule_slip": "actual_days / planned_days − 1 per completed project, tower and activity (pi_activity_history)",
}
STRUCTURE = ("S1", "S2", "S3")
MONSOON_EXPOSED = ("FND",) + STRUCTURE                     # activities whose v3 durations carry the monsoon effect


@dataclass(frozen=True)
class Effect:
    """One planted effect: `effect` per unit of `variable`, on the scale of `model`.

    `column` is table.column where the variable is stored. `transform` says how the variable is built from it:
    identity; log (natural log of the column); is:<value> (1 when the column equals the value, else 0); units_x (the
    variable is a key of Repository.units()['x'] / units_v4()['x']). `applies_to` limits an activity effect to some
    activity types. `source` is v3 when the effect was already planted in the v3 data, v4 when it is new."""
    target: str
    model: str
    variable: str
    effect: float
    column: str
    unit: str
    transform: str = "identity"
    applies_to: tuple[str, ...] = ()
    source: str = "v4"


def _v3_unit_effects() -> tuple[Effect, ...]:
    columns = {"facing_E": ("pi_unit_attributes.facing", "is:E"), "facing_N": ("pi_unit_attributes.facing", "is:N"),
               "facing_W": ("pi_unit_attributes.facing", "is:W"), "corner": ("pi_unit_attributes.corner", "units_x"),
               "bedroom_width": ("pi_unit_attributes.bedroom_width_ft", "units_x"),
               "cross_vent": ("pi_unit_attributes.cross_vent", "units_x"),
               "view_park": ("pi_unit_attributes.view", "is:park"), "view_road": ("pi_unit_attributes.view", "is:road"),
               "floor_low": ("sales_units.floor", "units_x"), "rel_price": ("sales_units.price_per_sft", "units_x"),
               "is_3bhk": ("sales_units.type", "is:3BHK")}
    return tuple(Effect("sales_velocity", "unit_hazard", v, b, columns[v][0], "logit of the monthly hazard",
                        columns[v][1], source="v3") for v, b in S.TRUE_HAZARD.items())


PLANTED: tuple[Effect, ...] = (
    # ---- tower-month bookings (Poisson log-rate)
    Effect("sales_velocity", "sales_panel", "home_loan_rate", -0.25, "pi_macro_monthly.home_loan_rate", "per pp"),
    Effect("sales_velocity", "sales_panel", "festival_flag", 0.30, "pi_macro_monthly.festival_flag", "festival month"),
    Effect("sales_velocity", "sales_panel", "election_flag", -0.20, "pi_macro_monthly.election_flag", "poll month"),
    Effect("sales_velocity", "sales_panel", "competitor_launches_nearby", -0.08,
           "pi_sales_monthly.competitor_launches_nearby", "per launch"),
    Effect("sales_velocity", "sales_panel", "unsold_inventory_months", -0.04,
           "pi_macro_monthly.unsold_inventory_months", "per month of inventory"),
    Effect("sales_velocity", "sales_panel", "it_hiring_index", 0.50, "pi_macro_monthly.it_hiring_index",
           "per unit of log index", "log"),
    Effect("sales_velocity", "sales_panel", "hydraa_news_index", -0.15, "pi_macro_monthly.hydraa_news_index",
           "per index point"),
    Effect("sales_velocity", "sales_panel", "avg_discount_pct", 0.05, "pi_sales_monthly.avg_discount_pct", "per pp"),
    Effect("sales_velocity", "sales_panel", "marketing_spend_lakh", 0.15, "pi_sales_monthly.marketing_spend_lakh",
           "per unit of log spend", "log"),
    Effect("sales_velocity", "sales_panel", "launch_price_vs_market_pct", -0.03,
           "pi_project_profile.launch_price_vs_market_pct", "per pp"),
    Effect("sales_velocity", "sales_panel", "metro_km", -0.05, "pi_project_profile.metro_km", "per km"),
    Effect("sales_velocity", "sales_panel", "it_hub_km", -0.03, "pi_project_profile.it_hub_km", "per km"),
    Effect("sales_velocity", "sales_panel", "brand_score", 0.20, "pi_project_profile.brand_score", "per point (0-10)"),
    Effect("sales_velocity", "sales_panel", "amenities_score", 0.10, "pi_project_profile.amenities_score",
           "per point (0-10)"),
    Effect("sales_velocity", "sales_panel", "main_road_facing", -0.10, "pi_tower_profile.main_road_facing", "flag"),
    Effect("sales_velocity", "sales_panel", "park_adjacent", 0.15, "pi_tower_profile.park_adjacent", "flag"),
    # ---- unit booking hazard (logit): v3 effects, then the v4 layout effects
    *_v3_unit_effects(),
    Effect("sales_velocity", "unit_hazard", "vastu_entrance_E", 0.25, "pi_unit_attributes.vastu_entrance",
           "vs west or south entrance", "is:E"),
    Effect("sales_velocity", "unit_hazard", "vastu_entrance_N", 0.20, "pi_unit_attributes.vastu_entrance",
           "vs west or south entrance", "is:N"),
    Effect("sales_velocity", "unit_hazard", "kitchen_se", 0.10, "pi_unit_attributes.kitchen_se", "flag"),
    Effect("sales_velocity", "unit_hazard", "master_sw", 0.08, "pi_unit_attributes.master_sw", "flag"),
    Effect("sales_velocity", "unit_hazard", "balconies", 0.08, "pi_unit_attributes.balconies", "per balcony"),
    Effect("sales_velocity", "unit_hazard", "loading_pct", -0.02, "pi_unit_attributes.loading_pct", "per pp"),
    # ---- price realisation per tower (achieved / list − 1)
    Effect("price_realisation", "price_realisation", "avg_discount_pct", -0.01, "pi_sales_monthly.avg_discount_pct",
           "per pp of the tower's booking-weighted mean discount (−1.0 × the discount as a fraction)"),
    Effect("price_realisation", "price_realisation", "brand_score", 0.01, "pi_project_profile.brand_score",
           "per point (0-10)"),
    Effect("price_realisation", "price_realisation", "unsold_inventory_months", -0.004,
           "pi_macro_monthly.unsold_inventory_months", "per month, booking-weighted over the tower's sale"),
    # ---- cost overrun per head (final / budget − 1)
    Effect("cost", "cost_overrun", "escalation_clause", -0.03, "pi_head_outcomes.escalation_clause", "flag"),
    Effect("cost", "cost_overrun", "vendor_rating", -0.02, "pi_head_outcomes.vendor_rating",
           "per point (1-5 scale, centred at 3.5)"),
    Effect("cost", "cost_overrun", "design_changes", 0.006, "pi_head_outcomes.design_changes", "per change"),
    Effect("cost", "cost_overrun", "wastage_pct", 0.005, "pi_head_outcomes.wastage_pct",
           "per pp (0.5 × the wastage as a fraction)"),
    Effect("cost", "cost_overrun", "contract_type_labour_only_free_issue", 0.02, "pi_head_outcomes.contract_type",
           "vs item rate (lump sum: no effect)", "is:labour_only_free_issue"),
    Effect("cost", "cost_overrun", "procurement_delay_days", 0.0003, "pi_head_outcomes.procurement_delay_days",
           "per day"),
    # ---- schedule slip per activity (actual / planned − 1)
    Effect("schedule", "schedule_slip", "monsoon_overlap", 0.06, "pi_activity_history.monsoon_overlap",
           "flag (×1.06 on the duration)", applies_to=MONSOON_EXPOSED, source="v3"),
    Effect("schedule", "schedule_slip", "labour_shortfall_pct", 0.005, "pi_activity_history.labour_shortfall_pct",
           "per pp (0.5 × the shortfall as a fraction)"),
    Effect("schedule", "schedule_slip", "design_changes", 0.01, "pi_activity_history.design_changes", "per change"),
    Effect("schedule", "schedule_slip", "formwork_aluminium", -0.10, "pi_activity_history.formwork",
           "vs conventional formwork", "is:aluminium", applies_to=STRUCTURE),
    Effect("schedule", "schedule_slip", "approval_wait_days", 0.001, "pi_activity_history.approval_wait_days",
           "per day"),
)

TRUTH: dict[str, dict[str, float]] = {t: {e.variable: e.effect for e in PLANTED if e.target == t} for t in TARGETS}

# Planted, but not a variable: the tower whose sales are slow for a reason no column explains (a poor approach
# road), as in pi_engine.intel_synth.SLOW_TOWER. It enters the sales panel's log-rate.
TOWER_RESIDUAL = {S.SLOW_TOWER[:2]: S.SLOW_TOWER[2]}

SALES_MEAN_BOOKINGS = 2.6          # average bookings per tower-month at the centre of every variable
SALES_PROJECT_SD = 0.05            # log-rate noise per project and per tower (not explained by any column)
SALES_TOWER_SD = 0.05
PRICE_BASE = 0.02                  # achieved / list − 1 at the centre (later sales carry list-price escalations)
PRICE_SD = 0.006
V3_COST_SD = 0.04                  # noise of the v3 head overrun draws (ccs_demo: normal(mean, 0.04))
V3_SCHEDULE_LOG_SD = 0.06          # noise of the v3 activity slip draws (ccs_demo: exp(normal(0, 0.06)))
V3_LATE_STEP = -0.3                # v3 unit hazard step after 12 months on sale (intel_synth.units)
V3_MONSOON_FACTOR = 1.06           # v3 duration factor for monsoon overlap on FND and structure


def effects(model: str, source: str | None = None) -> dict[str, float]:
    """{variable: effect} for one model, optionally only the v3 or the v4 effects."""
    return {e.variable: e.effect for e in PLANTED if e.model == model and source in (None, e.source)}


def design(model: str, columns: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The v4 variables of `model`, built from raw column values keyed by column name (without the table):
    logs taken, categories turned into 0/1 indicators."""
    out = {}
    for e in PLANTED:
        if e.model != model or e.source != "v4":
            continue
        x = np.asarray(columns[e.column.split(".", 1)[1]])
        if e.transform == "log":
            out[e.variable] = np.log(x.astype(float))
        elif e.transform.startswith("is:"):
            out[e.variable] = (x == e.transform[3:]).astype(float)
        else:
            out[e.variable] = x.astype(float)
    return out


def contribution(model: str, design: dict[str, np.ndarray], centre: dict[str, np.ndarray | float]) -> np.ndarray:
    """Σ effect × (value − centre) over the v4 effects of `model`: the shift each row's outcome gets from them."""
    return sum(b * (np.asarray(design[v], dtype=float) - centre[v]) for v, b in effects(model, "v4").items())


def pick(rng: np.random.Generator, log_weights: np.ndarray) -> np.ndarray:
    """For each row of a (rows × candidates) array, the index of one candidate drawn with probability
    proportional to exp(log weight)."""
    w = np.exp(log_weights - log_weights.max(axis=1, keepdims=True))
    cum = np.cumsum(w, axis=1)
    u = rng.random(len(w)) * cum[:, -1]
    return np.minimum((cum < u[:, None]).sum(axis=1), w.shape[1] - 1)


def gaussian_log_weights(residual: np.ndarray, shift: np.ndarray, noise_var: np.ndarray) -> np.ndarray:
    """Log-likelihood of each row's stored residual when a candidate explains `shift` of it, the rest being
    normal noise. residual: (rows, m); shift: (rows, candidates, m); noise_var broadcasts to shift. Summed over
    the m outcomes a candidate covers jointly (m = 1 for one outcome)."""
    return (-0.5 * (residual[:, None, :] - shift) ** 2 / noise_var).sum(axis=2)


@dataclass(frozen=True)
class BookingHistory:
    """A flat's stored booking history, summarised for the discrete-time logit hazard.

    base: the known part of the logit hazard (without the project offset); early / late: months survived without a
    booking before / from month 12; booked: 1 when a booking ends the history; booked_late: 1 when it fell in or
    after month 12."""
    base: np.ndarray
    early: np.ndarray
    late: np.ndarray
    booked: np.ndarray
    booked_late: np.ndarray

    @classmethod
    def from_months(cls, base: np.ndarray, sold_month: list[int | None], months_observed: list[int]) -> BookingHistory:
        last = np.array([s if s is not None else m for s, m in zip(sold_month, months_observed)], dtype=float)
        booked = np.array([s is not None for s in sold_month], dtype=float)
        survived = last                                    # months 0 … last-1 without a booking
        return cls(np.asarray(base, dtype=float), np.minimum(survived, 12.0), np.maximum(survived - 12.0, 0.0),
                   booked, booked * (last >= 12))

    def log_lik(self, offset: np.ndarray, shift: np.ndarray) -> np.ndarray:
        """Log-likelihood of each history when `shift` (rows, candidates) is added to the logit hazard."""
        eta = (self.base + offset)[:, None] + shift
        step = V3_LATE_STEP
        return (self.early[:, None] * log_expit(-eta) + self.late[:, None] * log_expit(-(eta + step))
                + self.booked[:, None] * log_expit(eta + step * self.booked_late[:, None]))

    def group_offsets(self, groups: np.ndarray, iters: int = 40) -> np.ndarray:
        """Per row, the maximum-likelihood logit offset of its group (a project): what the known effects leave
        unexplained of the group's booking pace. Newton's method per group."""
        offset = np.zeros(len(self.base))
        for g in np.unique(groups):
            rows = groups == g
            a = 0.0
            for _ in range(iters):
                eta = self.base[rows] + a
                p_early, p_late = 1 / (1 + np.exp(-eta)), 1 / (1 + np.exp(-(eta + V3_LATE_STEP)))
                p_event = np.where(self.booked_late[rows] > 0, p_late, p_early)
                score = (self.booked[rows] * (1 - p_event) - self.early[rows] * p_early
                         - self.late[rows] * p_late).sum()
                info = (self.booked[rows] * p_event * (1 - p_event) + self.early[rows] * p_early * (1 - p_early)
                        + self.late[rows] * p_late * (1 - p_late)).sum()
                a += score / info
                if abs(score / info) < 1e-10:
                    break
            offset[rows] = a
        return offset
