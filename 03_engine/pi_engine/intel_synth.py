"""Synthetic data for the v0.3 intelligence layer (D18). EVERYTHING HERE IS SYNTHETIC.

The Brent path follows the broad shape of real history (2016 low, 2020 crash, 2022 spike, 2026 Iran tension) so the
demo reads naturally. Every other number is generated, and the effects the engines must find are PLANTED below.
The tests check that the engines recover them.

Three data sets:
  1. Monthly driver series and Precision-style purchase rates (as from GRNs) for steel, cement, bitumen and diesel.
     Each material's rate responds to Brent through a planted lag polynomial (TRUE_LAGS).
  2. A case base of episodes from 14 past projects (P01–P14; P15 is the live project that queries it). Each episode is a situation at onset, the action taken, the
     outcome six months later and a consultant's takeaway. Outcomes depend on both the situation and the action,
     so similar situations really do predict outcomes.
  3. Units of 15 projects (3 towers x 16 floors x 8 flats) with attributes and booking months, drawn from a planted
     monthly sale hazard (TRUE_HAZARD). Project P15 is live; its tower T3 is slow, partly for reasons the attributes
     explain and partly for a planted reason they do not.
"""
from __future__ import annotations

import math

import numpy as np

TRUE_LAGS = {"steel": [0.00, 0.10, 0.08], "cement": [0.00, 0.06, 0.04], "bitumen": [0.55, 0.25, 0.00],
             "diesel": [0.35, 0.00, 0.00]}           # response of Δlog rate to Δlog Brent at lags 0, 1, 2 (months)
TRUE_OTHER = {"steel": 0.60, "cement": 0.25, "bitumen": 0.0, "diesel": 0.0}   # response to the non-oil factor
NOISE = {"steel": 0.012, "cement": 0.008, "bitumen": 0.02, "diesel": 0.01}
BASE_RATE = {"steel": 56_000.0, "cement": 380.0, "bitumen": 48_000.0, "diesel": 92.0}   # ₹ per MT / bag / MT / litre
UNITS = {"steel": "MT", "cement": "bags", "bitumen": "MT", "diesel": "litres"}
ANCHORS = [("2015-01", 50), ("2016-01", 31), ("2018-10", 81), ("2020-04", 23), ("2021-10", 84), ("2022-06", 120),
           ("2023-06", 75), ("2024-06", 83), ("2025-06", 70), ("2026-02", 72), ("2026-04", 105), ("2026-10", 98),
           ("2026-11", 93)]


def month_list(start: str, end: str) -> list[str]:
    y, m = map(int, start.split("-"))
    out = []
    while f"{y:04d}-{m:02d}" <= end:
        out.append(f"{y:04d}-{m:02d}")
        y, m = (y + 1, 1) if m == 12 else (y, m + 1)
    return out


def drivers(seed: int = 11) -> dict:
    """Brent (USD/bbl), a steel raw-material factor (iron ore + coking coal) and a cement demand factor, monthly."""
    rng = np.random.default_rng(seed)
    months = month_list("2015-01", "2026-11")
    idx = {m: i for i, m in enumerate(months)}
    anchor_i = [idx[m] for m, _ in ANCHORS]
    anchor_v = [math.log(v) for _, v in ANCHORS]
    trend = np.interp(np.arange(len(months)), anchor_i, anchor_v)
    ar = np.zeros(len(months))
    for t in range(1, len(months)):
        ar[t] = 0.6 * ar[t - 1] + rng.normal(0, 0.045)
    ar[anchor_i] = 0.0                                                   # keep the anchors exact
    brent = np.exp(trend + ar)
    steel_raw = np.exp(np.cumsum(rng.normal(0.002, 0.03, len(months))))
    cement_dem = np.exp(np.cumsum(rng.normal(0.001, 0.015, len(months))))
    return {"months": months, "brent": brent, "steel_raw": steel_raw, "cement_dem": cement_dem}


def purchase_rates(drv: dict, seed: int = 12) -> dict[str, np.ndarray]:
    """Average monthly purchase rate per material, as Precision's GRNs would show (₹ per unit)."""
    rng = np.random.default_rng(seed)
    dl = np.diff(np.log(drv["brent"]))
    other = {"steel": np.diff(np.log(drv["steel_raw"])), "cement": np.diff(np.log(drv["cement_dem"])),
             "bitumen": np.zeros_like(dl), "diesel": np.zeros_like(dl)}
    out = {}
    for m, lags in TRUE_LAGS.items():
        d = np.zeros(len(dl))
        for t in range(len(dl)):
            d[t] = sum(b * dl[t - k] for k, b in enumerate(lags) if t - k >= 0) + TRUE_OTHER[m] * other[m][t] \
                + rng.normal(0, NOISE[m])
        out[m] = BASE_RATE[m] * np.exp(np.concatenate([[0.0], np.cumsum(d)]))
    return out


def live_exposure(months: list[str]) -> dict:
    """Remaining quantities by month for the live project (P15) and the share already locked at a fixed rate."""
    n = len(months)
    q = {m: np.zeros(n) for m in TRUE_LAGS}
    fixed = {m: np.zeros(n) for m in TRUE_LAGS}
    for i, mo in enumerate(months):
        q["steel"][i] = 120.0 if mo <= "2027-08" else (40.0 if mo <= "2028-03" else 0.0)
        q["cement"][i] = 9_000.0 if mo <= "2027-10" else (3_000.0 if mo <= "2028-03" else 0.0)
        q["bitumen"][i] = 60.0 if "2027-10" <= mo <= "2028-03" else 0.0
        q["diesel"][i] = 18_000.0 if mo <= "2028-03" else 0.0
        fixed["steel"][i] = 0.40 if mo <= "2027-03" else 0.0             # rate contract on 40% of steel to Mar 2027
    return {"qty": q, "fixed": fixed}


# ---------------------------------------------------------------- case base (episodes from 15 past projects)
CASE_FEATURES = ["stage", "steel_3m", "brent_3m", "cpi", "spi", "sales_vs_plan", "collection_delay", "labour_gap",
                 "monsoon"]
TAKEAWAYS = {
    ("steel-spike", "forward-buy steel"): "Buy only the next 2–3 months of slab steel; beyond that, storage, theft and "
                                          "rust losses ate the gain.",
    ("steel-spike", "rate contract"): "A 6-month rate contract at a small premium capped the risk; the vendor honoured it "
                                      "because the PO quantity was firm.",
    ("steel-spike", "no action"): "Waiting for prices to fall cost more than any hedge; structure-stage steel is not "
                                  "deferrable.",
    ("slab-cycle-slip", "add second shift"): "A second shift recovered about half a month per tower; check labour-camp "
                                             "capacity before committing.",
    ("slab-cycle-slip", "aluminium formwork"): "Switching to aluminium formwork from slab 6 cut the cycle to 9–10 days; "
                                               "the rental paid back within 5 slabs.",
    ("slab-cycle-slip", "no action"): "Monsoon slip compounds; every month lost in structure pushed handover by about "
                                      "a month.",
    ("sales-slowdown", "price revision"): "A targeted 3% revision on slow stacks restored bookings within two months; a "
                                          "blanket cut gave away margin on units that were selling.",
    ("sales-slowdown", "payment-plan offer"): "A 20:80 plan offer lifted bookings with less margin loss than a price cut, "
                                              "but increased the fund gap until possession.",
    ("sales-slowdown", "no action"): "Bookings did not recover on their own; the fund gap had to be bridged with "
                                     "promoter funds.",
}
# Consultant-set situation profiles: which features define each kind of pattern (weights for the similarity search).
# Equal weights let irrelevant features dominate; the demo shows both, validated leave-one-project-out.
SITUATION_PROFILES = {
    "steel-spike": {"steel_3m": 3.0, "stage": 3.0, "brent_3m": 1.0},
    "slab-cycle-slip": {"labour_gap": 3.0, "spi": 1.0, "monsoon": 1.0, "stage": 1.0},
    "sales-slowdown": {"sales_vs_plan": 3.0, "collection_delay": 1.0},
}
OUTCOME_UNIT = {"steel-spike": "% of remaining budget", "slab-cycle-slip": "months of delay",
                "sales-slowdown": "% change in bookings"}


def case_base(seed: int = 21) -> list[dict]:
    """Episodes. Outcome depends on the situation AND the action (so similar situations predict outcomes)."""
    rng = np.random.default_rng(seed)
    cases = []
    for p in range(1, 15):
        proj = f"P{p:02d}"
        for _ in range(int(rng.integers(6, 12))):                      # episodes mined from ~36 months of history
            kind = ["steel-spike", "slab-cycle-slip", "sales-slowdown"][int(rng.integers(0, 3))]
            stage = float(rng.uniform(0.15, 0.75))
            f = {"stage": stage, "steel_3m": float(rng.normal(0.02, 0.04)), "brent_3m": float(rng.normal(0.0, 0.08)),
                 "cpi": float(rng.normal(0.98, 0.03)), "spi": float(rng.normal(0.95, 0.05)),
                 "sales_vs_plan": float(rng.normal(0.95, 0.15)), "collection_delay": float(rng.normal(40, 8)),
                 "labour_gap": float(abs(rng.normal(0.05, 0.04))), "monsoon": float(rng.random() < 0.33)}
            if kind == "steel-spike":
                f["steel_3m"] = float(rng.uniform(0.08, 0.25))
                f["brent_3m"] = float(rng.uniform(0.0, 0.35))
                action = ["forward-buy steel", "rate contract", "no action"][int(rng.integers(0, 3))]
                exposure = f["steel_3m"] * (1 - stage)                  # spike size x structure left to build
                outcome = {"forward-buy steel": -2.0, "rate contract": 1.0, "no action": 7.0}[action] * exposure \
                    + float(rng.normal(0, 0.15))
            elif kind == "slab-cycle-slip":
                f["monsoon"] = 1.0
                f["labour_gap"] = float(rng.uniform(0.12, 0.35))
                f["spi"] = float(rng.uniform(0.75, 0.9))
                action = ["add second shift", "aluminium formwork", "no action"][int(rng.integers(0, 3))]
                outcome = {"add second shift": 0.8, "aluminium formwork": 0.4, "no action": 2.2}[action] \
                    * f["labour_gap"] * 6 + float(rng.normal(0, 0.2))
            else:
                f["sales_vs_plan"] = float(rng.uniform(0.35, 0.7))
                f["collection_delay"] = float(rng.uniform(50, 80))
                action = ["price revision", "payment-plan offer", "no action"][int(rng.integers(0, 3))]
                outcome = {"price revision": 70.0, "payment-plan offer": 50.0, "no action": 10.0}[action] \
                    * (1 - f["sales_vs_plan"]) + float(rng.normal(0, 4))
            cases.append({"project": proj, "month": f"{2016 + p // 3}-{int(rng.integers(1, 13)):02d}", "kind": kind,
                          "action": action, "outcome": round(outcome, 3), "unit": OUTCOME_UNIT[kind],
                          "features": f, "takeaway": TAKEAWAYS[(kind, action)]})
    return cases


# ---------------------------------------------------------------- units with attributes and booking months
TRUE_HAZARD = {"facing_E": 0.45, "facing_N": 0.25, "facing_W": -0.35, "corner": 0.20, "bedroom_width": 0.18,
               "cross_vent": 0.15, "view_park": 0.25, "view_road": -0.10, "floor_low": 0.04, "rel_price": -2.5,
               "is_3bhk": -0.10}
SLOW_TOWER = ("P15", "T3", -0.30)          # planted effect the attributes do NOT explain (e.g. a poor approach road)


def units(seed: int = 31) -> list[dict]:
    rng = np.random.default_rng(seed)
    out = []
    for p in range(1, 16):
        proj = f"P{p:02d}"
        horizon = 14 if p == 15 else 40                                 # P15 is live: 14 months since launch
        proj_eff = float(rng.normal(0, 0.3))
        for tw in ("T1", "T2", "T3"):
            slow = SLOW_TOWER[2] if (proj, tw) == SLOW_TOWER[:2] else 0.0
            west_bias = 0.55 if slow else 0.0                            # the slow tower also has more west stacks
            for fl in range(1, 17):
                for u in range(1, 9):
                    typ3 = u in (1, 8)                                   # end flats are 3BHK
                    r = rng.random()
                    facing = "W" if r < 0.2 + west_bias * 0.6 else ("E" if r < 0.5 else ("N" if r < 0.75 else "S"))
                    bw = float(rng.normal(10.0 if slow else 11.0, 0.6)) + (0.8 if typ3 else 0.0)
                    x = {"facing_E": float(facing == "E"), "facing_N": float(facing == "N"),
                         "facing_W": float(facing == "W"), "corner": float(u in (1, 4, 5, 8)),
                         "bedroom_width": bw - 11.0, "cross_vent": float(rng.random() < 0.5),
                         "view_park": float(rng.random() < 0.25), "view_road": float(rng.random() < 0.2),
                         "floor_low": float(min(fl, 10)), "is_3bhk": float(typ3)}
                    x["rel_price"] = 0.03 * x["facing_E"] + 0.02 * x["corner"] + 0.004 * x["floor_low"] \
                        + float(rng.normal(0, 0.04))
                    lin = -3.0 + proj_eff + slow + sum(TRUE_HAZARD[k] * v for k, v in x.items())
                    sold = None
                    for t in range(horizon):
                        h = 1 / (1 + math.exp(-(lin - (0.3 if t >= 12 else 0.0))))
                        if rng.random() < h:
                            sold = t
                            break
                    out.append({"project": proj, "tower": tw, "floor": fl, "unit": f"{tw}-{fl:02d}{u:02d}",
                                "typology": "3BHK" if typ3 else "2BHK", "facing": facing, "x": x, "months_observed": horizon,
                                "sold_month": sold})
    return out
