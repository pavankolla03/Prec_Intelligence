"""Data v4 (SPEC_v4 §1): the 45-tower synthetic tables, the planted effects (synthetic_truth.TRUTH) and the
repository methods. Offline and deterministic; the demo database comes from the session fixture (seed 7)."""
import json
import sqlite3
from pathlib import Path

import numpy as np
import pytest

from pi_engine import intel_synth as S
from pi_engine import sales_drivers as SD
from pi_mvp.data import ccs_demo
from pi_mvp.data import synthetic_truth as T

CATALOGUE = Path(__file__).resolve().parents[1] / "pi_mvp" / "knowledge" / "factor_catalogue.json"
V4_TABLES = ("pi_macro_monthly", "pi_project_profile", "pi_tower_profile", "pi_sales_monthly")
MONTHLY = ("home_loan_rate", "festival_flag", "election_flag", "competitor_launches_nearby", "unsold_inventory_months",
           "it_hiring_index", "hydraa_news_index", "avg_discount_pct", "marketing_spend_lakh")   # vary within a tower


@pytest.fixture(scope="module")
def con(demo_db):
    c = sqlite3.connect(demo_db)
    c.row_factory = sqlite3.Row
    yield c
    c.close()


@pytest.fixture(scope="module")
def v3_db(tmp_path_factory):
    """The same build with the v4 step switched off: the v3 database as it was before v4."""
    mp = pytest.MonkeyPatch()
    mp.setattr(ccs_demo, "build_v4", lambda db, seed: None)
    try:
        return ccs_demo.build_demo_db(tmp_path_factory.mktemp("v3") / "v3.db")
    finally:
        mp.undo()


def _columns(c: sqlite3.Connection, table: str) -> list[str]:
    return [r[1] for r in c.execute(f"PRAGMA table_info({table})")]


# ------------------------------------------------------------------------------------------------ row counts
def test_tables_exist_with_expected_row_counts(repo):
    macro = repo.macro_monthly()
    assert len(macro) == 143 and (macro[0]["month"], macro[-1]["month"]) == ("2015-01", "2026-11")
    assert sorted(repo.project_profiles()) == [f"P{p:02d}" for p in range(1, 16)]
    towers = repo.tower_profiles()
    assert len(towers) == 45 and {t["tower"] for t in towers} == {"T1", "T2", "T3"}
    assert len(repo.head_outcomes_v4()) == len(repo.head_outcomes()) == 112
    assert len(repo.activity_history_v4()) == len(repo.activity_history()) == 336
    assert len(repo.units_v4()) == len(repo.units()) == 5760
    sales = repo.sales_monthly()
    assert {(r["project_id"], r["tower"]) for r in sales} == {(t["project_id"], t["tower"]) for t in towers}
    p15 = repo.sales_monthly("P15")
    assert len(p15) == 3 * 14 and {r["month"] for r in p15} == set(S.month_list("2025-09", "2026-10"))
    assert set(repo.table_names) >= set(V4_TABLES)


def test_each_tower_is_on_sale_from_launch_until_sold_out_or_the_data_date(repo):
    launch = {(t["project_id"], t["tower"]): t["launch_month"] for t in repo.tower_profiles()}
    rows: dict = {}
    for r in repo.sales_monthly():
        rows.setdefault((r["project_id"], r["tower"]), []).append(r)
    units = ccs_demo.FLOORS * ccs_demo.UNITS_PER_FLOOR
    for key, own in rows.items():
        months = [r["month"] for r in own]
        assert months == S.month_list(launch[key], months[-1])                   # consecutive from launch
        net = sum(r["bookings"] - r["cancellations"] for r in own)
        assert net <= units and (months[-1] == ccs_demo.LAST_SALES_MONTH or net == units)


# ------------------------------------------------------------------------------------------------ ranges
def test_macro_paths_have_the_intended_shape(repo):
    m = {r["month"]: r for r in repo.macro_monthly()}
    repo_rate = [r["repo_rate"] for r in m.values()]
    assert min(repo_rate) == 4.0 and max(repo_rate) == 7.75
    assert all(m[x]["repo_rate"] == 4.0 for x in S.month_list("2020-05", "2022-04"))       # pandemic low
    assert all(m[x]["repo_rate"] == 6.5 for x in S.month_list("2023-02", "2025-01"))       # the long hold
    assert m["2025-12"]["repo_rate"] == 5.25 and m["2026-11"]["repo_rate"] == 5.5
    assert all(1.8 < r["home_loan_rate"] - r["repo_rate"] < 3.5 for r in m.values())
    for r in m.values():
        assert r["festival_flag"] == int(int(r["month"][5:]) in (1, 3, 4, 9, 10, 11))
        assert r["election_flag"] == int(r["month"] in ccs_demo.ELECTION_MONTHS)
        assert r["heatwave_days"] == 0 or int(r["month"][5:]) in (4, 5, 6)
    spike = [m[x]["hydraa_news_index"] for x in S.month_list("2024-07", "2025-06")]
    before = [m[x]["hydraa_news_index"] for x in S.month_list("2015-01", "2024-06")]
    assert min(spike) > max(before) and np.mean(spike) > 10 * np.mean(before)
    wet = np.mean([r["monsoon_rain_mm"] for r in m.values() if int(r["month"][5:]) in (6, 7, 8, 9)])
    dry = np.mean([r["monsoon_rain_mm"] for r in m.values() if int(r["month"][5:]) in (12, 1, 2, 3)])
    assert wet > 8 * dry
    assert [r["brent"] for r in m.values()] == repo.driver_index()["brent"]
    assert m["2026-11"]["cpi_index"] > m["2015-01"]["cpi_index"] == 100.0
    assert 60 < min(r["inr_usd"] for r in m.values()) and max(r["inr_usd"] for r in m.values()) < 100


def test_project_and_tower_profiles_are_in_range(repo):
    profiles = repo.project_profiles()
    for p in profiles.values():
        assert p["micro_market"] in ccs_demo.MICRO_MARKETS
        assert all(0 <= p[c] <= 10 for c in ("social_infra_score", "brand_score", "amenities_score"))
        assert p["contract_type"] in ccs_demo.CONTRACT_TYPES and p["formwork"] in ("aluminium", "conventional")
        assert 0.25 <= p["channel_partner_share"] <= 0.6 and p["typology_mix_2bhk_pct"] == 75.0
        assert all(p[c] in (0, 1) for c in ("flood_history", "green_certified", "subvention_offered"))
    p15 = profiles["P15"]
    assert (p15["contract_type"], p15["formwork"], p15["oc_delay_months"]) == ("item_rate", "conventional", None)
    medians: dict = {}
    for u in repo.units():
        medians.setdefault((u["project"], u["tower"]), []).append(u["price"] / u["area_sft"])
    for t in repo.tower_profiles():
        assert (t["floors"], t["units_per_floor"]) == (16, 8)
        assert t["list_price_sft"] == pytest.approx(np.median(medians[(t["project_id"], t["tower"])]), rel=1e-3)
        assert abs(t["achieved_price_sft"] / t["list_price_sft"] - 1) < 0.1
        assert t["construction_start"] < t["planned_finish"] <= t["finish"]
        assert t["slip_days"] == (np.datetime64(t["finish"]) - np.datetime64(t["planned_finish"])).astype(int)


def test_sales_funnel_and_unit_attributes_are_consistent(repo):
    for r in repo.sales_monthly():
        assert r["bookings"] <= r["site_visits"] <= r["leads"] and r["cp_bookings"] <= r["bookings"]
        assert 0 <= r["avg_discount_pct"] <= 9 and r["marketing_spend_lakh"] > 0
    for u in repo.units_v4():
        assert u["vastu_entrance"] in "ENWS" and 1 <= u["x"]["balconies"] <= 3 and 24 <= u["x"]["loading_pct"] <= 36
        assert u["carpet_sft"] == pytest.approx(u["area_sft"] * (1 - u["x"]["loading_pct"] / 100), abs=0.06)


def test_head_and_activity_columns_are_in_range(repo):
    for h in repo.head_outcomes_v4():
        assert h["contract_type"] in ccs_demo.CONTRACT_TYPES and h["escalation_clause"] in (0, 1)
        assert 1.5 <= h["vendor_rating"] <= 5 and h["design_changes"] >= 0 and h["procurement_delay_days"] >= 0
        assert h["head"] != "LIFT" or h["contract_type"] != "labour_only_free_issue"
    allowed = {"FND": {"conventional"}} | {s: {"aluminium", "conventional"} for s in T.STRUCTURE}
    for a in repo.activity_history_v4():
        assert a["formwork"] in allowed.get(a["activity_type"], {None})
        assert 0 <= a["labour_shortfall_pct"] <= 30 and a["approval_wait_days"] >= 0 and a["design_changes"] >= 0


def test_p15_keeps_the_v3_story(repo):
    """T3 is the slow seller (as in the v3 unit data) and T2 the slow builder (its plan runs 15% longer)."""
    bookings: dict = {}
    for r in repo.sales_monthly("P15"):
        bookings[r["tower"]] = bookings.get(r["tower"], 0) + r["bookings"]
    assert bookings["T3"] < bookings["T1"]
    towers = {t["tower"]: t for t in repo.tower_profiles() if t["project_id"] == "P15"}
    assert towers["T2"]["labour_shortfall_pct"] > max(towers["T1"]["labour_shortfall_pct"],
                                                      towers["T3"]["labour_shortfall_pct"])
    assert (towers["T3"]["main_road_facing"], towers["T3"]["park_adjacent"]) == (1, 0)


# ------------------------------------------------------------------------------------------------ v3 unchanged
def test_v3_tables_are_unchanged(con, v3_db):
    """Every v3 table and column holds exactly what the v3 build wrote (v4 only adds tables and columns)."""
    old = sqlite3.connect(v3_db)
    try:
        v3_tables = [r[0] for r in old.execute("SELECT name FROM sqlite_master WHERE type = 'table'")]
        assert len(v3_tables) == 16 and not set(V4_TABLES) & set(v3_tables)
        for table in v3_tables:
            cols = ", ".join(_columns(old, table))
            assert old.execute(f"SELECT {cols} FROM {table} ORDER BY rowid").fetchall() == \
                [tuple(r) for r in con.execute(f"SELECT {cols} FROM {table} ORDER BY rowid")], table
    finally:
        old.close()


def test_known_v3_numbers(repo):
    cases = repo.cases()
    kinds = {k: sum(c["kind"] == k for c in cases) for k in ("sales-slowdown", "slab-cycle-slip", "steel-spike")}
    assert len(cases) == 114 and kinds == {"sales-slowdown": 41, "slab-cycle-slip": 40, "steel-spike": 33}
    unsold = sum(u["price"] for u in repo.units("P15") if u["sold_month"] is None)
    assert unsold / 1e7 == pytest.approx(140.18, abs=0.005)
    means = {}
    for h in repo.head_outcomes():
        means.setdefault(h["head"], []).append(h["final_cost"] / h["budget"] - 1)
    assert all(abs(np.mean(v) - ccs_demo.HEAD_OVERRUN[k]) < 0.03 for k, v in means.items())
    assert set(repo.units()[0]["x"]) == set(SD.FEATURES)                          # v3 units() keeps its shape


def test_the_build_is_deterministic(con, tmp_path):
    again = sqlite3.connect(ccs_demo.build_demo_db(tmp_path / "again.db"))
    try:
        for table in V4_TABLES + ("pi_unit_attributes", "pi_head_outcomes", "pi_activity_history"):
            assert again.execute(f"SELECT * FROM {table} ORDER BY rowid").fetchall() == \
                [tuple(r) for r in con.execute(f"SELECT * FROM {table} ORDER BY rowid")], table
    finally:
        again.close()


# ------------------------------------------------------------------------------------------------ TRUTH
def test_truth_keys_match_columns(con, repo):
    targets = set(json.loads(CATALOGUE.read_text(encoding="utf-8"))["targets"])
    assert set(T.TRUTH) <= targets and set(T.TARGETS) == targets
    assert T.TRUTH == {t: {e.variable: e.effect for e in T.PLANTED if e.target == t} for t in T.TARGETS}
    assert len({(e.target, e.variable) for e in T.PLANTED}) == len(T.PLANTED)
    x_keys = set(repo.units_v4()[0]["x"])
    for e in T.PLANTED:
        table, column = e.column.split(".")
        assert column in _columns(con, table), e.column
        if e.transform.startswith("is:"):
            assert con.execute(f"SELECT 1 FROM {table} WHERE {column} = ?", (e.transform[3:],)).fetchone(), e
        if e.model == "unit_hazard":
            assert e.variable in x_keys
        elif e.transform == "identity" or e.transform == "log":
            assert e.variable == column
        else:
            assert e.variable == f"{column}_{e.transform[3:]}"
    assert T.effects("unit_hazard", "v3") == S.TRUE_HAZARD
    assert set(T.MODELS) == {e.model for e in T.PLANTED}


def test_design_and_contribution():
    cols = {"vastu_entrance": np.array(["E", "N", "S"]), "kitchen_se": np.array([1, 0, 0]),
            "master_sw": np.array([0, 0, 1]), "balconies": np.array([2, 1, 3]), "loading_pct": np.array([30.0] * 3)}
    x = T.design("unit_hazard", cols)
    assert list(x["vastu_entrance_E"]) == [1, 0, 0] and list(x["vastu_entrance_N"]) == [0, 1, 0]
    shift = T.contribution("unit_hazard", x, {v: 0.0 for v in x})
    assert shift[0] == pytest.approx(0.25 + 0.10 + 2 * 0.08 - 0.02 * 30)
    log_x = T.design("sales_panel", {c.split(".")[1]: np.array([np.e]) for c in
                                     {e.column for e in T.PLANTED if e.model == "sales_panel"}})
    assert log_x["it_hiring_index"][0] == pytest.approx(1.0) and log_x["home_loan_rate"][0] == pytest.approx(np.e)


def test_pick_follows_the_weights():
    rng = np.random.default_rng(0)
    picks = T.pick(rng, np.log(np.tile([0.1, 0.0, 0.9], (20_000, 1)) + 1e-300))
    assert set(np.unique(picks)) == {0, 2} and np.mean(picks == 2) == pytest.approx(0.9, abs=0.01)


def test_group_offsets_recover_a_known_project_pace():
    rng = np.random.default_rng(1)
    true = {"A": -3.2, "B": -2.6}
    groups = np.repeat(["A", "B"], 3000)
    sold = []
    for g in groups:
        month = next((t for t in range(40) if rng.random() < 1 / (1 + np.exp(-(true[g] + T.V3_LATE_STEP * (t >= 12))))),
                     None)
        sold.append(month)
    history = T.BookingHistory.from_months(np.zeros(len(groups)), sold, [40] * len(groups))
    offset = history.group_offsets(groups)
    assert offset[0] == pytest.approx(true["A"], abs=0.08) and offset[-1] == pytest.approx(true["B"], abs=0.08)


# ------------------------------------------------------------------------------------------------ recovery
def _ols(y: np.ndarray, X: list[np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    A = np.column_stack([np.ones(len(y))] + X)
    b, *_ = np.linalg.lstsq(A, y, rcond=None)
    r = y - A @ b
    cov = r @ r / (len(y) - A.shape[1]) * np.linalg.inv(A.T @ A)
    return b[1:], np.sqrt(np.diag(cov))[1:]


def _poisson(y: np.ndarray, A: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Poisson GLM by IRLS, with standard errors robust to clustering (towers or projects)."""
    b = np.zeros(A.shape[1])
    b[0] = np.log(y.mean())
    for _ in range(60):
        mu = np.exp(A @ b)
        H = (A * mu[:, None]).T @ A
        step = np.linalg.solve(H, A.T @ (y - mu))
        b += step
        if np.abs(step).max() < 1e-10:
            break
    score = A * (y - np.exp(A @ b))[:, None]
    meat = sum(np.outer(s, s) for s in (score[clusters == g].sum(axis=0) for g in np.unique(clusters)))
    inv = np.linalg.inv(H)
    return b, np.sqrt(np.diag(inv @ meat @ inv))


def _assert_recovered(names: list[str], b: np.ndarray, se: np.ndarray, truth: dict[str, float]) -> None:
    for name, est, s in zip(names, b, se):
        if name in truth:
            assert np.sign(est) == np.sign(truth[name]) and abs(est - truth[name]) < 3 * s, (name, est, s)


def test_cost_overrun_effects_are_recoverable(repo):
    rows = repo.head_outcomes_v4()
    heads = sorted({r["head"] for r in rows})[1:]
    names = [f"head_{h}" for h in heads] + ["escalation_clause", "vendor_rating", "design_changes", "wastage_pct",
                                              "procurement_delay_days", "contract_type_labour_only_free_issue",
                                              "contract_type_lump_sum"]
    X = [np.array([r["head"] == h for r in rows], float) for h in heads] \
        + [np.array([r[v] for r in rows], float) for v in names[len(heads):-2]] \
        + [np.array([r["contract_type"] == c for r in rows], float) for c in ("labour_only_free_issue", "lump_sum")]
    b, se = _ols(np.array([r["final_cost"] / r["budget"] - 1 for r in rows]), X)
    _assert_recovered(names, b, se, T.TRUTH["cost"])


def test_schedule_slip_effects_are_recoverable(repo):
    rows = repo.activity_history_v4()
    kinds = sorted({r["activity_type"] for r in rows})[1:]
    names = [f"type_{k}" for k in kinds] + ["monsoon_overlap", "labour_shortfall_pct", "design_changes",
                                           "formwork_aluminium", "approval_wait_days"]
    X = [np.array([r["activity_type"] == k for r in rows], float) for k in kinds] + [
        np.array([r["monsoon_overlap"] * (r["activity_type"] in T.MONSOON_EXPOSED) for r in rows], float),
        np.array([r["labour_shortfall_pct"] for r in rows], float),
        np.array([r["design_changes"] for r in rows], float),
        np.array([r["formwork"] == "aluminium" for r in rows], float),
        np.array([r["approval_wait_days"] for r in rows], float)]
    b, se = _ols(np.array([r["actual_days"] / r["planned_days"] - 1 for r in rows]), X)
    _assert_recovered(names, b, se, T.TRUTH["schedule"])


def test_price_realisation_effects_are_recoverable(repo):
    inventory = {r["month"]: r["unsold_inventory_months"] for r in repo.macro_monthly()}
    brand = {p: v["brand_score"] for p, v in repo.project_profiles().items()}
    sales: dict = {}
    for r in repo.sales_monthly():
        sales.setdefault((r["project_id"], r["tower"]), []).append(r)
    towers = repo.tower_profiles()
    cols: dict = {"avg_discount_pct": [], "brand_score": [], "unsold_inventory_months": []}
    for t in towers:
        own = sales[(t["project_id"], t["tower"])]
        w = np.array([r["bookings"] for r in own], float) + 1e-9
        cols["avg_discount_pct"].append(np.average([r["avg_discount_pct"] for r in own], weights=w))
        cols["unsold_inventory_months"].append(np.average([inventory[r["month"]] for r in own], weights=w))
        cols["brand_score"].append(brand[t["project_id"]])
    b, se = _ols(np.array([t["achieved_price_sft"] / t["list_price_sft"] - 1 for t in towers]),
                 [np.array(v) for v in cols.values()])
    _assert_recovered(list(cols), b, se, T.TRUTH["price_realisation"])


def _panel(repo) -> tuple[list[dict], dict[str, np.ndarray]]:
    macro = {r["month"]: r for r in repo.macro_monthly()}
    profiles = repo.project_profiles()
    towers = {(t["project_id"], t["tower"]): t for t in repo.tower_profiles()}
    rows = repo.sales_monthly()
    cols = {}
    for v in T.effects("sales_panel"):
        values = [next(src[v] for src in (r, macro[r["month"]], profiles[r["project_id"]],
                                          towers[(r["project_id"], r["tower"])]) if v in src) for r in rows]
        cols[v] = np.log(values) if v in ("it_hiring_index", "marketing_spend_lakh") else np.array(values, float)
    return rows, cols


def test_tower_month_effects_are_recoverable_with_tower_fixed_effects(repo):
    rows, cols = _panel(repo)
    keys = [(r["project_id"], r["tower"]) for r in rows]
    towers = sorted(set(keys))
    fe = np.array([[k == t for t in towers] for k in keys], float)
    A = np.column_stack([fe] + [cols[v] for v in MONTHLY])
    b, se = _poisson(np.array([r["bookings"] for r in rows], float), A, np.array([towers.index(k) for k in keys]))
    _assert_recovered(list(MONTHLY), b[len(towers):], se[len(towers):], T.TRUTH["sales_velocity"])


def test_project_and_tower_sales_effects_are_recoverable(repo):
    """A pooled model with every variable; checked on the variables that are fixed per project or tower, with
    standard errors clustered by project."""
    rows, cols = _panel(repo)
    names = list(cols)
    A = np.column_stack([np.ones(len(rows))] + [cols[v] for v in names])
    projects = np.array([int(r["project_id"][1:]) for r in rows])
    b, se = _poisson(np.array([r["bookings"] for r in rows], float), A, projects)
    fixed = {v: e for v, e in T.TRUTH["sales_velocity"].items() if v not in MONTHLY}
    _assert_recovered(names, b[1:], se[1:], fixed)


def test_unit_hazard_effects_are_recoverable(repo):
    features = SD.FEATURES + list(T.effects("unit_hazard", "v4"))
    model = SD.fit(repo.units_v4(), features)
    b, se = zip(*(model.coef(f) for f in features))
    _assert_recovered(features, np.array(b), np.array(se), T.TRUTH["sales_velocity"])
