"""Grounding: numbers are read the way a person reads them, and every answer number must come from a tool output."""
from __future__ import annotations

import pytest

from pi_mvp import fmt
from pi_mvp.grounding import Number, allowed_numbers, check, extract_numbers


def _vals(text: str) -> list[tuple[str, float]]:
    return [(n.kind, round(n.value, 6)) for n in extract_numbers(text)]


def _out(**fields) -> dict:
    """A tool output in the common shape, with only the fields a test needs."""
    base = {"tool": "loss_outlook", "project_id": "P15", "headline": "", "summary": [], "tables": [], "data": {},
            "evidence": [], "caveats": []}
    return {**base, **fields}


# ----------------------------------------------------------------------------------------------- extract_numbers
@pytest.mark.parametrize("text, expected", [
    ("₹1.22 Cr", [("inr", 12_200_000.0)]),
    ("₹121.9 L", [("inr", 12_190_000.0)]),
    ("₹4,500", [("inr", 4500.0)]),
    ("₹2.5 crore and 12 lakh", [("inr", 25_000_000.0), ("inr", 1_200_000.0)]),
    ("Rs. 1,22,000", [("inr", 122_000.0)]),
    ("₹12L", [("inr", 1_200_000.0)]),
])
def test_rupees_in_crore_and_lakh(text, expected):
    assert _vals(text) == expected


def test_percentages_and_signs():
    assert _vals("up 5.2%, 30 percent, -4%, −1.5%, 7 pct") == [
        ("pct", 5.2), ("pct", 30.0), ("pct", -4.0), ("pct", -1.5), ("pct", 7.0)]


def test_thousand_million_and_billion_suffixes():
    assert _vals("45k flats, ₹2 mn, 1.5 billion") == [("num", 45_000.0), ("inr", 2_000_000.0), ("num", 1.5e9)]


@pytest.mark.parametrize("text", ["×1.6", "1.6×", "1.6x", "x1.6"])
def test_multipliers(text):
    assert _vals(text) == [("mult", 1.6)]


def test_ranges_share_the_unit_written_after_the_second_number():
    assert _vals("₹1.2–1.8 Cr") == [("inr", 12_000_000.0), ("inr", 18_000_000.0)]
    assert _vals("10-15%") == [("pct", 10.0), ("pct", 15.0)]
    assert _vals("10 to 15 percent") == [("pct", 10.0), ("pct", 15.0)]


def test_years_dates_ids_and_list_markers_are_ignored():
    text = ("1. P15 tower T3 (§5) 3BHK, WO-17 and P10/P50/P90 from 2027-01 to 2027-12-31, in 2028, by 31 Dec 2027.\n"
            "2) Handover Jan 2027\n## 3. Has it happened before")
    assert extract_numbers(text) == []


def test_plain_numbers_and_indian_grouping():
    assert _vals("2,000 runs, 1,22,000 units and 0.97") == [("num", 2000.0), ("num", 122_000.0), ("num", 0.97)]


def test_tolerance_is_half_the_last_displayed_digit_or_half_a_percent():
    coarse, fine = extract_numbers("₹1.2 Cr ₹1.20 Cr")
    assert isinstance(coarse, Number)
    assert coarse.tolerance == pytest.approx(500_000)          # half of 0.1 Cr
    assert fine.tolerance == pytest.approx(60_000)             # 0.5% of ₹1.2 Cr beats half of 0.01 Cr


# ------------------------------------------------------------------------------------------- allowed and check
def test_raw_rupees_in_data_ground_formatted_amounts():
    outputs = [_out(data={"by_head": [{"head": "STR", "eac_p50": 12_213_456}]})]
    assert check("STR forecast ₹1.22 Cr (₹122.1 L)", outputs)["grounded"]
    assert not check("STR forecast ₹1.25 Cr", outputs)["grounded"]


def test_displayed_precision_matters():
    outputs = [_out(data={"loss": 12_400_000})]
    assert check("about ₹1.2 Cr", outputs)["grounded"]          # 1.24 rounds to 1.2
    assert not check("exactly ₹1.20 Cr", outputs)["grounded"]   # claims a precision the tool does not support


def test_conversion_between_crore_and_lakh():
    assert check("₹122 L", [_out(headline=f"loss {fmt.inr(12_200_000)}")])["grounded"]      # tool says ₹1.22 Cr
    assert check("₹0.45 Cr", [_out(headline=f"saving {fmt.inr(4_500_000)}")])["grounded"]   # tool says ₹45.0 L
    assert not check("₹1.22 L", [_out(headline="loss ₹1.22 Cr")])["grounded"]               # unit mix-up is caught


def test_fractions_and_percentages_convert_both_ways():
    assert check("P(loss) is 72.0%", [_out(data={"p_loss": 0.72})])["grounded"]
    assert check("a share of 0.052", [_out(summary=["steel is 5.2% of spend"])])["grounded"]
    assert check("elasticity 12.3%", [_out(data={"elasticity": 0.123456})])["grounded"]


def test_multiplier_grounded_by_data_and_text():
    outputs = [_out(data={"speed": 1.6}, summary=["corner flats sell ×1.35 faster"])]
    assert check("corner flats sell 1.35× faster; east facing 1.6x", outputs)["grounded"]
    assert check("×2.4", outputs) == {"grounded": False, "ungrounded": ["×2.4"], "wrong_direction": [],
                                      "mislabelled": [], "checked": 1}


def test_an_invented_number_is_caught_and_reported_as_written():
    outputs = [_out(headline="P15: forecast loss ₹3.40 Cr; P(loss > 0) = 72.0%", data={"loss": 34_000_000})]
    result = check("P15 will lose ₹3.40 Cr, about 8% of budget, with a 72.0% chance; ₹9.9 Cr in the worst case.",
                   outputs)
    assert result == {"grounded": False, "ungrounded": ["8%", "₹9.9 Cr"], "wrong_direction": [], "mislabelled": [],
                      "checked": 4}


def test_small_integers_ground_counts_but_not_percentages():
    outputs = [_out(headline="nothing numeric")]
    assert check("Seen in 3 past projects over 6 months", outputs)["grounded"]
    assert not check("a 5% overrun", outputs)["grounded"]
    assert not check("Seen in 3 past projects", outputs, small_ints=())["grounded"]


def test_years_and_ids_need_no_grounding():
    result = check("P15 hands over on 2027-12-31 (T3 last), like P07 in 2019.", [])
    assert result == {"grounded": True, "ungrounded": [], "wrong_direction": [], "mislabelled": [], "checked": 0}


def test_ranges_are_checked_end_by_end():
    outputs = [_out(data={"p10": 12_000_000, "p90": 18_000_000})]
    assert check("P10–P90 ₹1.2–1.8 Cr", outputs)["grounded"]
    assert check("₹1.2–2.5 Cr", outputs)["ungrounded"] == ["2.5 Cr"]


def test_allowed_numbers_walks_nested_values_tables_and_strings():
    outputs = [_out(tables=[fmt.table("Levers", ["Lever", "Net"], [["Rate lock", "₹45.0 L"], ["Defer", 3.25]])],
                    data={"nested": {"deep": [{"x": 0.31}]}}, evidence=["n = 4,000 runs"])]
    allowed = allowed_numbers(outputs)
    for text in ("₹45.0 L", "₹0.45 Cr", "3.25", "0.31", "31%", "4,000"):
        assert extract_numbers(text)[0] in allowed, text
    for text in ("₹46 L", "45.0", "45%", "0.45"):         # a lakh numeral is not a plain number or a percentage
        assert extract_numbers(text)[0] not in allowed, text


# ------------------------------------------------------------------------------- units, words, years, meaning
WAR_LIKE = [_out(headline="P15: forecast final cost ₹72.5 Cr vs budget ₹64.2 Cr, a loss of ₹8.30 Cr at P50; "
                          "P(loss) 98.2%.",
                 data={"forecast_loss": 83_000_000, "p_loss": 0.982, "eac": {"p50": 725_000_000}}),
            _out(tool="run_scenario", headline="Brent +30%: P50 cost impact ₹1.22 Cr (P10 ₹73.3 L, P90 ₹1.73 Cr).",
                 data={"totals": {"p50": 12_200_000}, "inputs": {"brent_change_pct": 30.0}})]


@pytest.mark.parametrize("text", ["8.3% of budget overrun", "P(loss) 1.22%", "Costs rise 8.3x", "830 flats unsold",
                                  "₹1.22 L", "34 units"])
def test_a_figure_cannot_borrow_digits_from_another_unit(text):
    outputs = WAR_LIKE + [_out(data={"prob": 0.34})]
    assert not check(text, outputs)["grounded"], text


@pytest.mark.parametrize("text", ["a loss of ₹8.30 Cr", "P(loss) 98.2%", "Brent +30%", "₹122 L", "34%", "0.98"])
def test_the_same_figures_in_their_own_unit_still_ground(text):
    outputs = WAR_LIKE + [_out(data={"prob": 0.34})]
    assert check(text, outputs)["grounded"], text


def test_combined_figures_the_tools_did_not_print_are_flagged():
    result = check("Loss ₹8.30 Cr + shock ₹1.22 Cr = ₹9.52 Cr; about ₹8.9 Cr in all.", WAR_LIKE)
    assert result["ungrounded"] == ["₹9.52 Cr", "₹8.9 Cr"]


def test_hyphenated_suffixes_and_integer_ratios():
    assert extract_numbers("a ₹1.2-crore hit")[0].value == pytest.approx(12_000_000)
    assert check("a ₹1.23-crore hit", [_out(data={"impact": 12_300_000})])["grounded"]
    assert check("a 200% rise", [_out(data={"price_ratio": 2})])["grounded"]
    assert not check("a 200% rise", [_out(data={"n_towers": 2})])["grounded"]


def test_bare_four_digit_quantities_are_checked_but_years_in_context_are_not():
    assert check("We will sell 2050 flats and need 1999 tonnes.", [])["ungrounded"] == ["2050", "1999"]
    for text in ("like P07 in 2019", "from Jan 2027", "(2019)", "2018–2020", "by 2028", "Q2 2027"):
        assert check(text, [])["grounded"], text
    assert check("the 2019 spike", [_out(summary=["P07 steel spike"])])["ungrounded"] == ["2019"]
    assert check("the 2019 spike", [_out(summary=["P07 2019-03 steel spike"])])["grounded"]      # a dated source
    assert check("the 2019 spike", [_out(summary=["P07 recorded a spike in 2019"])])["grounded"]


def test_number_words_are_read_and_checked():
    outputs = [_out(data={"loss": 83_000_000, "prob": 0.34})]
    result = check("Costs will double; about a third of flats unsold; twelve lakh rupees; fifteen towers.", outputs)
    assert result["ungrounded"] == ["double", "a third", "twelve lakh", "fifteen"]
    assert check("steel doubles", [_out(summary=["steel rate ×2.0"])])["grounded"]
    assert check("half of the impact", [_out(data={"share": 0.5})])["grounded"]
    assert check("one of the levers and two towers", [])["grounded"]          # small counts need no source


def test_a_loss_cannot_be_called_a_saving():
    outputs = [_out(data={"loss": 83_000_000})]
    assert check("Costs FALL by ₹8.3 Cr, a saving.", outputs)["wrong_direction"] == ["₹8.3 Cr"]
    assert not check("a saving of ₹8.3 Cr", outputs)["grounded"]
    assert check("a loss of ₹8.3 Cr", outputs)["grounded"]
    assert check("₹8.3 Cr", outputs)["grounded"]                                # no direction word: magnitude only
    neutral = outputs + [_out(summary=["EAC moves by ₹8.30 Cr"])]
    assert check("a saving of ₹8.3 Cr", neutral)["grounded"]                    # a neutral mention exists
    saving = [_out(headline="P07 is completed: final cost ₹60.0 Cr vs budget ₹62.0 Cr, saving ₹2.00 Cr.")]
    assert check("P07 lost ₹2.00 Cr", saving)["wrong_direction"] == ["₹2.00 Cr"]
    assert check("P07 saved ₹2.00 Cr", saving)["grounded"]


def test_a_count_tied_to_the_wrong_case_kind_is_flagged():
    cases = [_out(tool="find_similar_cases",
                  evidence=["Case base: 114 recorded episodes of all kinds (33 steel-spike, 40 slab-cycle-slip, "
                            "41 sales-slowdown)."],
                  data={"case_counts_by_kind": {"steel-spike": 33, "slab-cycle-slip": 40, "sales-slowdown": 41}})]
    assert check("114 steel-spike episodes", cases)["mislabelled"] == ["114"]
    assert check("Across 114 recorded steel-spike episodes, forward-buy worked best.", cases)["grounded"] is False
    assert check("33 steel-spike episodes and 40 slab-cycle slips", cases)["grounded"]
    assert check("114 recorded episodes of all kinds", cases)["grounded"]
    assert check("41 sales-slowdown cases", cases)["grounded"]
    assert check("40 steel spikes", cases)["mislabelled"] == ["40"]


def test_answer_numbers_are_matched_only_in_their_own_pool():
    allowed = allowed_numbers(WAR_LIKE)
    assert extract_numbers("₹8.30 Cr")[0] in allowed and extract_numbers("98.2%")[0] in allowed
    assert extract_numbers("8.30")[0] not in allowed and extract_numbers("8.3%")[0] not in allowed
    assert extract_numbers("×8.3")[0] not in allowed
