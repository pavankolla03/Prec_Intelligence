"""Grounding: every number in an answer must come from a tool output.

The LLM writes words; the engines compute numbers. This module checks that rule mechanically.

  1. extract_numbers(text) reads the numbers a person would read in a sentence:
       - rupee amounts with Cr / crore / L / lakh / k suffixes ("₹1.22 Cr", "₹121.9 L", "₹4,500"), stored in rupees;
       - percentages ("5.2%", "30 percent", "5 pct"), stored in percentage points;
       - k / million / billion suffixes (rupees when written with ₹);
       - multipliers ("×1.6", "1.6×", "1.6x", "2 times");
       - plain numbers, including Indian digit grouping ("1,22,000");
       - ranges ("₹1.2–1.8 Cr", "10-15%"): the unit written after the second number also applies to the first.
     It skips what is not a quantity: years (a bare 4-digit integer from 1900 to 2100), dates (2027-01, 2027-12-31,
     "31 Dec 2027"), list markers ("1. "), and identifiers glued to letters (P15, T3, §5, 3BHK, WO-17, Q1).
  2. allowed_numbers(tool_outputs) walks every value in the tool outputs (numbers, and numbers inside strings) and
     collects them in raw and displayed units: rupees and their Cr / L numerals, fractions and their percentages,
     percentages and their fractions. Small integers (0–12 by default: counts, months) are allowed for plain numbers
     only, so an invented "8%" is still caught.
  3. check(answer, tool_outputs) looks each answer number up with a tolerance of max(0.5% relative, half of the last
     digit the answer displays): "₹1.2 Cr" may round ₹1.24 Cr, but "₹1.20 Cr" claims more precision and may not.
     Signs are ignored ("a loss of ₹3.4 Cr" for -3.4e7 in the data), so the check is about magnitudes.
"""
from __future__ import annotations

import bisect
import math
import re
from collections.abc import Iterable
from dataclasses import dataclass

REL_TOL = 0.005                       # 0.5% relative tolerance
SMALL_INTS: frozenset[int] = frozenset(range(13))
CRORE, LAKH = 1e7, 1e5

_MONTHS = r"(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\.?"
_YEAR = r"(?:19|20)\d{2}"
_MASKS = [
    re.compile(rf"\b{_YEAR}-\d{{2}}(?:-\d{{2}})?\b"),                                   # 2027-01, 2027-12-31
    re.compile(rf"\b\d{{1,2}}(?:st|nd|rd|th)?\s+{_MONTHS},?\s+{_YEAR}\b", re.I),         # 31 Dec 2027
    re.compile(rf"\b{_MONTHS}\s+\d{{1,2}}(?:st|nd|rd|th)?,?\s+{_YEAR}\b", re.I),         # Dec 31, 2027
    re.compile(r"\b(?!(?:[xX]|Rs\.?|INR)\d)[A-Za-z]+[-_/]?\d[\w-]*"),                   # P15, T3, WO-17, FY27, Q1
    re.compile(r"[§#]\d[\w.-]*"),                                                       # §5, #3
    re.compile(r"^\s*(?:[-*+>]\s+|#+\s*)*\d{1,2}[.)](?=\s)", re.M),                     # list markers "1. " "2) "
]
_NUM = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"
_SUFFIX = (r"crores?\b|cr\b|lakhs?\b|lacs?\b|l\b|k\b|millions?\b|mn\b|billions?\b|bn\b|%|percent\b|per\s?cent\b"
           r"|pct\b|pc\b|pp\b|times\b|x\b|×")
_TOKEN = re.compile(
    rf"(?<![\w.,])(?P<sign>[+\-−])?(?:(?P<cur>₹|\bRs\.?|\bINR)\s?)?(?P<sign2>[+\-−])?"
    rf"(?P<xpre>(?<![A-Za-z])[x×])?(?P<num>{_NUM})(?:\s?(?P<suf>{_SUFFIX}))?",
    re.I,
)
_RANGE_JOIN = re.compile(r"^\s*(?:–|—|-|to)\s*$", re.I)
_INR_SCALE = {"cr": CRORE, "crore": CRORE, "crores": CRORE, "l": LAKH, "lakh": LAKH, "lakhs": LAKH, "lac": LAKH,
              "lacs": LAKH}                       # these suffixes mean rupees even without ₹
_NUM_SCALE = {"k": 1e3, "million": 1e6, "millions": 1e6, "mn": 1e6, "billion": 1e9, "billions": 1e9, "bn": 1e9}
_PCT_SUFFIX = {"%", "percent", "pct", "pc", "pp"}
_MULT_SUFFIX = {"x", "×", "times"}


@dataclass(frozen=True)
class Number:
    """One number as written in a text, with its value in base units."""
    text: str      # as written, e.g. "₹1.22 Cr"
    value: float   # signed value: rupees for money, percentage points for %, otherwise as written
    kind: str      # "inr" | "pct" | "mult" | "num"
    scale: float   # base units per displayed unit (1e7 for Cr, 1e5 for L, else 1)
    decimals: int  # digits shown after the decimal point

    @property
    def tolerance(self) -> float:
        """max(0.5% relative, half of the last displayed digit), in base units."""
        return max(REL_TOL * abs(self.value), 0.5 * 10.0 ** -self.decimals * self.scale)


@dataclass(frozen=True)
class Allowed:
    """The numbers tool outputs support: sorted absolute values, plus small integers allowed for plain counts."""
    values: tuple[float, ...]
    small_ints: frozenset[int]

    def __contains__(self, n: object) -> bool:
        if not isinstance(n, Number):
            return False
        target = abs(n.value)
        if n.kind == "num" and target.is_integer() and int(target) in self.small_ints:
            return True
        i = bisect.bisect_left(self.values, target - n.tolerance)
        return i < len(self.values) and self.values[i] <= target + n.tolerance

    def __len__(self) -> int:
        return len(self.values)


def _mask(text: str) -> str:
    """Blank out dates, identifiers and list markers, keeping character positions."""
    for pattern in _MASKS:
        text = pattern.sub(lambda m: " " * len(m.group(0)), text)
    return text


def _unit(m: re.Match) -> tuple[str, float]:
    """(kind, scale) from the currency prefix, multiplier prefix and suffix of one token."""
    suf = re.sub(r"\s", "", (m.group("suf") or "").lower())
    money = bool(m.group("cur"))
    if suf in _INR_SCALE:
        return "inr", _INR_SCALE[suf]
    if suf in _NUM_SCALE:
        return ("inr" if money else "num"), _NUM_SCALE[suf]
    if money:
        return "inr", 1.0
    if suf in _PCT_SUFFIX:
        return "pct", 1.0
    if suf in _MULT_SUFFIX or m.group("xpre"):
        return "mult", 1.0
    return "num", 1.0


def _is_year(m: re.Match, kind: str) -> bool:
    raw = m.group("num")
    return kind == "num" and not m.group("sign") and re.fullmatch(r"\d{4}", raw) is not None and 1900 <= int(raw) <= 2100


def extract_numbers(text: str) -> list[Number]:
    """All quantities in a text, in reading order (see the module docstring for what is skipped)."""
    masked = _mask(text or "")
    tokens: list[tuple[re.Match, str, float]] = []
    for m in _TOKEN.finditer(masked):
        if not m.group("suf") and masked[m.end("num"):m.end("num") + 1].isalpha():
            continue                                    # glued to letters: 3BHK, 2nd, 1e5
        kind, scale = _unit(m)
        if _is_year(m, kind):
            continue
        tokens.append((m, kind, scale))
    for i in range(len(tokens) - 1):                    # "₹1.2–1.8 Cr", "10-15%": the first inherits the unit
        (m, kind, _), (m2, kind2, scale2) = tokens[i], tokens[i + 1]
        if m.group("suf") or not m2.group("suf") or not _RANGE_JOIN.match(masked[m.end():m2.start()]):
            continue
        if kind == "num" or (kind == "inr" and kind2 == "inr"):
            tokens[i] = (m, kind2, scale2)
    return [_number(text, m, kind, scale) for m, kind, scale in tokens]


def _number(text: str, m: re.Match, kind: str, scale: float) -> Number:
    raw = m.group("num").replace(",", "")
    signs = (m.group("sign") or "") + (m.group("sign2") or "")
    sign = -1.0 if ("-" in signs or "−" in signs) else 1.0
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    return Number(text[m.start():m.end()].strip(), sign * float(raw) * scale, kind, scale, decimals)


def _expand_raw(x: float) -> list[float]:
    """A raw number and how it may be displayed: Cr / L numerals for rupees, percent for fractions and ratios."""
    a = abs(float(x))
    vals = [a]
    if a >= LAKH:
        vals += [a / CRORE, a / LAKH]
    if a <= 1 or (a <= 10 and not a.is_integer()):
        vals.append(a * 100)
    return vals


def _expand_number(n: Number) -> list[float]:
    """A number read from a tool's text, in base units and as displayed, with Cr <-> L and % <-> fraction forms."""
    a = abs(n.value)
    if n.kind == "inr":
        return [a, a / n.scale, a / CRORE, a / LAKH]
    if n.kind == "pct":
        return [a, a / 100]
    return _expand_raw(a)


def _walk(obj: object) -> Iterable[float]:
    if isinstance(obj, bool) or obj is None:
        return
    if isinstance(obj, (int, float)):
        yield from _expand_raw(obj)
    elif isinstance(obj, str):
        for n in extract_numbers(obj):
            yield from _expand_number(n)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _walk(k)
            yield from _walk(v)
    elif isinstance(obj, (list, tuple, set)):
        for v in obj:
            yield from _walk(v)


def allowed_numbers(tool_outputs: list[dict], small_ints: Iterable[int] = SMALL_INTS) -> Allowed:
    """Every number the tool outputs support (recursively, from values and from text), in raw and displayed units."""
    values = sorted({v for v in _walk(list(tool_outputs)) if math.isfinite(v)})
    return Allowed(tuple(values), frozenset(small_ints))


def check(answer: str, tool_outputs: list[dict], small_ints: Iterable[int] = SMALL_INTS) -> dict:
    """{"grounded", "ungrounded": [numbers as written, unique, in order], "checked": count of numbers checked}."""
    allowed = allowed_numbers(tool_outputs, small_ints)
    numbers = extract_numbers(answer)
    ungrounded: list[str] = []
    for n in numbers:
        if n not in allowed and n.text not in ungrounded:
            ungrounded.append(n.text)
    return {"grounded": not ungrounded, "ungrounded": ungrounded, "checked": len(numbers)}
