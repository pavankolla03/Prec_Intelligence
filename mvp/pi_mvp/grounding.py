"""Grounding: every number in an answer must come from a tool output, in the same unit and with the same meaning.

The LLM writes words; the engines compute numbers. This module checks that rule mechanically.

  1. extract_numbers(text) reads the numbers a person would read in a sentence:
       - rupee amounts with Cr / crore / L / lakh / k suffixes ("₹1.22 Cr", "₹121.9 L", "₹4,500", "₹1.2-crore"),
         stored in rupees;
       - percentages ("5.2%", "30 percent", "5 pct"), stored in percentage points;
       - k / million / billion suffixes (rupees when written with ₹);
       - multipliers ("×1.6", "1.6×", "1.6x", "2 times");
       - plain numbers, including Indian digit grouping ("1,22,000");
       - number words: "double", "triple", "half", "a third", "two thirds", "a quarter of", "thirteen" … "twenty",
         and "twelve lakh" / "two crore";
       - ranges ("₹1.2–1.8 Cr", "10-15%"): the unit written after the second number also applies to the first.
     It skips what is not a quantity: years (a 4-digit integer from 1900 to 2100 next to a month, quarter, FY,
     bracket, range, or after in / by / from / since / until / of ...), dates (2027-01, 2027-12-31, "31 Dec 2027"),
     list markers ("1. "), and identifiers glued to letters (P15, T3, §5, 3BHK, WO-17, Q1). A bare "2050 flats" IS a
     quantity and is checked.
  2. allowed_numbers(tool_outputs) walks every value in the tool outputs (numbers, and numbers inside strings) and
     files each one in pools BY KIND, so a figure can only ground an answer number of the same kind:
       - inr:  rupee amounts (raw numbers, and ₹ / Cr / L text) in rupees;
       - pct:  % text; fractions × 100 (a raw 0.34 or a "0.97" in text); raw numbers under *_pct keys; integer
               ratios up to 10 under ratio / multiplier keys, and × text, × 100;
       - mult: × text, raw numbers and plain numbers in text;
       - num:  raw numbers, plain numbers in text, and % text as fractions.
     A crore / lakh numeral (8.30 from ₹8.30 Cr) is never filed as a plain number, a % or a ×: "8.3%" or "830 flats"
     cannot borrow digits from a rupee amount. Small integers (0–12 by default: counts, months) are allowed for plain
     numbers only, so an invented "8%" is still caught.
  3. check(answer, tool_outputs) looks each answer number up in its own kind's pool with a tolerance of
     max(0.5% relative, half of the last digit the answer displays): "₹1.2 Cr" may round ₹1.24 Cr, but "₹1.20 Cr"
     claims more precision and may not. Two meaning checks follow:
       - direction (rupees only): a rupee amount the answer calls a saving / fall / cut must not match only figures
         the tools call a loss / overrun / rise (from the words just before the figure, or from a loss / overrun /
         saving / impact key and its sign in the data), and the other way round;
       - kind labels: a count above the small integers that the answer ties to a case kind ("114 steel-spike
         episodes") must be tied to that kind somewhere in the tool outputs (in the text right after the figure, or in
         its data key). "Case base: 114 recorded episodes of all kinds" does not ground "114 steel-spike episodes".
"""
from __future__ import annotations

import bisect
import math
import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

REL_TOL = 0.005                       # 0.5% relative tolerance
SMALL_INTS: frozenset[int] = frozenset(range(13))
CRORE, LAKH = 1e7, 1e5
KINDS = ("inr", "pct", "mult", "num")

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
    rf"(?P<xpre>(?<![A-Za-z])[x×])?(?P<num>{_NUM})(?:[\s-]?(?P<suf>{_SUFFIX}))?",
    re.I,
)
_RANGE_JOIN = re.compile(r"^\s*(?:–|—|-|to)\s*$", re.I)
_INR_SCALE = {"cr": CRORE, "crore": CRORE, "crores": CRORE, "l": LAKH, "lakh": LAKH, "lakhs": LAKH, "lac": LAKH,
              "lacs": LAKH}                       # these suffixes mean rupees even without ₹
_NUM_SCALE = {"k": 1e3, "million": 1e6, "millions": 1e6, "mn": 1e6, "billion": 1e9, "billions": 1e9, "bn": 1e9}
_PCT_SUFFIX = {"%", "percent", "pct", "pc", "pp"}
_MULT_SUFFIX = {"x", "×", "times"}

# a 4-digit integer is a year only in a year-like context (before it, or right after it)
_YEAR_BEFORE = re.compile(
    rf"(?:\b(?:in|by|from|since|until|till|of|before|after|during|year|years|fy|cy|early|mid|late|end|"
    rf"start|q[1-4]|h[12]|{_MONTHS})|[–—(/-])\s*$", re.I)
_YEAR_AFTER = re.compile(r"^(?:\s*[–—-]\s*(?:19|20)?\d{2}\b|'s\b|\s*\)|\s+(?:onwards?|q[1-4]|h[12])\b)", re.I)

# number words
_CARDINALS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9,
              "ten": 10, "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15, "sixteen": 16,
              "seventeen": 17, "eighteen": 18, "nineteen": 19, "twenty": 20}
_WORDS: list[tuple[re.Pattern, str, float, int]] = [            # pattern, kind, value, decimals
    (re.compile(r"\b(?:doubles?|doubled|doubling|twice)\b(?!-)", re.I), "mult", 2.0, 1),
    (re.compile(r"\b(?:triples?|tripled|tripling|thrice)\b(?!-)", re.I), "mult", 3.0, 1),
    (re.compile(r"\b(?:half|halves|halved|halving|halve)\b(?!-)", re.I), "pct", 50.0, 0),
    (re.compile(r"\btwo[\s-]thirds?\b", re.I), "pct", 200 / 3, 0),
    (re.compile(r"\b(?<!two )(?:a|one)[\s-]third\b", re.I), "pct", 100 / 3, 0),
    (re.compile(r"\bthree[\s-]quarters\b", re.I), "pct", 75.0, 0),
    (re.compile(r"\b(?:a|one)[\s-]quarter\s+of\b", re.I), "pct", 25.0, 0),
]
_CARDINAL_RE = re.compile(r"\b(?P<w>" + "|".join(sorted(_CARDINALS, key=len, reverse=True)) +
                          r")\b(?:\s+(?P<suf>lakhs?|lacs?|crores?))?", re.I)

# direction words just before a rupee amount (a loss vs a saving)
_UP_WORDS = (r"loss|losses|lose|loses|losing|lost|overruns?|overspend|overspent|rises?|rose|risen|increases?|"
             r"increased|hikes?|jumps?|jumped|costlier|dearer")
_DOWN_WORDS = (r"savings?|saves?|saved|falls?|fell|fallen|drops?|dropped|decreases?|decreased|reduces?|reduced|"
               r"reduction|lower|cheaper|profit|surplus|under\s+budget")
_FILLER = r"(?:of|by|about|around|roughly|nearly|almost|some|a|an|the|to|at|is|was|be|will|would|could|p\d0|its)"
_DIRECTION = re.compile(rf"\b(?:(?P<up>{_UP_WORDS})|(?P<down>{_DOWN_WORDS}))\b(?:\s+{_FILLER}\b){{0,3}}\s*:?\s*$",
                        re.I)
_UP_KEY = re.compile(r"(?:^|_)(?:loss|overrun|impact)(?:$|_)", re.I)
_DOWN_KEY = re.compile(r"(?:^|_)saving(?:s)?(?:$|_)", re.I)
_NO_DIRECTION_KEY = re.compile(r"^(?:p|prob|probability|share|rate)(?:_|$)|_(?:pct|share|rate|prob)$", re.I)

# keys whose raw value is already in percentage points, and keys whose value is a ratio (×2 can read as 200%)
_PCT_KEY = re.compile(r"pct|percent|(?:^|_)pp$", re.I)
_RATIO_KEY = re.compile(r"ratio|mult|times|speed|factor|elasticit", re.I)

# case kinds: a count tied to one of them must be tied to the same kind in the tool outputs
KIND_TERMS = {"steel-spike": re.compile(r"steel[\s-]*(?:price[\s-]*|rate[\s-]*)?spikes?", re.I),
              "slab-cycle-slip": re.compile(r"slab[\s-]*cycle", re.I),
              "sales-slowdown": re.compile(r"sales?[\s-]*slow", re.I)}
_CLAUSE_END = re.compile(r"[,;:.()\[\]\n|]|\s[–—-]\s")
_CLAUSE_CHARS = 60


@dataclass(frozen=True)
class Number:
    """One number as written in a text, with its value in base units."""
    text: str      # as written, e.g. "₹1.22 Cr"
    value: float   # signed value: rupees for money, percentage points for %, otherwise as written
    kind: str      # "inr" | "pct" | "mult" | "num"
    scale: float   # base units per displayed unit (1e7 for Cr, 1e5 for L, else 1)
    decimals: int  # digits shown after the decimal point
    start: int = field(default=-1, compare=False)              # position in the text it was read from
    end: int = field(default=-1, compare=False)
    direction: str | None = field(default=None, compare=False)  # "up" (loss, rise) / "down" (saving, fall) / None

    @property
    def tolerance(self) -> float:
        """max(0.5% relative, half of the last displayed digit), in base units."""
        return max(REL_TOL * abs(self.value), 0.5 * 10.0 ** -self.decimals * self.scale)


@dataclass(frozen=True)
class Allowed:
    """The numbers tool outputs support, by kind: sorted absolute values with the directions they were stated with,
    small integers allowed for plain counts, and the words that follow each larger count (for kind labels)."""
    pools: dict[str, tuple[tuple[float, ...], tuple[frozenset, ...]]]
    small_ints: frozenset[int]
    contexts: dict[int, tuple[str, ...]] = field(default_factory=dict)

    def find(self, n: Number) -> str:
        """"ok", "missing" (no figure of this kind and size) or "direction" (only figures with the opposite meaning)."""
        target = abs(n.value)
        if n.kind == "num" and target.is_integer() and int(target) in self.small_ints:
            return "ok"
        values, directions = self.pools.get(n.kind, ((), ()))
        lo = bisect.bisect_left(values, target - n.tolerance)
        hi = bisect.bisect_right(values, target + n.tolerance)
        if lo >= hi:
            return "missing"
        if n.kind != "inr" or n.direction is None:
            return "ok"
        if any(None in directions[i] or n.direction in directions[i] for i in range(lo, hi)):
            return "ok"
        return "direction"

    def __contains__(self, n: object) -> bool:
        return isinstance(n, Number) and self.find(n) == "ok"

    def __len__(self) -> int:
        return sum(len(v) for v, _ in self.pools.values())


# ---------------------------------------------------------------------------------------------------- reading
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


def _is_year(text: str, m: re.Match, kind: str) -> bool:
    """A bare 4-digit integer from 1900 to 2100 in a year-like context (see the module docstring)."""
    raw = m.group("num")
    if kind != "num" or m.group("sign") or not re.fullmatch(r"\d{4}", raw) or not 1900 <= int(raw) <= 2100:
        return False
    before, after = text[max(0, m.start("num") - 24):m.start("num")], text[m.end("num"):m.end("num") + 12]
    return bool(_YEAR_BEFORE.search(before) or _YEAR_AFTER.match(after))


def _direction(text: str, start: int) -> str | None:
    """"up" / "down" from a loss / saving word just before position `start` (a few filler words allowed)."""
    m = _DIRECTION.search(text[max(0, start - 48):start])
    if not m:
        return None
    return "up" if m.group("up") else "down"


def extract_numbers(text: str) -> list[Number]:
    """All quantities in a text, in reading order (see the module docstring for what is skipped)."""
    text = text or ""
    masked = _mask(text)
    tokens: list[tuple[re.Match, str, float]] = []
    for m in _TOKEN.finditer(masked):
        if not m.group("suf") and masked[m.end("num"):m.end("num") + 1].isalpha():
            continue                                    # glued to letters: 3BHK, 2nd, 1e5
        kind, scale = _unit(m)
        if _is_year(text, m, kind):
            continue
        tokens.append((m, kind, scale))
    for i in range(len(tokens) - 1):                    # "₹1.2–1.8 Cr", "10-15%": the first inherits the unit
        (m, kind, _), (m2, kind2, scale2) = tokens[i], tokens[i + 1]
        if m.group("suf") or not m2.group("suf") or not _RANGE_JOIN.match(masked[m.end():m2.start()]):
            continue
        if kind == "num" or (kind == "inr" and kind2 == "inr"):
            tokens[i] = (m, kind2, scale2)
    numbers = [_number(text, m, kind, scale) for m, kind, scale in tokens]
    numbers += _word_numbers(text, masked)
    return sorted(numbers, key=lambda n: n.start)


def _number(text: str, m: re.Match, kind: str, scale: float) -> Number:
    raw = m.group("num").replace(",", "")
    signs = (m.group("sign") or "") + (m.group("sign2") or "")
    sign = -1.0 if ("-" in signs or "−" in signs) else 1.0
    decimals = len(raw.split(".")[1]) if "." in raw else 0
    direction = _direction(text, m.start()) if kind == "inr" else None
    return Number(text[m.start():m.end()].strip(), sign * float(raw) * scale, kind, scale, decimals,
                  m.start(), m.end(), direction)


def _word_numbers(text: str, masked: str) -> list[Number]:
    """Number words ("double", "a third", "fifteen", "twelve lakh") as Number tokens."""
    out: list[Number] = []
    for pattern, kind, value, decimals in _WORDS:
        for m in pattern.finditer(masked):
            out.append(Number(text[m.start():m.end()], value, kind, 1.0, decimals, m.start(), m.end()))
    for m in _CARDINAL_RE.finditer(masked):
        value, suf = _CARDINALS[m.group("w").lower()], (m.group("suf") or "").lower()
        if suf:
            scale = CRORE if suf.startswith("crore") else LAKH
            out.append(Number(text[m.start():m.end()], value * scale, "inr", scale, 0, m.start(), m.end(),
                              _direction(text, m.start())))
        elif value > 12:                                # "one" … "twelve" alone are small counts, always allowed
            out.append(Number(text[m.start():m.end()], float(value), "num", 1.0, 0, m.start(), m.end()))
    return out


def _clause_after(text: str, end: int) -> str:
    """The words right after a figure, up to the end of its clause (for kind labels)."""
    tail = text[end:end + _CLAUSE_CHARS]
    stop = _CLAUSE_END.search(tail)
    return tail[:stop.start()] if stop else tail


def _kinds_named(text: str) -> set[str]:
    return {kind for kind, pattern in KIND_TERMS.items() if pattern.search(text)}


# ---------------------------------------------------------------------------------------------- allowed pools
class _Pools:
    def __init__(self) -> None:
        self.values: dict[str, dict[float, set]] = {k: defaultdict(set) for k in KINDS}
        self.contexts: dict[int, list[str]] = defaultdict(list)

    def add(self, kind: str, value: float, direction: str | None = None) -> None:
        if math.isfinite(value):
            self.values[kind][abs(value)].add(direction)

    def context(self, value: float, words: str) -> None:
        a = abs(value)
        if a.is_integer() and a > max(SMALL_INTS) and words:
            self.contexts[int(a)].append(words.lower())

    def raw(self, x: float, key: str, path: str) -> None:
        """A number from the data: rupees, a plain number, a multiplier, and its % forms (see the docstring)."""
        a = abs(float(x))
        direction = None
        if not _NO_DIRECTION_KEY.search(key):
            if _UP_KEY.search(key):
                direction = "up" if x > 0 else "down" if x < 0 else None
            elif _DOWN_KEY.search(key):
                direction = "down" if x > 0 else "up" if x < 0 else None
        self.add("inr", a, direction)
        self.add("num", a)
        self.add("mult", a)
        if a <= 1 or (a <= 10 and not a.is_integer()):
            self.add("pct", a * 100)
        if _PCT_KEY.search(key):
            self.add("pct", a)
        if _RATIO_KEY.search(key) and a <= 10:
            self.add("pct", a * 100)
        self.context(a, path)

    def text(self, n: Number, source: str) -> None:
        """A number read from a tool's text, filed under its own kind (and its unit-preserving conversions)."""
        a = abs(n.value)
        if n.kind == "inr":
            self.add("inr", a, n.direction)
        elif n.kind == "pct":
            self.add("pct", a)
            self.add("num", a / 100)
        elif n.kind == "mult":
            self.add("mult", a)
            self.add("num", a)
            self.add("pct", a * 100)
        else:
            self.add("num", a)
            self.add("inr", a)
            self.add("mult", a)
            if a <= 1 or (a <= 10 and not a.is_integer()):
                self.add("pct", a * 100)
        if n.kind == "num" and n.end >= 0:
            self.context(a, _clause_after(source, n.end))

    def years(self, source: str) -> None:
        """Years skipped in a tool's text still ground a plain number in an answer that writes them bare."""
        for m in re.finditer(rf"(?<![\w.,]){_YEAR}(?![\w.,])", source):
            self.add("num", float(m.group(0)))

    def walk(self, obj: object, key: str = "", path: str = "") -> None:
        if isinstance(obj, bool) or obj is None:
            return
        if isinstance(obj, (int, float)):
            if math.isfinite(obj):
                self.raw(obj, key, path)
        elif isinstance(obj, str):
            for n in extract_numbers(obj):
                self.text(n, obj)
            self.years(obj)
        elif isinstance(obj, dict):
            for k, v in obj.items():
                k = str(k)
                self.walk(k, key, path)
                self.walk(v, k, f"{key}.{k}" if key else k)
        elif isinstance(obj, (list, tuple, set)):
            for v in obj:
                self.walk(v, key, path)

    def freeze(self, small_ints: Iterable[int]) -> Allowed:
        pools = {}
        for kind, values in self.values.items():
            ordered = sorted(values)
            pools[kind] = (tuple(ordered), tuple(frozenset(values[v]) for v in ordered))
        return Allowed(pools, frozenset(small_ints), {k: tuple(v) for k, v in self.contexts.items()})


def allowed_numbers(tool_outputs: list[dict], small_ints: Iterable[int] = SMALL_INTS) -> Allowed:
    """Every number the tool outputs support (recursively, from values and from text), filed by kind."""
    pools = _Pools()
    pools.walk(list(tool_outputs))
    return pools.freeze(small_ints)


def _mislabelled(answer: str, n: Number, allowed: Allowed) -> bool:
    """A count the answer ties to a case kind that no tool output ties to that kind."""
    a = abs(n.value)
    if n.kind != "num" or not a.is_integer() or int(a) in allowed.small_ints or n.end < 0:
        return False
    named = _kinds_named(_clause_after(answer, n.end))
    contexts = allowed.contexts.get(int(a))
    if not named or not contexts:
        return False
    return not any(named & _kinds_named(c) for c in contexts)


def check(answer: str, tool_outputs: list[dict], small_ints: Iterable[int] = SMALL_INTS) -> dict:
    """{"grounded", "ungrounded" (numbers no tool output supports), "wrong_direction" (a saving where the tools say a
    loss, or the reverse), "mislabelled" (a count tied to the wrong case kind), "checked"}: lists hold the numbers as
    written, unique, in order. grounded is True only when all three lists are empty."""
    allowed = allowed_numbers(tool_outputs, small_ints)
    numbers = extract_numbers(answer)
    found: dict[str, list[str]] = {"ungrounded": [], "wrong_direction": [], "mislabelled": []}
    for n in numbers:
        status = allowed.find(n)
        bucket = {"missing": "ungrounded", "direction": "wrong_direction"}.get(status)
        if bucket is None and _mislabelled(answer, n, allowed):
            bucket = "mislabelled"
        if bucket and n.text not in found[bucket]:
            found[bucket].append(n.text)
    grounded = not any(found.values())
    return {"grounded": grounded, **found, "checked": len(numbers)}
