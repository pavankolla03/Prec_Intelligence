"""Plain-language cost-shock scenario -> arguments for `run_scenario` (and a shared JSON-mode helper for the LLM layer).

What it does, in plain words:
  - A user types something like "Iran war pushes oil up 30% for 6 months from Jan 2027". The simulator needs numbers:
    the Brent change, the steel raw-material change, the start month, how long the shock holds and how long it fades.
  - Rules mode (offline, always available). Regular expressions find:
      - driver words (oil/Brent/crude -> Brent; steel/TMT/rebar/iron ore/coking coal -> steel inputs) and other
        materials the simulator cannot shock directly (cement, bitumen, diesel ...);
      - change figures ("+30%", "30 percent", "falls 20%", "doubles", "1.5x") and links each figure to the driver
        next to it in the same sentence ("brent +45% and steel 20%", "a 30% rise in oil", "oil and steel up 20%");
      - durations ("for 6 months", "for a year", "fading over 3 months"), the start ("from Jan 2027", "2027-03",
        "Q2 2027", "from March"), and a project id (P01-P15; the live project P15 by default);
      - "war", "conflict" or "Iran" with no figure for a driver implies Brent +30% and steel inputs +15%.
    Every default, mapping and clamp is written to "assumptions", so the user sees how the text was read.
  - LLM mode. One json_mode call with a strict schema. The reply is validated (types, YYYY-MM), every figure must be
    traceable to the text or to a documented default (the LLM reads figures, it never invents them), and values are
    clamped to the simulator's limits. On an invalid reply the rules parser answers instead, and says so.

Output: {"project_id", "brent_change_pct", "steel_inputs_change_pct", "start_month", "hold_months", "fade_months",
         "parsed_by": "llm" | "rules", "assumptions": [str]}.  `scenario_args()` keeps only run_scenario's arguments.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from pi_mvp.llm import LLMError

DEFAULT_PROJECT = "P15"
DATA_MONTH = "2026-11"                         # data date of the live project; month names without a year resolve here
DEFAULT_START = "2027-01"
DEFAULT_HOLD = 6
DEFAULT_FADE = 4
WAR_BRENT_PCT = 30.0
WAR_STEEL_PCT = 15.0
CHANGE_LIMITS = (-80.0, 300.0)                 # run_scenario rejects changes outside this range
HOLD_LIMITS = (1, 36)
FADE_LIMITS = (0, 24)
RUN_ARGS = ("project_id", "brent_change_pct", "steel_inputs_change_pct", "start_month", "hold_months", "fade_months")

_DRIVERS = {
    "brent": r"brent|crude|oil|petroleum",
    "steel": r"steel(?:\s+inputs?)?|tmt|rebars?|iron\s+ore|coking\s+coal",
}
_UNSUPPORTED = r"cement|bitumen|diesel|sand|aggregates?|bricks?|copper|alumin(?:i)?um|labou?r|electricity"
_DRIVER_RE = re.compile(rf"\b(?:(?P<brent>{_DRIVERS['brent']})|(?P<steel>{_DRIVERS['steel']})|"
                        rf"(?P<other>{_UNSUPPORTED}))\b", re.I)
_PCT_RE = re.compile(r"(?P<num>[+\-−]?\s?\d+(?:\.\d+)?)\s*(?:%|percent\b|per\s*cent\b|pc\b)", re.I)
_MULT_WORDS = {"double": 100.0, "triple": 200.0, "quadruple": 300.0, "halve": -50.0}
_MULT_WORD_RE = re.compile(r"\b(?P<w>doubl|tripl|quadrupl|halv)(?:e|es|ed|ing)\b", re.I)
_MULT_X_RE = re.compile(r"(?:(?<![a-z0-9])[x×]\s*(?P<a>\d+(?:\.\d+)?)\b|\b(?P<b>\d+(?:\.\d+)?)\s*[x×](?![a-z0-9]))",
                        re.I)
_DOWN_RE = re.compile(r"\b(?:down|fall|falls|fell|falling|drops?|dropped|dropping|declines?|declined|lower|cheaper|"
                      r"eases?|eased|slumps?|slumped|crash(?:es|ed)?|plunges?|plunged|cuts?|minus|reduces?|reduced|"
                      r"decreases?|decreased|softens?|softened)\b", re.I)
_BOUNDARY_RE = re.compile(r"[;!?\n]|\.(?!\d)")
_WAR_RE = re.compile(r"\b(?:war|wars|conflict|iran|invasion|blockade|hostilities)\b", re.I)
_WORD_NUM = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8,
             "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "eighteen": 18, "twenty-four": 24}
_NUM_WORD = r"\d+|a|an|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|eighteen|twenty-four"
_UNIT = r"months?|mos?|quarters?|years?|yrs?"
_FADE_RE = re.compile(rf"\b(?:fad|eas|unwind|taper|normali[sz]|revert|subsid|recover)\w*\s+"
                      rf"(?:back\s+|off\s+|out\s+)?(?:over|in|within|across|during)\s+(?:the\s+next\s+)?"
                      rf"(?P<n>{_NUM_WORD})\s*(?P<u>{_UNIT})\b", re.I)
_HOLD_RE = re.compile(rf"\b(?:for|lasting|lasts?|persists?|persisting|over|during)\s+"
                      rf"(?:the\s+next\s+|about\s+|around\s+)?(?P<n>{_NUM_WORD})\s*(?P<u>{_UNIT})\b"
                      rf"|\b(?P<h>\d+)-(?P<hu>month|quarter|year)\b", re.I)
_MONTHS = {"jan": 1, "feb": 2, "mar": 3, "apr": 4, "may": 5, "jun": 6, "jul": 7, "aug": 8, "sep": 9, "oct": 10,
           "nov": 11, "dec": 12}
_MON = (r"jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|"
        r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?")
_ISO_MONTH_RE = re.compile(r"\b(?P<y>20\d{2})-(?P<m>0[1-9]|1[0-2])\b")
_MON_YEAR_RE = re.compile(rf"\b(?P<mon>{_MON})\.?,?\s+(?:(?P<y>20\d{{2}})|'(?P<yy>\d{{2}}))\b", re.I)
_MON_ONLY_RE = re.compile(rf"\b(?:from|starting|start(?:s|ing)?\s+in|beginning|begins?\s+in|in|by)\s+"
                          rf"(?P<mon>{_MON})\b", re.I)
_QUARTER_RE = re.compile(r"\bq(?P<q>[1-4])\s*(?:fy\s*)?'?(?P<y>20\d{2})\b", re.I)
_SEASON_RE = re.compile(r"\b(?P<when>early|mid|late)[-\s]+(?P<y>20\d{2})\b", re.I)
_YEAR_RE = re.compile(r"\b(?:from|in|starting|during)\s+(?P<y>20\d{2})\b", re.I)
_NEXT_MONTH_RE = re.compile(r"\bnext\s+month\b", re.I)
_PROJECT_RE = re.compile(r"\bP(?P<n>\d{2})\b", re.I)


# ---------------------------------------------------------------------------------------------- shared JSON helper
def parse_json_object(content: str | None) -> dict | None:
    """The JSON object in an LLM reply (tolerating a ```json fence), or None if the reply is not one."""
    if not content:
        return None
    text = re.sub(r"^\s*```(?:json)?\s*|\s*```\s*$", "", content.strip())
    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        return None
    return obj if isinstance(obj, dict) else None


def llm_json(llm: Any, system: str, user: str, max_tokens: int | None = None) -> dict | None:
    """One json_mode chat call (temperature 0). Returns the parsed object, or None if the call or the JSON fails."""
    try:
        resp = llm.chat([{"role": "system", "content": system}, {"role": "user", "content": user}],
                        json_mode=True, temperature=0.0, max_tokens=max_tokens)
    except LLMError:
        return None
    return parse_json_object(resp.content)


# ---------------------------------------------------------------------------------------------- rules: figures
@dataclass(frozen=True)
class _Event:
    pos: int
    driver: str | None = None          # "brent" | "steel" | an unsupported material name
    change: float | None = None        # percent change


def _signed(value: float, text: str, start: int, end: int, floor: int) -> float:
    """Apply a falling direction word just before the figure (after the previous figure) or just after it."""
    before = text[max(floor, start - 25):start]
    after = text[end:end + 14]
    falls_after = re.match(r"\s*(?:lower|down|cheaper|drop|fall|decline|cut)", after, re.I)
    if value > 0 and (_DOWN_RE.search(before) or falls_after):
        return -value
    return value


def _change_events(text: str) -> list[_Event]:
    raw: list[tuple[int, int, float, bool]] = []          # start, end, value, explicitly signed
    for m in _PCT_RE.finditer(text):
        num = m.group("num").replace(" ", "").replace("−", "-")
        raw.append((m.start(), m.end(), float(num), num[0] in "+-"))
    for m in _MULT_WORD_RE.finditer(text):
        raw.append((m.start(), m.end(), _MULT_WORDS[m.group("w").lower() + "e"], True))
    for m in _MULT_X_RE.finditer(text):
        factor = float(m.group("a") or m.group("b"))
        if 0 < factor <= 5:
            raw.append((m.start(), m.end(), round((factor - 1.0) * 100.0, 6), True))
    raw.sort()
    events, floor = [], 0
    for start, end, value, explicit in raw:
        events.append(_Event(start, change=value if explicit else _signed(value, text, start, end, floor)))
        floor = end
    return events


def _driver_events(text: str) -> list[_Event]:
    out = []
    for m in _DRIVER_RE.finditer(text):
        name = "brent" if m.group("brent") else "steel" if m.group("steel") else m.group("other").lower()
        out.append(_Event(m.start(), driver=name))
    return out


def link_figures(text: str) -> tuple[dict[str, float], list[float]]:
    """Link each change figure to its driver within a sentence: a figure goes to the driver(s) mentioned just before it,
    or, when none is pending, to the next driver ("a 30% rise in oil"). Returns ({driver: pct}, unlinked figures)."""
    events = sorted(_driver_events(text) + _change_events(text), key=lambda e: e.pos)
    bounds = [m.start() for m in _BOUNDARY_RE.finditer(text)]
    linked: dict[str, float] = {}
    orphans: list[float] = []
    drivers: list[str] = []
    pending: float | None = None
    last = -1
    for ev in events:
        if any(last < b < ev.pos for b in bounds):           # a new sentence resets what is pending
            orphans += [pending] if pending is not None else []
            drivers, pending = [], None
        last = ev.pos
        if ev.driver is not None:
            if pending is not None and not drivers:
                linked.setdefault(ev.driver, pending)
                pending = None
            else:
                drivers.append(ev.driver)
        elif drivers:
            for d in drivers:
                linked.setdefault(d, ev.change)
            drivers = []
        else:
            orphans += [pending] if pending is not None else []
            pending = ev.change
    orphans += [pending] if pending is not None else []
    return linked, orphans


# ---------------------------------------------------------------------------------------------- rules: time
def _months_of(n: str, unit: str) -> int:
    count = int(n) if n.isdigit() else _WORD_NUM[n.lower()]
    u = unit.lower()
    return count * (12 if u.startswith("y") else 3 if u.startswith("q") else 1)


def _durations(text: str) -> tuple[int | None, int | None]:
    fade_m = _FADE_RE.search(text)
    fade = _months_of(fade_m.group("n"), fade_m.group("u")) if fade_m else None
    rest = text[:fade_m.start()] + " " * (fade_m.end() - fade_m.start()) + text[fade_m.end():] if fade_m else text
    hold_m = _HOLD_RE.search(rest)
    if not hold_m:
        return None, fade
    if hold_m.group("h"):
        return _months_of(hold_m.group("h"), hold_m.group("hu")), fade
    return _months_of(hold_m.group("n"), hold_m.group("u")), fade


def _add_months(ym: str, k: int) -> str:
    y, m = int(ym[:4]), int(ym[5:7])
    idx = y * 12 + (m - 1) + k
    return f"{idx // 12:04d}-{idx % 12 + 1:02d}"


def _month_num(name: str) -> int:
    return _MONTHS[name.lower()[:3]]


def _start_month(text: str, reference: str) -> tuple[str | None, str | None]:
    """(YYYY-MM, note) for the first start expression found, or (None, None)."""
    if m := _ISO_MONTH_RE.search(text):
        return f"{m.group('y')}-{m.group('m')}", None
    if m := _MON_YEAR_RE.search(text):
        year = int(m.group("y")) if m.group("y") else 2000 + int(m.group("yy"))
        return f"{year:04d}-{_month_num(m.group('mon')):02d}", None
    if m := _QUARTER_RE.search(text):
        return f"{m.group('y')}-{(int(m.group('q')) - 1) * 3 + 1:02d}", "A quarter was read as its first month."
    if m := _SEASON_RE.search(text):
        month = {"early": 1, "mid": 6, "late": 10}[m.group("when").lower()]
        return f"{m.group('y')}-{month:02d}", f"'{m.group(0)}' was read as {m.group('y')}-{month:02d}."
    if m := _MON_ONLY_RE.search(text):
        mon = _month_num(m.group("mon"))
        year = int(reference[:4]) + (1 if mon < int(reference[5:7]) else 0)
        start = f"{year:04d}-{mon:02d}"
        return start, (f"'{m.group('mon')}' has no year; the next one on or after the data month {reference} "
                       f"was used ({start}).")
    if _NEXT_MONTH_RE.search(text):
        start = _add_months(reference, 1)
        return start, f"'next month' was read as {start} (the data month is {reference})."
    if m := _YEAR_RE.search(text):
        return f"{m.group('y')}-01", f"Only a year was given; the shock starts in {m.group('y')}-01."
    return None, None


# ---------------------------------------------------------------------------------------------- validation
def _clamp(value: float, lo: float, hi: float, label: str, notes: list[str]) -> float:
    if value < lo or value > hi:
        clamped = min(max(value, lo), hi)
        notes.append(f"{label} {value:g} is outside the simulator's range [{lo:g}, {hi:g}]; {clamped:g} was used.")
        return clamped
    return value


def _finalise(spec: dict, notes: list[str]) -> dict:
    """Clamp a spec to the simulator's limits (adding notes) and return it in the canonical key order."""
    out = {
        "project_id": spec["project_id"],
        "brent_change_pct": float(_clamp(float(spec["brent_change_pct"]), *CHANGE_LIMITS, "Brent change (%)", notes)),
        "steel_inputs_change_pct": float(_clamp(float(spec["steel_inputs_change_pct"]), *CHANGE_LIMITS,
                                                "Steel-inputs change (%)", notes)),
        "start_month": spec["start_month"],
        "hold_months": int(_clamp(int(spec["hold_months"]), *HOLD_LIMITS, "Hold (months)", notes)),
        "fade_months": int(_clamp(int(spec["fade_months"]), *FADE_LIMITS, "Fade (months)", notes)),
    }
    return out | {"parsed_by": spec["parsed_by"], "assumptions": notes}


def scenario_args(parsed: dict) -> dict:
    """Only the keyword arguments run_scenario accepts (drops parsed_by and assumptions)."""
    return {k: parsed[k] for k in RUN_ARGS if k in parsed}


# ---------------------------------------------------------------------------------------------- rules parser
def _driver_figures(linked: dict[str, float], war: bool, notes: list[str]) -> tuple[float, float]:
    brent, steel = linked.get("brent"), linked.get("steel")
    if brent is None:
        brent = WAR_BRENT_PCT if war else 0.0
        notes.append(f"War/conflict with no oil figure: Brent +{WAR_BRENT_PCT:g}% assumed." if war
                     else "No oil figure given: Brent held at its baseline path (0%).")
    if steel is None:
        steel = WAR_STEEL_PCT if war else 0.0
        notes.append(f"War/conflict with no steel figure: steel raw-material inputs +{WAR_STEEL_PCT:g}% assumed." if war
                     else "No steel figure given: steel raw-material inputs held at baseline (0%).")
    else:
        notes.append("The steel figure was applied to steel raw-material inputs (iron ore, coking coal); the steel "
                     "purchase rate follows through the estimated pass-through.")
    return brent, steel


def _unsupported_notes(linked: dict[str, float], orphans: list[float]) -> list[str]:
    notes = [f"{name} {pct:+g}% is not a scenario driver (only Brent and steel inputs can be shocked; other materials "
             f"follow their own drivers at baseline); not applied." for name, pct in linked.items()
             if name not in ("brent", "steel")]
    notes += [f"The figure {pct:+g}% could not be linked to oil or steel; not applied." for pct in orphans]
    return notes


def _rules_parse(text: str, reference: str) -> dict:
    notes: list[str] = []
    pm = _PROJECT_RE.search(text)
    project = f"P{pm.group('n')}" if pm else DEFAULT_PROJECT
    if not pm:
        notes.append(f"No project named: {DEFAULT_PROJECT} (the live project) assumed.")
    linked, orphans = link_figures(text)
    brent, steel = _driver_figures(linked, bool(_WAR_RE.search(text)), notes)
    notes += _unsupported_notes(linked, orphans)
    start, start_note = _start_month(text, reference)
    notes += [start_note] if start_note else []
    if start is None:
        start = DEFAULT_START
        notes.append(f"No start month given: {DEFAULT_START} assumed.")
    hold, fade = _durations(text)
    if hold is None:
        hold = DEFAULT_HOLD
        notes.append(f"No duration given: the shock holds {DEFAULT_HOLD} months.")
    if fade is None:
        fade = DEFAULT_FADE
        notes.append(f"No fade given: the shock fades back over {DEFAULT_FADE} months.")
    return {"project_id": project, "brent_change_pct": brent, "steel_inputs_change_pct": steel, "start_month": start,
            "hold_months": hold, "fade_months": fade, "parsed_by": "rules", "_notes": notes}


# ---------------------------------------------------------------------------------------------- LLM parser
_SYSTEM = f"""You convert a construction cost-shock scenario written in plain language into arguments for a \
deterministic cost simulator. Reply with ONE JSON object and nothing else, with exactly these keys:
  "project_id": string such as "P15"; use "{DEFAULT_PROJECT}" unless the text names a project id (P01-P15);
  "brent_change_pct": number, percent change in Brent crude (30 means +30%, -20 a 20% fall, 100 "doubles");
  "steel_inputs_change_pct": number, percent change in steel raw-material inputs (iron ore, coking coal); a steel,
      TMT or rebar price change goes here;
  "start_month": "YYYY-MM" when the shock starts;
  "hold_months": integer months the shock holds at full size;
  "fade_months": integer months it takes to fade back;
  "assumptions": list of short strings, one for every default you applied and every figure you could not map.
Rules:
- Copy figures from the text. Never invent a figure. Convert words: doubles = 100, triples = 200, halves = -50,
  "a year" = 12 months, "two quarters" = 6 months.
- When the text is silent use these defaults: brent_change_pct 0 ({WAR_BRENT_PCT:g} if a war or conflict is \
mentioned), steel_inputs_change_pct 0 ({WAR_STEEL_PCT:g} if a war or conflict is mentioned), start_month \
{DEFAULT_START}, hold_months {DEFAULT_HOLD}, fade_months {DEFAULT_FADE}.
- Only Brent and steel inputs can be shocked. Do not map any other material (cement, bitumen, diesel, sand ...);
  add an assumption saying it was not applied.
- A month name without a year means the next such month on or after {DATA_MONTH}."""


def _text_numbers(text: str) -> set[float]:
    """Every figure a correct reading of the text could produce (copied, negated, x3, x12, multiplier words)."""
    nums = {float(x) for x in re.findall(r"\d+(?:\.\d+)?", text)}
    nums |= {float(v) for w, v in _WORD_NUM.items() if re.search(rf"\b{w}\b", text, re.I)}
    out = nums | {-x for x in nums} | {x * 3 for x in nums} | {x * 12 for x in nums}
    out |= {round((x - 1.0) * 100.0, 6) for x in nums if 0 < x <= 5}
    out |= {_MULT_WORDS[m.group("w").lower() + "e"] for m in _MULT_WORD_RE.finditer(text)}
    return out | {0.0, WAR_BRENT_PCT, WAR_STEEL_PCT, float(DEFAULT_HOLD), float(DEFAULT_FADE)}


def _llm_spec(obj: dict, text: str) -> dict | None:
    """Validate the LLM's object: types, formats, and figures traceable to the text. None if anything fails."""
    try:
        spec = {"project_id": str(obj.get("project_id") or DEFAULT_PROJECT).upper(),
                "brent_change_pct": float(obj["brent_change_pct"]),
                "steel_inputs_change_pct": float(obj["steel_inputs_change_pct"]),
                "start_month": str(obj.get("start_month") or DEFAULT_START),
                "hold_months": int(round(float(obj.get("hold_months", DEFAULT_HOLD)))),
                "fade_months": int(round(float(obj.get("fade_months", DEFAULT_FADE)))),
                "parsed_by": "llm"}
    except (KeyError, TypeError, ValueError):
        return None
    if not re.fullmatch(r"P\d{2}", spec["project_id"]) or not _ISO_MONTH_RE.fullmatch(spec["start_month"]):
        return None
    allowed = _text_numbers(text)
    figures = [spec["brent_change_pct"], spec["steel_inputs_change_pct"], spec["hold_months"], spec["fade_months"]]
    if any(all(abs(f - a) > 1e-6 for a in allowed) for f in figures):
        return None
    given = obj.get("assumptions")
    notes = [str(a)[:200] for a in (given if isinstance(given, list) else []) if isinstance(a, str)][:8]
    return spec | {"_notes": notes}


def parse_scenario(text: str, llm: Any = None, reference_month: str = DATA_MONTH) -> dict:
    """Parse a plain-language scenario into run_scenario arguments plus parsed_by and assumptions.

    With an llm, one json_mode call is made and its reply is validated; an invalid reply falls back to the rules."""
    text = (text or "").strip()
    if not text:
        raise ValueError("scenario text is empty")
    if llm is not None:
        obj = llm_json(llm, _SYSTEM, text, max_tokens=600)
        spec = _llm_spec(obj, text) if obj is not None else None
        if spec is not None:
            return _finalise(spec, spec.pop("_notes"))
        spec = _rules_parse(text, reference_month)
        return _finalise(spec, ["The AI reply was not valid JSON for this schema (or used a figure not in the text); "
                                "parsed by rules instead."] + spec.pop("_notes"))
    spec = _rules_parse(text, reference_month)
    return _finalise(spec, spec.pop("_notes"))
