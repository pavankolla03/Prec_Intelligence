"""Material master-data matching without AI.

Every client writes materials differently: "TMT 12mm Fe500D (Vizag)", "12 MM TOR STEEL",
"OPC 53 Gr Ultratech", "20mm jelly", "Robo sand". The matcher normalises text, detects the material
family by keywords, extracts specifications with regular expressions, and scores catalogue candidates.
Specs that change engineering meaning (grade, diameter, size) are HARD constraints: a mismatch can
never be auto-accepted. Anything below the confidence bar goes to a human review queue; every
confirmed answer is stored as an alias, so the dictionary (a proprietary asset) improves with use.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from difflib import SequenceMatcher

# Order matters: more specific families first ("cement block" is a block, not cement).
FAMILY_KEYWORDS: list[tuple[str, tuple[str, ...]]] = [
    ("rmc", ("rmc", "ready mix", "readymix", "ready-mix", "ready mixed")),
    ("block", ("aac", "clc", "solid block", "hollow block", "concrete block", "block")),
    ("brick", ("brick",)),
    ("tile", ("tile", "vitrified", "ceramic")),
    ("steel", ("tmt", "rebar", "tor steel", "steel", "fe415", "fe500", "fe550", "fe 500", "fe 415", "fe 550", "sariya", "saria")),
    ("cement", ("cement", "opc", "ppc", "psc")),
    ("sand", ("sand", "msand", "m-sand", "p-sand", "psand", "robo")),
    ("aggregate", ("aggregate", "jelly", "jalli", "metal", "coarse", "kankar")),
]

HARD_KEYS = {"steel_grade", "dia_mm", "cement_grade", "agg_size_mm", "concrete_grade", "block_thk_mm", "block_type", "sand_type"}

BRANDS = ("ultratech", "ramco", "dalmia", "bharathi", "penna", "maha", "acc", "ambuja", "sagar", "orient", "ncl",
          "tata tiscon", "tiscon", "jsw", "neosteel", "vizag", "rinl", "sail", "kamdhenu", "simhadri", "radha", "sugna")


def normalise_text(s: str) -> str:
    s = s.lower().replace("×", "x")
    s = re.sub(r"[(),;:/\\]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def detect_family(text: str) -> str | None:
    t = normalise_text(text)
    for family, kws in FAMILY_KEYWORDS:
        if any(kw in t for kw in kws):
            return family
    return None


def extract_specs(family: str, text: str) -> dict:
    t = normalise_text(text)
    specs: dict = {}
    if family == "steel":
        m = re.search(r"fe\s?-?(415|500|550|600)\s?(d|sd)?\b", t)
        if m:
            specs["steel_grade"] = f"Fe{m.group(1)}{(m.group(2) or '').upper()}"
        m = re.search(r"\b(6|8|10|12|16|20|25|28|32)\s?mm\b", t) or re.search(r"\b(6|8|10|12|16|20|25|28|32)\s?(?:dia|ø)", t)
        if m:
            specs["dia_mm"] = int(m.group(1))
    elif family == "cement":
        m = re.search(r"\b(33|43|53)\s?(?:grade|gr\.?|g)\b", t) or re.search(r"\b(?:opc|ppc)\s?-?\s?(33|43|53)\b", t)
        if m:
            specs["cement_grade"] = int(m.group(1))
        m = re.search(r"\b(opc|ppc|psc)\b", t)
        if m:
            specs["cement_type"] = m.group(1).upper()
    elif family == "aggregate":
        m = re.search(r"\b(6|10|12|20|40)\s?mm\b", t)
        if m:
            specs["agg_size_mm"] = int(m.group(1))
    elif family == "sand":
        if any(k in t for k in ("msand", "m-sand", "m sand", "robo", "manufactured", "crushed")):
            specs["sand_type"] = "manufactured"
        elif any(k in t for k in ("psand", "p-sand", "p sand", "plaster")):
            specs["sand_type"] = "plastering"
        elif "river" in t:
            specs["sand_type"] = "river"
    elif family == "rmc":
        m = re.search(r"\bm\s?-?(10|15|20|25|30|35|40)\b", t)
        if m:
            specs["concrete_grade"] = f"M{m.group(1)}"
    elif family == "block":
        specs["block_type"] = "aac" if "aac" in t else ("clc" if "clc" in t else ("hollow" if "hollow" in t else "solid"))
        m = re.search(r"600\s?x\s?200\s?x\s?(100|150|200|230)", t) or re.search(r"\b(100|150|200|230)\s?mm\b", t)
        if m:
            specs["block_thk_mm"] = int(m.group(1))
    elif family == "brick":
        specs["brick_type"] = "flyash" if ("fly" in t or "flyash" in t) else "red"
    elif family == "tile":
        specs["tile_type"] = "vitrified" if "vitrified" in t else ("ceramic" if "ceramic" in t else "other")
        m = re.search(r"\b(300|600|800|1200)\s?x\s?(300|600|800|1200)\b", t)
        if m:
            specs["tile_size"] = f"{m.group(1)}x{m.group(2)}"
    for b in BRANDS:
        if b in t:
            specs["brand"] = b
            break
    return specs


@dataclass(frozen=True)
class CatalogItem:
    code: str
    family: str
    name: str
    specs: dict
    aliases: tuple[str, ...] = ()


@dataclass
class MatchResult:
    query: str
    family: str | None
    specs: dict
    best_code: str | None
    confidence: float
    method: str                       # alias | rule+fuzzy | none
    needs_review: bool
    candidates: list[tuple[str, float, str]] = field(default_factory=list)  # (code, score, reason)


def _spec_score(q: dict, c: dict) -> tuple[float, list[str], bool]:
    keys = (set(q) | set(c)) - {"brand"}
    if not keys:
        return 0.5, [], False
    total, reasons, hard_mismatch = 0.0, [], False
    for k in sorted(keys):
        if k in q and k in c:
            if q[k] == c[k]:
                total += 1.0
                reasons.append(f"{k}={q[k]} ✓")
            else:
                reasons.append(f"{k}: {q[k]}≠{c[k]} ✗")
                if k in HARD_KEYS or k == "steel_grade":
                    hard_mismatch = True
        else:
            total += 0.5
            reasons.append(f"{k}: unknown")
    return total / len(keys), reasons, hard_mismatch


class MaterialMatcher:
    def __init__(self, catalog: list[CatalogItem], accept_score: float = 0.80, accept_margin: float = 0.10):
        self.catalog = catalog
        self.accept_score = accept_score
        self.accept_margin = accept_margin
        self.alias_index: dict[str, str] = {}
        for item in catalog:
            for a in item.aliases:
                self.alias_index[normalise_text(a)] = item.code

    def confirm(self, text: str, code: str) -> None:
        """Human-confirmed mapping: becomes a deterministic alias (stored in ref.material_alias)."""
        self.alias_index[normalise_text(text)] = code

    def match(self, text: str) -> MatchResult:
        norm = normalise_text(text)
        family = detect_family(text)
        specs = extract_specs(family, text) if family else {}
        if norm in self.alias_index:
            return MatchResult(text, family, specs, self.alias_index[norm], 1.0, "alias", False,
                               [(self.alias_index[norm], 1.0, "confirmed alias")])
        if family is None:
            return MatchResult(text, None, specs, None, 0.0, "none", True, [])
        scored = []
        for item in self.catalog:
            if item.family != family:
                continue
            s_spec, reasons, hard = _spec_score(specs, item.specs)
            names = [item.name] + list(item.aliases)
            s_text = max(SequenceMatcher(None, norm, normalise_text(n)).ratio() for n in names)
            score = 0.0 if hard else 0.65 * s_spec + 0.35 * s_text
            scored.append((item.code, round(score, 3), "; ".join(reasons) + f"; text={s_text:.2f}"))
        scored.sort(key=lambda r: r[1], reverse=True)
        if not scored or scored[0][1] == 0.0:
            return MatchResult(text, family, specs, None, 0.0, "rule+fuzzy", True, scored[:3])
        best = scored[0]
        margin = best[1] - (scored[1][1] if len(scored) > 1 else 0.0)
        auto = best[1] >= self.accept_score and margin >= self.accept_margin
        return MatchResult(text, family, specs, best[0], best[1], "rule+fuzzy", not auto, scored[:3])
