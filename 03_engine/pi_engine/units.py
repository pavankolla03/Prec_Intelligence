"""Unit-of-measure normalisation for Indian construction data (deterministic, no ML).

Source documents mix 'cum', 'cu.m', 'm³', 'sft', 'MT', 'Rmt', 'bags', 'brass' and 'cft'.
The engine stores every quantity in a material's base unit and converts with explicit factors.
Cross-dimension conversions (bag -> kg, metre of rebar -> kg, m3 of sand -> tonne) need a
material property and are refused without one (a data-quality issue, never a silent guess).
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass


class UnitError(ValueError):
    """Raised when a unit is unknown or a conversion is not physically defined."""


@dataclass(frozen=True)
class Unit:
    code: str
    dimension: str   # mass | volume | area | length | count | package | time
    to_base: float   # factor to the dimension's base unit: kg, m3, m2, m, nos, bag, day


CFT_M3 = 0.028316846592          # 1 cubic foot in m3 (exact, from 1 ft = 0.3048 m)
SQFT_M2 = 0.09290304             # 1 square foot in m2 (exact)

UNITS: dict[str, Unit] = {u.code: u for u in [
    Unit("kg", "mass", 1.0), Unit("t", "mass", 1000.0), Unit("quintal", "mass", 100.0),
    Unit("m3", "volume", 1.0), Unit("cft", "volume", CFT_M3),
    Unit("brass", "volume", 100 * CFT_M3),            # 1 brass = 100 cft (trade unit for sand/aggregate)
    Unit("litre", "volume", 0.001),
    Unit("m2", "area", 1.0), Unit("sqft", "area", SQFT_M2),
    Unit("m", "length", 1.0), Unit("rft", "length", 0.3048), Unit("mm", "length", 0.001),
    Unit("nos", "count", 1.0),
    Unit("bag", "package", 1.0),                      # converts to mass only via material kg_per_bag
    Unit("day", "time", 1.0), Unit("month", "time", 30.4375),
]}

_ALIASES = {
    "kg": "kg", "kgs": "kg", "kilogram": "kg", "kilograms": "kg",
    "t": "t", "mt": "t", "mts": "t", "ton": "t", "tons": "t", "tonne": "t", "tonnes": "t",
    "qtl": "quintal", "quintal": "quintal", "q": "quintal",
    "m3": "m3", "cum": "m3", "cu.m": "m3", "cubicmetre": "m3", "cubicmeter": "m3", "cbm": "m3",
    "cft": "cft", "cuft": "cft", "cu.ft": "cft", "cubicfeet": "cft", "cubicfoot": "cft",
    "brass": "brass",
    "l": "litre", "ltr": "litre", "ltrs": "litre", "litre": "litre", "liter": "litre", "litres": "litre",
    "m2": "m2", "sqm": "m2", "sq.m": "m2", "sqmt": "m2", "squaremetre": "m2", "squaremeter": "m2",
    "sqft": "sqft", "sft": "sqft", "sq.ft": "sqft", "squarefeet": "sqft", "squarefoot": "sqft",
    "m": "m", "rmt": "m", "rm": "m", "runningmetre": "m", "runningmeter": "m", "mtr": "m",
    "rft": "rft", "runningfeet": "rft", "ft": "rft",
    "mm": "mm",
    "no": "nos", "nos": "nos", "no.": "nos", "each": "nos", "pcs": "nos", "pc": "nos", "numbers": "nos",
    "bag": "bag", "bags": "bag",
    "day": "day", "days": "day", "month": "month", "months": "month",
}


def normalise_unit(text: str) -> str:
    """Map a source-system spelling to a canonical unit code, or raise UnitError."""
    if text is None:
        raise UnitError("missing unit")
    s = text.strip().lower().replace("³", "3").replace("²", "2")
    key = re.sub(r"[\s\-_/]", "", s)
    for candidate in (key, key.replace(".", "")):
        if candidate in _ALIASES:
            return _ALIASES[candidate]
    raise UnitError(f"unknown unit '{text}'")


def steel_kg_per_m(dia_mm: float) -> float:
    """Unit weight of a round bar: (pi/4) d^2 x 7850 kg/m3 == d^2/162.2 (d in mm)."""
    return math.pi / 4 * (dia_mm / 1000.0) ** 2 * 7850.0


@dataclass(frozen=True)
class MaterialProps:
    kg_per_bag: float | None = None        # cement bag weight (50 kg)
    kg_per_m: float | None = None          # rebar unit weight
    density_t_per_m3: float | None = None  # bulk density (ASSUMPTION until calibrated)


def _to_kg(qty: float, u: Unit, p: MaterialProps) -> float | None:
    if u.dimension == "mass":
        return qty * u.to_base
    if u.dimension == "package" and p.kg_per_bag:
        return qty * p.kg_per_bag
    if u.dimension == "length" and p.kg_per_m:
        return qty * u.to_base * p.kg_per_m
    if u.dimension == "volume" and p.density_t_per_m3:
        return qty * u.to_base * p.density_t_per_m3 * 1000.0
    return None


def _from_kg(kg: float, u: Unit, p: MaterialProps) -> float | None:
    if u.dimension == "mass":
        return kg / u.to_base
    if u.dimension == "package" and p.kg_per_bag:
        return kg / p.kg_per_bag
    if u.dimension == "length" and p.kg_per_m:
        return kg / p.kg_per_m / u.to_base
    if u.dimension == "volume" and p.density_t_per_m3:
        return kg / (p.density_t_per_m3 * 1000.0) / u.to_base
    return None


def convert(qty: float, from_unit: str, to_unit: str, props: MaterialProps | None = None) -> float:
    """Convert qty between units; cross-dimension conversions go through mass using material props."""
    f = UNITS[normalise_unit(from_unit)]
    t = UNITS[normalise_unit(to_unit)]
    if f.dimension == t.dimension:
        return qty * f.to_base / t.to_base
    p = props or MaterialProps()
    kg = _to_kg(qty, f, p)
    if kg is not None:
        out = _from_kg(kg, t, p)
        if out is not None:
            return out
    raise UnitError(f"cannot convert {f.code} ({f.dimension}) to {t.code} ({t.dimension}) without the needed material property")
